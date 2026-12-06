"""Dense retrieval runs for the hybrid-search experiments.

Encodes a BEIR corpus with a sentence-embedding model, retrieves the top 100 documents for
every query by exact cosine similarity, and writes "run files" that the zero-dependency
fusion code in lexsearch/fusion.py combines with BM25.

This is the only part of the project with heavy dependencies (PyTorch via
sentence-transformers), so it runs in GitHub Actions: see .github/workflows/dense.yml.

    python scripts/dense_runs.py data/scifact --splits test train --demo-out demo
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lexsearch.evaluate import load_queries  # noqa: E402

MODEL = "BAAI/bge-small-en-v1.5"
# bge models expect this instruction in front of queries (not documents).
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_corpus(folder: Path) -> tuple[list[str], list[str], list[dict]]:
    ids, texts, rows = [], [], []
    with open(folder / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ids.append(row["_id"])
            texts.append(f"{row.get('title', '')}\n{row.get('text', '')}".strip())
            rows.append(row)
    return ids, texts, rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("dataset")
    p.add_argument("--splits", nargs="+", default=["test"])
    p.add_argument("--top", type=int, default=100)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--out", default="runs")
    p.add_argument("--demo-out", default=None, help="also export compact embeddings for the browser demo")
    args = p.parse_args()

    folder = Path(args.dataset)
    name = folder.name
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model = SentenceTransformer(MODEL, device="cpu")
    doc_ids, texts, rows = load_corpus(folder)

    t0 = time.perf_counter()
    # Progress goes to the Actions log; the encoder sorts by length internally to limit padding.
    docs = model.encode(texts, batch_size=args.batch, normalize_embeddings=True, show_progress_bar=True)
    encode_s = time.perf_counter() - t0
    docs = docs.astype(np.float32)
    print(f"{name}: encoded {len(texts):,} docs in {encode_s:.1f}s", flush=True)

    meta = {
        "model": MODEL,
        "query_prefix": QUERY_PREFIX,
        "dims": int(docs.shape[1]),
        "docs": len(doc_ids),
        "corpus_encode_s": encode_s,
        "machine": f"{platform.machine()} / {platform.processor() or platform.platform()}",
        "python": sys.version.split()[0],
        "splits": {},
    }

    for split in args.splits:
        queries, _ = load_queries(folder, split)
        qids = list(queries)
        q = model.encode([QUERY_PREFIX + queries[i] for i in qids], batch_size=args.batch, normalize_embeddings=True)
        scores = q.astype(np.float32) @ docs.T
        run = {}
        for row, qid in enumerate(qids):
            top = np.argpartition(-scores[row], args.top)[: args.top]
            top = top[np.argsort(-scores[row][top])]
            run[qid] = [[doc_ids[j], round(float(scores[row][j]), 6)] for j in top]
        (out / f"dense-{name}-{split}.json").write_text(json.dumps(run, separators=(",", ":")))

        # Per-query latency: encoding one query, and scoring it against every document.
        enc_ms, search_ms = [], []
        for qid in qids[:100]:
            t = time.perf_counter()
            v = model.encode([QUERY_PREFIX + queries[qid]], normalize_embeddings=True)[0]
            enc_ms.append((time.perf_counter() - t) * 1000)
            t = time.perf_counter()
            s = docs @ v
            np.argpartition(-s, 10)[:10]
            search_ms.append((time.perf_counter() - t) * 1000)
        meta["splits"][split] = {
            "queries": len(qids),
            "query_encode_ms_median": statistics.median(enc_ms),
            "search_ms_median": statistics.median(search_ms),
        }
        print(f"  {split}: {len(qids)} queries, encode {statistics.median(enc_ms):.1f} ms, "
              f"search {statistics.median(search_ms):.2f} ms (median)", flush=True)

    (out / f"dense-{name}-meta.json").write_text(json.dumps(meta, indent=2))

    if args.demo_out:
        export_demo(Path(args.demo_out), doc_ids, rows, docs, meta)


def snippet(text: str, limit: int = 280) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def export_demo(folder: Path, doc_ids: list[str], rows: list[dict], docs: np.ndarray, meta: dict) -> None:
    """Compact files for the in-browser demo: int8 embeddings with one scale per document."""
    folder.mkdir(parents=True, exist_ok=True)
    scale = np.abs(docs).max(axis=1)
    scale[scale == 0] = 1.0
    q8 = np.round(docs / scale[:, None] * 127).astype(np.int8)
    (folder / "embeddings.i8").write_bytes(q8.tobytes())
    (folder / "scales.f32").write_bytes((scale / 127).astype("<f4").tobytes())
    docs_json = [
        {"id": i, "title": r.get("title", ""), "text": snippet(r.get("text", ""))}
        for i, r in zip(doc_ids, rows)
    ]
    (folder / "docs.json").write_text(json.dumps(docs_json, separators=(",", ":"), ensure_ascii=False))
    (folder / "meta.json").write_text(json.dumps({**meta, "quantization": "int8, per-document scale"}, indent=2))
    print(f"demo assets written to {folder}", flush=True)


if __name__ == "__main__":
    main()

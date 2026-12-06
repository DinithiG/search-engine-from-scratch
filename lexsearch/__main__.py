"""Command line interface.

    python -m lexsearch index data/scifact scifact.idx
    python -m lexsearch search scifact.idx '"gene expression" cancer -mouse' -k 5
    python -m lexsearch eval data/scifact
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import fusion
from .evaluate import benchmark, bm25_run, build_index, load_queries, load_run, quality, run_metrics
from .index import InvertedIndex
from .search import Searcher
from .tokenizer import Analyzer


def cmd_index(args) -> None:
    index, secs = build_index(Path(args.dataset))
    stats = index.save(args.output)
    print(f"Indexed {stats.num_docs:,} docs, {stats.num_terms:,} terms in {secs:.1f}s")
    print(
        f"Postings + positions: {stats.raw_bytes / 1e6:.2f} MB as 4-byte ints -> "
        f"{stats.compressed_bytes / 1e6:.2f} MB with gaps + VByte "
        f"({stats.raw_bytes / stats.compressed_bytes:.1f}x smaller)"
    )


def cmd_search(args) -> None:
    t0 = time.perf_counter()
    index = InvertedIndex.load(args.index)
    load_ms = (time.perf_counter() - t0) * 1000
    searcher = Searcher(index)
    t0 = time.perf_counter()
    hits = searcher.search(args.query, k=args.k)
    ms = (time.perf_counter() - t0) * 1000
    print(f"{len(hits)} results in {ms:.2f} ms (index loaded in {load_ms:.0f} ms)")
    for rank, h in enumerate(hits, 1):
        print(f"{rank:>3}. {h.doc_id:<12} {h.score:7.3f}")


def cmd_eval(args) -> None:
    folder = Path(args.dataset)
    queries, qrels = load_queries(folder, args.split)
    report: dict = {"dataset": folder.name, "split": args.split, "queries": len(queries)}

    configs = [
        ("stemming + stop words", Analyzer(True, True)),
        ("no stemming", Analyzer(False, True)),
        ("no stop-word removal", Analyzer(True, False)),
    ]
    main_index = None
    for name, analyzer in configs:
        index, secs = build_index(folder, analyzer)
        q = quality(index, queries, qrels)
        report.setdefault("quality", {})[name] = {**q, "build_s": secs}
        print(f"{name:<24} nDCG@10 {q['ndcg@10']:.4f}  Recall@100 {q['recall@100']:.4f}  MRR@10 {q['mrr@10']:.4f}")
        if main_index is None:
            main_index = index

    tmp = Path(args.index_out)
    stats = main_index.save(tmp)
    report["index"] = {
        "docs": stats.num_docs,
        "terms": stats.num_terms,
        "postings": stats.num_postings,
        "positions": stats.num_positions,
        "raw_bytes": stats.raw_bytes,
        "compressed_bytes": stats.compressed_bytes,
        "file_bytes": stats.extra["file_bytes"],
    }
    t0 = time.perf_counter()
    reloaded = InvertedIndex.load(tmp)
    report["index"]["load_ms"] = (time.perf_counter() - t0) * 1000
    q2 = quality(reloaded, queries, qrels)
    report["index"]["reloaded_ndcg_matches"] = abs(q2["ndcg@10"] - report["quality"][configs[0][0]]["ndcg@10"]) < 1e-12
    print(f"Index: {stats.raw_bytes / stats.compressed_bytes:.2f}x smaller on disk; reload gives identical scores: {report['index']['reloaded_ndcg_matches']}")

    for k in (10, 100):
        b = benchmark(main_index, list(queries.values()), k=k, repeats=args.repeats)
        report[f"latency_k{k}"] = b
        line = [f"k={k:<3} exhaustive {b['exhaustive']['mean_ms']:.3f} ms ({b['exhaustive']['mean_docs_scored']:.0f} docs)"]
        for strat in ("maxscore", "taat-maxscore"):
            r = b[strat]
            line.append(
                f"{strat} {r['mean_ms']:.3f} ms ({r['mean_docs_scored']:.0f} docs, "
                f"{r['speedup_mean']:.2f}x, mismatches {r['mismatched_queries']})"
            )
        print(" | ".join(line))

    report["python"] = sys.version.split()[0]
    Path(args.report).write_text(json.dumps(report, indent=2))
    print(f"Full report written to {args.report}")


def cmd_hybrid(args) -> None:
    """BM25 vs dense vs fused, on the test split; the linear weight is tuned on another split."""
    folder = Path(args.dataset)
    name = folder.name
    runs_dir = Path(args.runs)
    index, _ = build_index(folder)

    test_q, test_rels = load_queries(folder, "test")
    tune_q, tune_rels = load_queries(folder, args.tune_split)
    sparse_test, sparse_tune = bm25_run(index, test_q), bm25_run(index, tune_q)
    dense_test = load_run(runs_dir / f"dense-{name}-test.json")
    dense_tune = load_run(runs_dir / f"dense-{name}-{args.tune_split}.json")

    alpha, tuned_ndcg = fusion.tune_alpha(sparse_tune, dense_tune, lambda r: run_metrics(r, tune_rels)["ndcg@10"])
    rows = {
        "BM25 (this engine)": sparse_test,
        "Dense (bge-small-en-v1.5)": dense_test,
        "Hybrid: reciprocal rank fusion": fusion.rrf([sparse_test, dense_test]),
        f"Hybrid: linear, alpha={alpha:.2f}": fusion.linear(sparse_test, dense_test, alpha),
    }
    report = {"dataset": name, "test_queries": len(test_q), "tune_split": args.tune_split,
              "tune_queries": len(tune_q), "alpha": alpha, "alpha_tune_ndcg@10": tuned_ndcg, "results": {}}
    print(f"{name}: {len(test_q)} test queries; alpha tuned on {len(tune_q)} {args.tune_split} queries -> {alpha:.2f}")
    for label, run in rows.items():
        m = run_metrics(run, test_rels)
        report["results"][label] = m
        print(f"  {label:<34} nDCG@10 {m['ndcg@10']:.4f}  Recall@100 {m['recall@100']:.4f}  MRR@10 {m['mrr@10']:.4f}")
    meta = runs_dir / f"dense-{name}-meta.json"
    if meta.exists():
        report["dense_meta"] = json.loads(meta.read_text())
    Path(args.report).write_text(json.dumps(report, indent=2))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="lexsearch", description="Keyword search engine built from scratch.")
    sub = p.add_subparsers(required=True)

    s = sub.add_parser("index", help="build and save an index from a BEIR dataset folder")
    s.add_argument("dataset")
    s.add_argument("output")
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("search", help="query a saved index")
    s.add_argument("index")
    s.add_argument("query")
    s.add_argument("-k", type=int, default=10)
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("eval", help="measure quality and latency on a BEIR dataset")
    s.add_argument("dataset")
    s.add_argument("--split", default="test")
    s.add_argument("--repeats", type=int, default=5)
    s.add_argument("--index-out", default="data/eval.idx")
    s.add_argument("--report", default="results.json")
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("hybrid", help="compare BM25, dense and fused rankings (needs runs/ from the Actions job)")
    s.add_argument("dataset")
    s.add_argument("--tune-split", default="train")
    s.add_argument("--runs", default="runs")
    s.add_argument("--report", default="results-hybrid.json")
    s.set_defaults(func=cmd_hybrid)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

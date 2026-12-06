"""Load a BEIR-format dataset, measure ranking quality and benchmark query latency.

BEIR layout (https://github.com/beir-cellar/beir):
    corpus.jsonl    {"_id": ..., "title": ..., "text": ...}
    queries.jsonl   {"_id": ..., "text": ...}
    qrels/test.tsv  query-id <tab> corpus-id <tab> score   (with a header row)
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path

from .index import InvertedIndex
from .search import Searcher, parse
from .tokenizer import Analyzer


def load_corpus(folder: Path):
    with open(folder / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            yield row["_id"], f"{row.get('title', '')}\n{row.get('text', '')}"


def load_queries(folder: Path, split: str = "test") -> tuple[dict[str, str], dict[str, dict[str, int]]]:
    qrels: dict[str, dict[str, int]] = {}
    with open(folder / "qrels" / f"{split}.tsv", encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            qid, did, score = line.rstrip("\n").split("\t")
            if int(score) > 0:
                qrels.setdefault(qid, {})[did] = int(score)
    queries = {}
    with open(folder / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["_id"] in qrels:
                queries[row["_id"]] = row["text"]
    return queries, qrels


def build_index(folder: Path, analyzer: Analyzer | None = None) -> tuple[InvertedIndex, float]:
    start = time.perf_counter()
    index = InvertedIndex(analyzer)
    for doc_id, text in load_corpus(folder):
        index.add(doc_id, text)
    index.finalize()
    return index, time.perf_counter() - start


# ------------------------------------------------------------------ metrics


def ndcg_at_k(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    dcg = sum((2 ** relevant.get(d, 0) - 1) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def recall_at_k(ranked: list[str], relevant: dict[str, int], k: int = 100) -> float:
    return len(set(ranked[:k]) & relevant.keys()) / len(relevant)


def mrr_at_k(ranked: list[str], relevant: dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if d in relevant:
            return 1 / (i + 1)
    return 0.0


def quality(index: InvertedIndex, queries: dict[str, str], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    searcher = Searcher(index)
    n, r, m = [], [], []
    for qid, text in queries.items():
        # Queries are natural-language claims: strip quote marks so they aren't read as phrases.
        ranked = [h.doc_id for h in searcher.search(text.replace('"', " "), k=100)]
        n.append(ndcg_at_k(ranked, qrels[qid]))
        r.append(recall_at_k(ranked, qrels[qid]))
        m.append(mrr_at_k(ranked, qrels[qid]))
    return {"ndcg@10": statistics.mean(n), "recall@100": statistics.mean(r), "mrr@10": statistics.mean(m)}


# ---------------------------------------------------------------- latency


def same_ranking(a: list[tuple[float, int]], b: list[tuple[float, int]], tol: float = 1e-9) -> bool:
    """True if two top-k lists agree. Documents whose scores differ by less than `tol` count as
    tied, since summing the same terms in a different order can change the last bits of a float."""
    if len(a) != len(b):
        return False
    if any(abs(x - y) > tol for (x, _), (y, _) in zip(a, b)):
        return False
    canon = lambda r: sorted(r, key=lambda e: (-round(e[0] / tol), e[1]))
    return [d for _, d in canon(a)] == [d for _, d in canon(b)]


STRATEGIES = ("exhaustive", "maxscore", "taat-maxscore")


def benchmark(index: InvertedIndex, queries: list[str], k: int = 10, repeats: int = 5) -> dict:
    """Median-of-repeats latency per query for every strategy, plus an exactness check."""
    searcher = Searcher(index)
    fns = {
        "exhaustive": searcher.top_k_exhaustive,
        "maxscore": searcher.top_k_maxscore,
        "taat-maxscore": searcher.top_k_taat_maxscore,
    }
    parsed = [parse(index, q.replace('"', " ")).terms for q in queries]
    out: dict = {"queries": len(parsed), "k": k}
    results = {}
    for strategy in STRATEGIES:
        fn = fns[strategy]
        for terms in parsed:  # warm-up
            fn(terms, k)
        per_query, res, scored = [], [], []
        for terms in parsed:
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                r = fn(terms, k)
                times.append(time.perf_counter() - t0)
            per_query.append(statistics.median(times) * 1000)
            res.append(r)
            scored.append(searcher.last_scored)
        results[strategy] = res
        out[strategy] = {
            "mean_ms": statistics.mean(per_query),
            "median_ms": statistics.median(per_query),
            "p95_ms": sorted(per_query)[int(0.95 * (len(per_query) - 1))],
            "mean_docs_scored": statistics.mean(scored),
        }
    base = out["exhaustive"]["mean_ms"]
    for strategy in STRATEGIES[1:]:
        bad = sum(not same_ranking(a, b) for a, b in zip(results["exhaustive"], results[strategy]))
        out[strategy]["mismatched_queries"] = bad
        out[strategy]["speedup_mean"] = base / out[strategy]["mean_ms"]
    return out


# ------------------------------------------------------------------ hybrid


def bm25_run(index: InvertedIndex, queries: dict[str, str], depth: int = 100) -> dict[str, list[tuple[str, float]]]:
    searcher = Searcher(index)
    return {qid: [(h.doc_id, h.score) for h in searcher.search(text.replace('"', " "), k=depth)] for qid, text in queries.items()}


def load_run(path: Path) -> dict[str, list[tuple[str, float]]]:
    raw = json.loads(Path(path).read_text())
    return {qid: [(d, s) for d, s in results] for qid, results in raw.items()}


def run_metrics(run: dict[str, list[tuple[str, float]]], qrels: dict[str, dict[str, int]]) -> dict[str, float]:
    n, r, m = [], [], []
    for qid, relevant in qrels.items():
        ranked = [d for d, _ in run.get(qid, [])]
        n.append(ndcg_at_k(ranked, relevant))
        r.append(recall_at_k(ranked, relevant))
        m.append(mrr_at_k(ranked, relevant))
    return {"ndcg@10": statistics.mean(n), "recall@100": statistics.mean(r), "mrr@10": statistics.mean(m)}

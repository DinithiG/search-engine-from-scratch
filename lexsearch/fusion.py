"""Combine ranked lists from different retrievers (hybrid search). Standard library only.

A "run" maps each query id to its ranked results: {qid: [(doc_id, score), ...]}, best first.

Two fusion methods:

* Reciprocal rank fusion (Cormack, Clarke & Buettcher, 2009). Each list votes 1 / (k + rank)
  for every document it returns. Only ranks are used, so BM25 scores (unbounded) and cosine
  similarities (between -1 and 1) never have to be put on the same scale. k = 60 is the value
  from the paper.

* Linear combination of min-max normalised scores: alpha * dense + (1 - alpha) * bm25, with
  each list's scores rescaled to [0, 1] per query. It can beat RRF, but alpha has to be tuned,
  so we tune it on training queries and report it on the test queries.
"""

from __future__ import annotations

from typing import Iterable

Run = dict[str, list[tuple[str, float]]]


def rrf(runs: Iterable[Run], k: int = 60, depth: int = 100) -> Run:
    fused: Run = {}
    runs = list(runs)
    qids = set().union(*(r.keys() for r in runs))
    for qid in qids:
        scores: dict[str, float] = {}
        for run in runs:
            for rank, (doc, _) in enumerate(run.get(qid, [])[:depth], start=1):
                scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
        fused[qid] = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:depth]
    return fused


def _min_max(results: list[tuple[str, float]]) -> dict[str, float]:
    if not results:
        return {}
    values = [s for _, s in results]
    lo, hi = min(values), max(values)
    if hi == lo:
        return {d: 1.0 for d, _ in results}
    return {d: (s - lo) / (hi - lo) for d, s in results}


def linear(sparse: Run, dense: Run, alpha: float, depth: int = 100) -> Run:
    """alpha = 0 is pure BM25, alpha = 1 is pure dense. Missing documents count as 0."""
    fused: Run = {}
    for qid in set(sparse) | set(dense):
        a = _min_max(sparse.get(qid, [])[:depth])
        b = _min_max(dense.get(qid, [])[:depth])
        scores = {d: (1 - alpha) * a.get(d, 0.0) + alpha * b.get(d, 0.0) for d in a.keys() | b.keys()}
        fused[qid] = sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:depth]
    return fused


def tune_alpha(sparse: Run, dense: Run, metric, steps: int = 20) -> tuple[float, float]:
    """Grid-search alpha in [0, 1]. `metric(run) -> float` should score a run on tuning queries."""
    best = (0.0, -1.0)
    for i in range(steps + 1):
        alpha = i / steps
        value = metric(linear(sparse, dense, alpha))
        if value > best[1]:
            best = (alpha, value)
    return best

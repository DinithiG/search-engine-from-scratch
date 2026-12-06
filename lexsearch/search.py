"""Query processing: BM25 ranking (exhaustive and MaxScore), phrase matching and exclusions.

Query syntax
    protein folding              ranked by BM25 over both words
    "gene expression" cancer     the quoted phrase must appear, word for word
    vaccine -influenza           documents containing 'influenza' are excluded

Three top-k strategies return the same results (up to floating-point ties):

* exhaustive  term-at-a-time: score every document that contains any query term.
* maxscore    document-at-a-time with MaxScore pruning (Turtle & Flood, 1995). Query
              terms are sorted by the most they could ever add to a score. Once the
              top-k heap is full, terms whose combined upper bound can't beat the k-th
              best score become "non-essential": documents that only contain those
              terms are never scored, and the remaining terms are only probed when a
              document still has a chance of entering the top k.
* taat-maxscore  the same bounds applied term-at-a-time. Terms are processed from the
              highest bound down. Once the remaining terms' bounds can't lift a new
              document past the k-th best partial score, no new documents are
              admitted, hopeless candidates are dropped, and long postings lists of
              common words are only probed for the surviving candidates. This keeps
              Python's fast inner loops while skipping most of the work.
"""

from __future__ import annotations

import heapq
import re
from bisect import bisect_left
from dataclasses import dataclass

from .index import InvertedIndex

_PHRASE_RE = re.compile(r'"([^"]+)"')


@dataclass
class Query:
    terms: list[str]  # all positive terms, used for ranking (phrase words included)
    phrases: list[list[str]]  # each phrase as its terms, in order
    phrase_offsets: list[list[int]]  # token offsets within each phrase (stop words leave gaps)
    excluded: list[str]


@dataclass
class Hit:
    doc_id: str
    score: float


def parse(index: InvertedIndex, text: str) -> Query:
    analyzer = index.analyzer
    phrases, offsets = [], []
    for raw in _PHRASE_RE.findall(text):
        pairs = analyzer.terms_with_positions(raw)
        if pairs:
            base = pairs[0][1]
            phrases.append([t for t, _ in pairs])
            offsets.append([p - base for _, p in pairs])
    rest = _PHRASE_RE.sub(" ", text)
    excluded = []
    for word in re.findall(r"(?:^|\s)-(\S+)", rest):
        excluded.extend(analyzer.terms(word))
    rest = re.sub(r"(?:^|\s)-\S+", " ", rest)
    terms = analyzer.terms(rest) + [t for ph in phrases for t in ph]
    # Repeated query words count once; unknown words can't match anything.
    seen, unique = set(), []
    for t in terms:
        if t not in seen and t in index.postings:
            seen.add(t)
            unique.append(t)
    return Query(unique, phrases, offsets, excluded)


class Searcher:
    def __init__(self, index: InvertedIndex):
        self.index = index
        self.last_scored = 0  # documents whose score was computed by the last top-k call

    # ------------------------------------------------------------- public

    def search(self, text: str, k: int = 10, strategy: str = "taat-maxscore") -> list[Hit]:
        q = parse(self.index, text)
        allowed = self._filter(q)
        if strategy == "taat-maxscore":
            ranked = self.top_k_taat_maxscore(q.terms, k, allowed)
        elif strategy == "maxscore":
            ranked = self.top_k_maxscore(q.terms, k, allowed)
        elif strategy == "exhaustive":
            ranked = self.top_k_exhaustive(q.terms, k, allowed)
        else:
            raise ValueError(f"unknown strategy {strategy!r}")
        return [Hit(self.index.doc_ids[d], s) for s, d in ranked]

    # ---------------------------------------------------------- filtering

    def _filter(self, q: Query):
        """Returns a predicate for phrase / exclusion constraints, or None if there are none."""
        if not q.phrases and not q.excluded:
            return None
        must: set[int] | None = None
        for terms, offsets in zip(q.phrases, q.phrase_offsets):
            docs = self.phrase_docs(terms, offsets)
            must = docs if must is None else must & docs
        banned: set[int] = set()
        for t in q.excluded:
            if t in self.index.postings:
                banned.update(self.index.postings[t].docs)
        if must is not None:
            must -= banned
            return must.__contains__
        return lambda d: d not in banned

    def phrase_docs(self, terms: list[str], offsets: list[int]) -> set[int]:
        """Documents where `terms` appear at the given relative positions."""
        if any(t not in self.index.postings for t in terms):
            return set()
        lists = [self.index.postings[t] for t in terms]
        # Intersect doc ids, starting from the rarest term.
        order = sorted(range(len(terms)), key=lambda i: len(lists[i].docs))
        candidates = set(lists[order[0]].docs)
        for i in order[1:]:
            candidates.intersection_update(lists[i].docs)
            if not candidates:
                return set()
        positions = [self.index.positions(t) for t in terms]
        hits = set()
        for d in candidates:
            slots = [positions[i][bisect_left(lists[i].docs, d)] for i in range(len(terms))]
            later = [set(s) for s in slots[1:]]
            for start in slots[0]:
                if all(start + offsets[j + 1] in later[j] for j in range(len(later))):
                    hits.add(d)
                    break
        return hits

    # ------------------------------------------------- top-k: exhaustive

    def top_k_exhaustive(self, terms: list[str], k: int, allowed=None) -> list[tuple[float, int]]:
        """Term-at-a-time: accumulate a score for every matching document, then take the top k."""
        idx = self.index
        k1, b = idx.params.k1, idx.params.b
        lens, avgdl = idx.doc_lens, idx.avgdl
        acc: dict[int, float] = {}
        for t in terms:
            p = idx.postings[t]
            w = idx.idf[t] * (k1 + 1)
            for d, tf in zip(p.docs, p.tfs):
                acc[d] = acc.get(d, 0.0) + w * tf / (tf + k1 * (1 - b + b * lens[d] / avgdl))
        self.last_scored = len(acc)
        items = acc.items() if allowed is None else ((d, s) for d, s in acc.items() if allowed(d))
        # Sort by score, then by doc id so ties break the same way in both strategies.
        return [(s, d) for d, s in heapq.nsmallest(k, items, key=lambda x: (-x[1], x[0]))]

    # --------------------------------------------------- top-k: MaxScore

    def top_k_maxscore(self, terms: list[str], k: int, allowed=None) -> list[tuple[float, int]]:
        idx = self.index
        if not terms:
            return []
        k1, b = idx.params.k1, idx.params.b
        lens, avgdl = idx.doc_lens, idx.avgdl

        # Sort terms by upper bound, smallest first; prefix[i] = sum of bounds of terms[0..i].
        terms = sorted(terms, key=lambda t: idx.upper_bound[t])
        n = len(terms)
        docs = [idx.postings[t].docs for t in terms]
        tfs = [idx.postings[t].tfs for t in terms]
        weights = [idx.idf[t] * (k1 + 1) for t in terms]
        prefix, total = [], 0.0
        for t in terms:
            total += idx.upper_bound[t]
            prefix.append(total)
        cursor = [0] * n
        size = [len(d) for d in docs]

        scored = 0
        heap: list[tuple[float, int]] = []  # min-heap of (score, -doc): weakest result on top
        threshold = 0.0
        first_essential = 0  # terms[first_essential:] are essential

        while True:
            # The next candidate is the smallest current doc among essential terms.
            d = None
            for i in range(first_essential, n):
                c = cursor[i]
                if c < size[i]:
                    x = docs[i][c]
                    if d is None or x < d:
                        d = x
            if d is None:
                break

            scored += 1
            norm = k1 * (1 - b + b * lens[d] / avgdl)
            score = 0.0
            for i in range(first_essential, n):
                c = cursor[i]
                if c < size[i] and docs[i][c] == d:
                    tf = tfs[i][c]
                    score += weights[i] * tf / (tf + norm)
                    cursor[i] = c + 1

            # Probe non-essential terms, most valuable first, while the doc can still qualify.
            for i in range(first_essential - 1, -1, -1):
                if score + prefix[i] <= threshold:
                    break
                c = bisect_left(docs[i], d, cursor[i])
                cursor[i] = c
                if c < size[i] and docs[i][c] == d:
                    tf = tfs[i][c]
                    score += weights[i] * tf / (tf + norm)
            else:
                if allowed is not None and not allowed(d):
                    continue
                entry = (score, -d)
                if len(heap) < k:
                    heapq.heappush(heap, entry)
                elif entry > heap[0]:
                    heapq.heapreplace(heap, entry)
                else:
                    continue
                if len(heap) == k:
                    threshold = heap[0][0]
                    while first_essential < n and prefix[first_essential] <= threshold:
                        first_essential += 1
                    if first_essential == n:
                        break

        self.last_scored = scored
        return [(s, -nd) for s, nd in sorted(heap, key=lambda e: (-e[0], -e[1]))]

    # ---------------------------------------------- top-k: TAAT MaxScore

    def top_k_taat_maxscore(self, terms: list[str], k: int, allowed=None) -> list[tuple[float, int]]:
        idx = self.index
        if not terms:
            return []
        k1, b = idx.params.k1, idx.params.b
        lens, avgdl = idx.doc_lens, idx.avgdl

        terms = sorted(terms, key=lambda t: -idx.upper_bound[t])
        # remaining[i] = the most terms[i:] could still add to any one document
        remaining = [0.0] * (len(terms) + 1)
        for i in range(len(terms) - 1, -1, -1):
            remaining[i] = remaining[i + 1] + idx.upper_bound[terms[i]]

        def kth_best(acc: dict[int, float]) -> float:
            pool = list(acc.values()) if allowed is None else [v for d, v in acc.items() if allowed(d)]
            return heapq.nlargest(k, pool)[-1] if len(pool) >= k else 0.0

        acc: dict[int, float] = {}
        admitting = True
        admitted = 0
        for i, t in enumerate(terms):
            p = idx.postings[t]
            docs, tfs = p.docs, p.tfs
            w = idx.idf[t] * (k1 + 1)

            if admitting and len(acc) >= k:
                kth = kth_best(acc)
                if remaining[i] < kth:
                    # A document not seen yet can't reach the top k any more.
                    admitting = False
                    admitted = len(acc)
                    acc = {d: v for d, v in acc.items() if v + remaining[i] >= kth}
            elif not admitting:
                kth = kth_best(acc)
                acc = {d: v for d, v in acc.items() if v + remaining[i] >= kth}

            if admitting:
                get = acc.get
                for d, tf in zip(docs, tfs):
                    acc[d] = get(d, 0.0) + w * tf / (tf + k1 * (1 - b + b * lens[d] / avgdl))
            elif len(acc) * 16 < len(docs):
                # Few candidates, long list: binary-search each candidate.
                n = len(docs)
                for d in sorted(acc):
                    j = bisect_left(docs, d)
                    if j < n and docs[j] == d:
                        tf = tfs[j]
                        acc[d] += w * tf / (tf + k1 * (1 - b + b * lens[d] / avgdl))
            else:
                for d, tf in zip(docs, tfs):
                    if d in acc:
                        acc[d] += w * tf / (tf + k1 * (1 - b + b * lens[d] / avgdl))

        self.last_scored = admitted if not admitting else len(acc)
        items = acc.items() if allowed is None else ((d, s) for d, s in acc.items() if allowed(d))
        return [(s, d) for d, s in heapq.nsmallest(k, items, key=lambda x: (-x[1], x[0]))]

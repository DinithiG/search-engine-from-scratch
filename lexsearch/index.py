"""A positional inverted index with BM25 statistics and compressed on-disk storage.

For every term the index keeps a postings list:

    "protein" -> doc ids  [4, 9, 31, ...]     (sorted, so they can be gap-encoded)
                 tfs      [2, 1, 5, ...]      (how often the term appears in each doc)
                 positions[[3, 40], [7], ...] (where it appears, for phrase queries)

It also stores what BM25 needs: document lengths, the average length, document
frequencies, and for each term an upper bound on the score it can contribute to any
document. That bound is what lets MaxScore (see search.py) skip documents safely.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path

from . import compression
from .tokenizer import Analyzer

MAGIC = b"LXS1"


@dataclass
class Postings:
    docs: list[int]
    tfs: list[int]
    positions: list[list[int]] | None = None  # filled lazily when a phrase query needs them


@dataclass
class BM25Params:
    k1: float = 1.2
    b: float = 0.75


@dataclass
class IndexStats:
    num_docs: int = 0
    num_terms: int = 0
    num_postings: int = 0
    num_positions: int = 0
    raw_bytes: int = 0  # size if every id / tf / position were a 4-byte int
    compressed_bytes: int = 0
    extra: dict = field(default_factory=dict)


class InvertedIndex:
    def __init__(self, analyzer: Analyzer | None = None, params: BM25Params | None = None):
        self.analyzer = analyzer or Analyzer()
        self.params = params or BM25Params()
        self.doc_ids: list[str] = []  # internal id -> external id
        self.doc_lens: list[int] = []
        self.avgdl = 0.0
        self.postings: dict[str, Postings] = {}
        self.idf: dict[str, float] = {}
        self.upper_bound: dict[str, float] = {}
        # Raw positions while building; compressed blobs after loading from disk.
        self._building_positions: dict[str, list[list[int]]] = {}
        self._pos_blob: memoryview | None = None
        self._pos_offsets: dict[str, int] = {}

    # ------------------------------------------------------------------ build

    def add(self, external_id: str, text: str) -> None:
        doc = len(self.doc_ids)
        self.doc_ids.append(external_id)
        by_term: dict[str, list[int]] = {}
        for term, pos in self.analyzer.terms_with_positions(text):
            by_term.setdefault(term, []).append(pos)
        self.doc_lens.append(sum(len(p) for p in by_term.values()))
        for term, positions in by_term.items():
            p = self.postings.get(term)
            if p is None:
                p = self.postings[term] = Postings([], [])
                self._building_positions[term] = []
            p.docs.append(doc)
            p.tfs.append(len(positions))
            self._building_positions[term].append(positions)

    def finalize(self) -> None:
        """Compute idf, average length and per-term score upper bounds."""
        n = len(self.doc_ids)
        self.avgdl = sum(self.doc_lens) / n if n else 0.0
        for term, p in self.postings.items():
            df = len(p.docs)
            # Lucene's BM25 idf: always positive, even for very common terms.
            self.idf[term] = math.log(1 + (n - df + 0.5) / (df + 0.5))
            best = max(self.term_score(term, d, tf) for d, tf in zip(p.docs, p.tfs))
            # A hair of headroom so floating-point rounding can never make a bound too small.
            self.upper_bound[term] = best * (1 + 1e-9)
        for term, pos in self._building_positions.items():
            self.postings[term].positions = pos

    def term_score(self, term: str, doc: int, tf: int) -> float:
        k1, b = self.params.k1, self.params.b
        norm = k1 * (1 - b + b * self.doc_lens[doc] / self.avgdl)
        # Same operation order as the search loops, so bounds match real scores.
        return self.idf[term] * (k1 + 1) * tf / (tf + norm)

    # ------------------------------------------------------------- positions

    def positions(self, term: str) -> list[list[int]]:
        """Positions for every doc in the term's postings, decoded on first use."""
        p = self.postings[term]
        if p.positions is None:
            assert self._pos_blob is not None
            offset = self._pos_offsets[term]
            out = []
            for tf in p.tfs:
                gaps, offset = compression.decode(self._pos_blob, tf, offset)
                out.append(compression.from_gaps(gaps))
            p.positions = out
        return p.positions

    # ------------------------------------------------------------ save / load

    def save(self, path: str | Path) -> IndexStats:
        """Write the index to one file: a JSON header, then VByte-compressed postings."""
        stats = self.stats()
        postings_blob = bytearray()
        positions_blob = bytearray()
        terms_meta = {}
        for term, p in self.postings.items():
            post_off = len(postings_blob)
            compression.encode(compression.to_gaps(p.docs), postings_blob)
            compression.encode(p.tfs, postings_blob)
            pos_off = len(positions_blob)
            for doc_positions in self.positions(term):
                compression.encode(compression.to_gaps(doc_positions), positions_blob)
            terms_meta[term] = [len(p.docs), post_off, pos_off, self.upper_bound[term]]

        doc_lens_blob = compression.encode(self.doc_lens)
        header = {
            "version": 1,
            "k1": self.params.k1,
            "b": self.params.b,
            "stemming": self.analyzer.use_stemming,
            "stop_words": self.analyzer.remove_stop_words,
            "doc_ids": self.doc_ids,
            "terms": terms_meta,
            "sizes": [len(doc_lens_blob), len(postings_blob), len(positions_blob)],
        }
        header_bytes = json.dumps(header, separators=(",", ":")).encode()
        with open(path, "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<I", len(header_bytes)))
            f.write(header_bytes)
            f.write(doc_lens_blob)
            f.write(postings_blob)
            f.write(positions_blob)
        stats.compressed_bytes = len(doc_lens_blob) + len(postings_blob) + len(positions_blob)
        stats.extra["file_bytes"] = Path(path).stat().st_size
        return stats

    @classmethod
    def load(cls, path: str | Path) -> "InvertedIndex":
        data = memoryview(Path(path).read_bytes())
        if bytes(data[:4]) != MAGIC:
            raise ValueError(f"{path} is not a lexsearch index")
        (hlen,) = struct.unpack("<I", data[4:8])
        header = json.loads(bytes(data[8 : 8 + hlen]))
        idx = cls(
            Analyzer(use_stemming=header["stemming"], remove_stop_words=header["stop_words"]),
            BM25Params(header["k1"], header["b"]),
        )
        idx.doc_ids = header["doc_ids"]
        start = 8 + hlen
        lens_size, post_size, _ = header["sizes"]
        idx.doc_lens, _ = compression.decode(data, len(idx.doc_ids), start)
        post_blob = data[start + lens_size : start + lens_size + post_size]
        idx._pos_blob = data[start + lens_size + post_size :]
        n = len(idx.doc_ids)
        idx.avgdl = sum(idx.doc_lens) / n if n else 0.0
        for term, (df, post_off, pos_off, ub) in header["terms"].items():
            gaps, off = compression.decode(post_blob, df, post_off)
            tfs, _ = compression.decode(post_blob, df, off)
            idx.postings[term] = Postings(compression.from_gaps(gaps), tfs)
            idx._pos_offsets[term] = pos_off
            idx.idf[term] = math.log(1 + (n - df + 0.5) / (df + 0.5))
            idx.upper_bound[term] = ub
        return idx

    # ----------------------------------------------------------------- stats

    def stats(self) -> IndexStats:
        s = IndexStats(num_docs=len(self.doc_ids), num_terms=len(self.postings))
        for term, p in self.postings.items():
            s.num_postings += len(p.docs)
            s.num_positions += sum(p.tfs)
        # doc ids + tfs + positions + doc lengths, at 4 bytes each
        s.raw_bytes = 4 * (2 * s.num_postings + s.num_positions + s.num_docs)
        return s

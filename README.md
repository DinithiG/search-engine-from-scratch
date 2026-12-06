# Keyword Search Engine, from scratch

A BM25 search engine written in pure Python with **no dependencies**: tokeniser, Porter stemmer,
positional inverted index, compressed on-disk format, phrase and exclusion queries, and two
dynamic-pruning algorithms (MaxScore, document-at-a-time and term-at-a-time). It is evaluated
on two public [BEIR](https://github.com/beir-cellar/beir) benchmarks.

This is the "lexical" half of modern retrieval. Vector search finds text by meaning; BM25 finds
it by the exact words, and hybrid RAG systems usually run both. So this repo also fuses the
engine's results with a sentence-embedding model (see [Hybrid search](#hybrid-search)), which
lifts SciFact nDCG@10 from 0.692 to **0.736**.

**[Try the live demo](https://dinithigunawardena.vercel.app/search)**: this engine's Python
code running in your browser (Pyodide), side by side with semantic and hybrid search.

```text
$ python -m lexsearch search data/scifact.idx '"gene expression" cancer -mouse' -k 5
5 results in 5.99 ms (index loaded in 261 ms)
  1. 23830488       8.817
  2. 17021845       8.619
  3. 31591262       8.163
  4. 6790197        8.090
  5. 9239963        8.083
```

## Results

All numbers come from `python -m lexsearch eval` and are saved in
[`results-scifact.json`](results-scifact.json) and [`results-fiqa.json`](results-fiqa.json)
(Python 3.12, one thread, Apple Silicon laptop).

### Ranking quality

| Dataset | Docs | Test queries | nDCG@10 | Recall@100 | MRR@10 | BEIR BM25 baseline (nDCG@10) |
|---|---:|---:|---:|---:|---:|---:|
| SciFact (scientific claims) | 5,183 | 300 | **0.692** | 0.931 | 0.653 | 0.665 |
| FiQA (financial Q&A) | 57,638 | 648 | **0.253** | 0.560 | 0.311 | 0.236 |

The baseline is Elasticsearch BM25 as reported in the BEIR paper (Thakur et al., 2021).
This engine scores slightly higher on both datasets.

What each analysis step is worth (nDCG@10):

| Configuration | SciFact | FiQA |
|---|---:|---:|
| Stemming + stop words (default) | **0.692** | **0.253** |
| Without the Porter stemmer | 0.666 | 0.230 |
| Without stop-word removal | 0.689 | 0.247 |

### Query speed (mean latency per query, top 10)

| Strategy | SciFact | FiQA | Docs scored per query (FiQA) | Same results as exhaustive |
|---|---:|---:|---:|---|
| Exhaustive (score every match) | 1.35 ms | 10.13 ms | 18,433 | (reference) |
| MaxScore, document-at-a-time | 1.41 ms | 7.44 ms | 5,167 | ✓ all 648 queries |
| **MaxScore, term-at-a-time** | **0.56 ms** | **3.82 ms** | 6,111 | ✓ all 648 queries |

Term-at-a-time MaxScore is **2.4x faster on SciFact and 2.65x faster on FiQA** while returning
exactly the same top 10. At top 100 it is 1.14x and 1.78x faster.

**Why the classic version barely helps here.** Document-at-a-time MaxScore scores 3.6x fewer
documents than exhaustive search, yet on SciFact it is no faster. Comparing documents scored
with time spent showed the cost had moved, not gone: for every candidate document it loops over all query terms in
interpreted Python, which costs more than the tight `zip` loop the exhaustive scorer runs
over postings. The term-at-a-time version applies the same upper bounds but keeps the fast
inner loops: it processes the rarest words first, stops admitting new documents once no
unseen document can reach the top k, prunes hopeless candidates, and binary-searches the long
postings lists of common words only for the survivors.

### Index size

| | SciFact | FiQA |
|---|---:|---:|
| Postings + positions as 4-byte integers | 6.93 MB | 41.71 MB |
| With gap encoding + variable-byte compression | 2.01 MB | 12.03 MB |
| **Compression** | **3.45x** | **3.47x** |

Reloading the saved index gives bit-identical scores.

### Hybrid search

BM25 misses documents that use different words for the same idea; embeddings miss exact
terms, numbers and rare names. Fusing the two ranked lists fixes much of both. The dense half
uses [bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (33M parameters,
exact cosine search) and is computed by [`scripts/dense_runs.py`](scripts/dense_runs.py) in
GitHub Actions, since it needs PyTorch. The fusion code in
[`lexsearch/fusion.py`](lexsearch/fusion.py) is standard-library only.

From `python -m lexsearch hybrid`, saved in
[`results-hybrid-scifact.json`](results-hybrid-scifact.json) and
[`results-hybrid-fiqa.json`](results-hybrid-fiqa.json) (nDCG@10, with Recall@100 in brackets):

| Method | SciFact (300 queries) | FiQA (648 queries) |
|---|---:|---:|
| BM25 (this engine) | 0.692 (0.931) | 0.253 (0.560) |
| Dense (bge-small-en-v1.5) | 0.713 (0.942) | 0.404 (0.696) |
| Hybrid: reciprocal rank fusion (k = 60) | 0.726 (0.968) | 0.366 (0.697) |
| **Hybrid: linear fusion, tuned alpha** | **0.736** (0.972) | **0.418** (0.701) |

- **Reciprocal rank fusion** uses only ranks, so it needs no tuning and no score
  normalisation. On SciFact, where both retrievers are strong, it beats each of them on every
  metric. On FiQA it scores *below* dense alone: BM25 is much weaker there, and RRF gives both
  lists an equal vote.
- **Linear fusion** min-max normalises each list's scores and mixes them as
  `alpha * dense + (1 - alpha) * bm25`, so it can lean towards the stronger retriever. Alpha was
  tuned on held-out queries (SciFact's 809 training queries, giving 0.60; FiQA's 500 dev
  queries, giving 0.75) and then applied unchanged to the test queries. It is the best method
  on both datasets: +6% over BM25 and +3% over dense on SciFact, +3.5% over dense on FiQA.
- Hybrid recall@100 is higher than either retriever alone on both datasets: the two find
  different relevant documents, which matters most when results feed a reranker or an LLM.

## How it works

```
text ──► Analyzer ──► InvertedIndex ──► save() ──► .idx file
         normalise     postings per term          VByte + gaps
         tokenise      doc ids, tfs, positions
         stop words    BM25 stats + upper bounds
         Porter stem
                                   query ──► parse ──► phrase / exclusion filter ──► top-k (MaxScore) ──► hits
```

| File | What it does |
|---|---|
| [`tokenizer.py`](lexsearch/tokenizer.py) | Unicode folding, tokenising, stop words, and the Porter (1980) stemmer implemented from the paper |
| [`index.py`](lexsearch/index.py) | Positional inverted index, BM25 statistics, per-term score upper bounds, binary save / load |
| [`compression.py`](lexsearch/compression.py) | Delta (gap) encoding and variable-byte integer compression |
| [`search.py`](lexsearch/search.py) | Query parser, phrase matching, exclusions, and the three top-k strategies |
| [`evaluate.py`](lexsearch/evaluate.py) | BEIR loader, nDCG@10 / Recall@100 / MRR@10, latency benchmark and exactness checks |

**BM25.** Each query term adds `idf · tf·(k1+1) / (tf + k1·(1 − b + b·dl/avgdl))`, with
k1 = 1.2, b = 0.75 and Lucene's always-positive idf `ln(1 + (N − df + 0.5)/(df + 0.5))`.

**Upper bounds.** At index time each term records the highest score it gives any document.
MaxScore uses these bounds to prove that a document can't enter the top k without scoring it.
The bounds carry a 10⁻⁹ safety margin so floating-point rounding can never make one too low.

**Phrases.** Positions count every token, stop words included, so `"expression of the gene"`
only matches those words at exactly those gaps.

**Exactness.** Summing the same term scores in a different order can change the last bits of a
float, which can swap two documents with equal scores. The benchmark therefore treats scores
within 10⁻⁹ as ties, and still flags any real difference.

## Run it

Requires Python 3.10+. Nothing to install.

```bash
# get a BEIR dataset
mkdir -p data && cd data
curl -LO https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip && unzip scifact.zip && cd ..

python -m lexsearch index data/scifact data/scifact.idx      # build + save
python -m lexsearch search data/scifact.idx "vitamin D deficiency"
python -m lexsearch search data/scifact.idx '"gene expression" cancer -mouse' -k 5
python -m lexsearch eval data/scifact                         # quality + latency report

# hybrid: needs the dense run files in runs/ (committed by the GitHub Actions job)
python -m lexsearch hybrid data/scifact --tune-split train --report results-hybrid-scifact.json
```

Use it from Python:

```python
from lexsearch import InvertedIndex, Searcher

index = InvertedIndex()
index.add("a", "Gene expression in lung cancer cells")
index.add("b", "Cancer gene therapy changes protein expression")
index.finalize()

for hit in Searcher(index).search('"gene expression" cancer'):
    print(hit.doc_id, round(hit.score, 3))
```

## Tests

```bash
python -m unittest discover -s tests -t . -v
```

22 tests, covering:
- the stemmer against Porter's reference words
- compression round trips
- a BM25 score checked by hand against the formula
- phrase and exclusion queries
- save / load round trips
- a randomised check that both MaxScore variants match exhaustive search on 20 random corpora
- reciprocal rank fusion and linear fusion, checked by hand

## Possible next steps

- **Block-Max WAND.** Store a bound per block of postings, not one per term, for tighter pruning.
- **Approximate vector search.** Replace exact cosine search with an HNSW graph for large corpora.
- **Reranking.** Rescore the hybrid top 100 with a cross-encoder.
- **Field weighting.** Score title matches separately (BM25F).
- **SIMD-friendly compression.** Try PForDelta, and port the hot loops to NumPy or Rust.

## License

MIT

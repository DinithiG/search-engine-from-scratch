"""Run with:  python -m unittest -v"""

import math
import random
import tempfile
import unittest
from pathlib import Path

from lexsearch import Analyzer, BM25Params, InvertedIndex, Searcher, stem
from lexsearch import compression, fusion
from lexsearch.evaluate import ndcg_at_k, same_ranking


class TestStemmer(unittest.TestCase):
    # Examples from Porter (1980) and the reference vocabulary.
    CASES = {
        "caresses": "caress", "ponies": "poni", "ties": "ti", "caress": "caress", "cats": "cat",
        "feed": "feed", "agreed": "agre", "plastered": "plaster", "bled": "bled",
        "motoring": "motor", "sing": "sing", "conflated": "conflat", "troubled": "troubl",
        "sized": "size", "hopping": "hop", "tanned": "tan", "falling": "fall", "hissing": "hiss",
        "fizzed": "fizz", "failing": "fail", "filing": "file", "happy": "happi", "sky": "sky",
        "relational": "relat", "conditional": "condit", "rational": "ration",
        "generalization": "gener", "hopeful": "hope", "goodness": "good", "adjustment": "adjust",
        "connection": "connect", "connected": "connect", "connecting": "connect",
        "running": "run", "effective": "effect", "probate": "probat", "rate": "rate",
        "cease": "ceas", "controll": "control", "roll": "roll",
    }

    def test_reference_words(self):
        for word, expected in self.CASES.items():
            with self.subTest(word=word):
                self.assertEqual(stem(word), expected)


class TestAnalyzer(unittest.TestCase):
    def test_pipeline(self):
        a = Analyzer()
        self.assertEqual(a.terms("The Running Connections!"), ["run", "connect"])

    def test_accents_fold(self):
        self.assertEqual(Analyzer(use_stemming=False).terms("Café naïve"), ["cafe", "naive"])

    def test_positions_keep_stop_word_gaps(self):
        self.assertEqual(Analyzer().terms_with_positions("cancer of the lung"), [("cancer", 0), ("lung", 3)])


class TestCompression(unittest.TestCase):
    def test_round_trip(self):
        rng = random.Random(7)
        nums = [0, 1, 127, 128, 255, 16383, 16384, 2**31] + [rng.randrange(10**7) for _ in range(500)]
        buf = compression.encode(nums)
        out, end = compression.decode(buf, len(nums))
        self.assertEqual(out, nums)
        self.assertEqual(end, len(buf))

    def test_small_numbers_take_one_byte(self):
        self.assertEqual(len(compression.encode([1, 2, 127])), 3)
        self.assertEqual(len(compression.encode([128])), 2)

    def test_gaps(self):
        self.assertEqual(compression.to_gaps([3, 7, 12]), [3, 4, 5])
        self.assertEqual(compression.from_gaps([3, 4, 5]), [3, 7, 12])


def tiny_index():
    idx = InvertedIndex(Analyzer(use_stemming=False))
    idx.add("d0", "apple banana apple")
    idx.add("d1", "banana cherry")
    idx.add("d2", "cherry cherry cherry date")
    idx.add("d3", "the quick brown fox jumps over the lazy dog")
    idx.finalize()
    return idx


class TestBM25(unittest.TestCase):
    def test_score_matches_formula(self):
        idx = tiny_index()
        n, df, tf = 4, 1, 2  # "apple" is only in d0, twice
        dl = 3
        avgdl = (3 + 2 + 4 + 6) / 4  # d3 keeps 6 terms after stop-word removal
        k1, b = 1.2, 0.75
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        expected = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
        hits = Searcher(idx).search("apple")
        self.assertEqual(hits[0].doc_id, "d0")
        self.assertAlmostEqual(hits[0].score, expected, places=12)

    def test_more_occurrences_rank_higher(self):
        hits = Searcher(tiny_index()).search("cherry")
        self.assertEqual([h.doc_id for h in hits], ["d2", "d1"])


class TestQueries(unittest.TestCase):
    def setUp(self):
        self.idx = InvertedIndex()
        self.idx.add("a", "Gene expression in lung cancer cells")
        self.idx.add("b", "Cancer gene therapy changes expression of proteins")
        self.idx.add("c", "Expression of the gene was measured in mice")
        self.idx.finalize()
        self.s = Searcher(self.idx)

    def test_phrase(self):
        self.assertEqual([h.doc_id for h in self.s.search('"gene expression"')], ["a"])

    def test_phrase_with_stop_word(self):
        self.assertEqual({h.doc_id for h in self.s.search('"expression of the gene"')}, {"c"})

    def test_exclusion(self):
        ids = {h.doc_id for h in self.s.search("gene expression -mice")}
        self.assertEqual(ids, {"a", "b"})

    def test_unknown_word(self):
        self.assertEqual(self.s.search("zebra"), [])


class TestMaxScoreIsExact(unittest.TestCase):
    """Both MaxScore variants must return the same top k as scoring every document."""

    def test_random_corpora(self):
        rng = random.Random(42)
        vocab = [f"w{i}" for i in range(300)]
        weights = [1 / (i + 1) for i in range(len(vocab))]  # Zipf-like word frequencies
        for trial in range(20):
            idx = InvertedIndex(Analyzer(use_stemming=False, remove_stop_words=False))
            for d in range(rng.randint(50, 400)):
                idx.add(str(d), " ".join(rng.choices(vocab, weights, k=rng.randint(3, 60))))
            idx.finalize()
            s = Searcher(idx)
            for _ in range(25):
                terms = [t for t in set(rng.choices(vocab, k=rng.randint(1, 8))) if t in idx.postings]
                for k in (1, 5, 10, 50):
                    with self.subTest(trial=trial, terms=terms, k=k):
                        a = s.top_k_exhaustive(terms, k)
                        self.assertTrue(same_ranking(a, s.top_k_maxscore(terms, k)))
                        self.assertTrue(same_ranking(a, s.top_k_taat_maxscore(terms, k)))


class TestSameRanking(unittest.TestCase):
    def test_float_ties_are_equal(self):
        a = [(14.485601834297952, 3056), (14.485601834297952, 28681)]
        b = [(14.485601834297954, 28681), (14.485601834297952, 3056)]
        self.assertTrue(same_ranking(a, b))

    def test_real_differences_are_caught(self):
        self.assertFalse(same_ranking([(2.0, 1), (1.0, 2)], [(2.0, 1), (1.0, 3)]))
        self.assertFalse(same_ranking([(2.0, 1)], [(2.5, 1)]))


class TestFiltersWithPruning(unittest.TestCase):
    def test_exclusion_with_every_strategy(self):
        idx = InvertedIndex(Analyzer(use_stemming=False))
        for i in range(60):
            idx.add(str(i), ("alpha " * (i % 7 + 1)) + ("beta " if i % 3 == 0 else "") + ("gamma" if i % 5 == 0 else ""))
        idx.finalize()
        s = Searcher(idx)
        expected = [h.doc_id for h in s.search("alpha beta -gamma", k=10, strategy="exhaustive")]
        for strat in ("maxscore", "taat-maxscore"):
            got = [h.doc_id for h in s.search("alpha beta -gamma", k=10, strategy=strat)]
            self.assertEqual(sorted(got), sorted(expected), strat)
            self.assertTrue(all(int(d) % 5 for d in got))


class TestPersistence(unittest.TestCase):
    def test_save_load_round_trip(self):
        idx = InvertedIndex(params=BM25Params(k1=0.9, b=0.4))
        idx.add("x", "Neural networks learn representations of language")
        idx.add("y", "Search engines rank documents by relevance to a query")
        idx.add("z", "Language models are neural networks trained on text")
        idx.finalize()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.idx"
            stats = idx.save(path)
            self.assertLess(stats.compressed_bytes, stats.raw_bytes)
            loaded = InvertedIndex.load(path)
        for q in ["neural language", '"neural networks"', "query -search"]:
            with self.subTest(q=q):
                a = [(h.doc_id, round(h.score, 12)) for h in Searcher(idx).search(q)]
                b = [(h.doc_id, round(h.score, 12)) for h in Searcher(loaded).search(q)]
                self.assertEqual(a, b)


class TestFusion(unittest.TestCase):
    def test_rrf_rewards_agreement(self):
        a = {"q": [("x", 9.0), ("y", 5.0), ("z", 1.0)]}
        b = {"q": [("y", 0.9), ("w", 0.8), ("x", 0.1)]}
        fused = fusion.rrf([a, b])["q"]
        self.assertEqual([d for d, _ in fused][:2], ["y", "x"])  # both lists return y and x
        self.assertAlmostEqual(dict(fused)["y"], 1 / 62 + 1 / 61)

    def test_linear_endpoints(self):
        sparse = {"q": [("a", 10.0), ("b", 4.0), ("c", 1.0)]}
        dense = {"q": [("c", 0.9), ("b", 0.5), ("a", 0.2)]}
        self.assertEqual([d for d, _ in fusion.linear(sparse, dense, 0.0)["q"]], ["a", "b", "c"])
        self.assertEqual([d for d, _ in fusion.linear(sparse, dense, 1.0)["q"]], ["c", "b", "a"])

    def test_tune_alpha_finds_better_weight(self):
        sparse = {"q": [("bad", 3.0), ("good", 1.0)]}
        dense = {"q": [("good", 0.9), ("bad", 0.1)]}
        metric = lambda run: 1.0 if run["q"][0][0] == "good" else 0.0
        alpha, value = fusion.tune_alpha(sparse, dense, metric, steps=10)
        self.assertGreater(alpha, 0.5)
        self.assertEqual(value, 1.0)


class TestMetrics(unittest.TestCase):
    def test_ndcg(self):
        self.assertEqual(ndcg_at_k(["a", "b"], {"a": 1}), 1.0)
        self.assertAlmostEqual(ndcg_at_k(["b", "a"], {"a": 1}), 1 / math.log2(3))
        self.assertEqual(ndcg_at_k(["b"], {"a": 1}), 0.0)


if __name__ == "__main__":
    unittest.main()

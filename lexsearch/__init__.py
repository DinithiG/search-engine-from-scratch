"""lexsearch: a keyword search engine built from scratch in pure Python."""

from .index import BM25Params, InvertedIndex
from .search import Hit, Searcher
from .tokenizer import Analyzer, stem

__all__ = ["Analyzer", "BM25Params", "Hit", "InvertedIndex", "Searcher", "stem"]
__version__ = "0.1.0"

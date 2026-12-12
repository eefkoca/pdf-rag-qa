"""Retrievers: given a question, rank the chunks.

* ``TfidfRetriever``     - TF-IDF vectors + cosine similarity (scikit-learn).
* ``BM25Retriever``      - Okapi BM25, written out in NumPy so the formula is visible.
* ``EmbeddingRetriever`` - dense sentence embeddings (sentence-transformers); matches meaning,
                           so "When can I borrow books?" finds "The library opens at ...".
* ``HybridRetriever``    - combines two rankings with Reciprocal Rank Fusion.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunking import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str, remove_stop_words: bool = True) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    if remove_stop_words:
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS]
    return tokens


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


class Retriever:
    name = "base"

    def fit(self, chunks: list[Chunk]) -> "Retriever":
        raise NotImplementedError

    def scores(self, query: str) -> np.ndarray:
        raise NotImplementedError

    def search(self, query: str, k: int = 3) -> list[Hit]:
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[i], float(scores[i]), r + 1) for r, i in enumerate(order)]


class TfidfRetriever(Retriever):
    name = "tfidf"

    def __init__(self, stop_words: bool = True):
        self.vectorizer = TfidfVectorizer(stop_words="english" if stop_words else None, sublinear_tf=True)

    def fit(self, chunks: list[Chunk]) -> "TfidfRetriever":
        self.chunks = chunks
        self.matrix = self.vectorizer.fit_transform([c.text for c in chunks])
        return self

    def scores(self, query: str) -> np.ndarray:
        return cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]


class BM25Retriever(Retriever):
    """Okapi BM25.

    score(q, d) = sum over query terms t of
        idf(t) * tf(t, d) * (k1 + 1) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
    with idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5)).
    """

    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def fit(self, chunks: list[Chunk]) -> "BM25Retriever":
        self.chunks = chunks
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avgdl = float(self.lengths.mean()) if len(self.lengths) else 0.0
        n = len(self.docs)
        df = Counter(term for d in self.docs for term in d)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        return self

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.docs))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / max(self.avgdl, 1e-9))
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            tf = np.array([d.get(term, 0) for d in self.docs], dtype=float)
            result += idf * tf * (self.k1 + 1) / (tf + norm)
        return result


class EmbeddingRetriever(Retriever):
    name = "embedding"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None):
        from sentence_transformers import SentenceTransformer  # imported lazily: large dependency

        self.model = SentenceTransformer(model_name, device=device)

    def _encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)

    def fit(self, chunks: list[Chunk]) -> "EmbeddingRetriever":
        self.chunks = chunks
        self.matrix = self._encode([c.text for c in chunks])
        return self

    def scores(self, query: str) -> np.ndarray:
        return self.matrix @ self._encode([query])[0]


class HybridRetriever(Retriever):
    """Reciprocal Rank Fusion: score = sum over retrievers of 1 / (k + rank)."""

    name = "hybrid"

    def __init__(self, *retrievers: Retriever, k: int = 60):
        if len(retrievers) < 2:
            raise ValueError("HybridRetriever needs at least two retrievers")
        self.retrievers, self.k = retrievers, k

    def fit(self, chunks: list[Chunk]) -> "HybridRetriever":
        self.chunks = chunks
        for r in self.retrievers:
            r.fit(chunks)
        return self

    def scores(self, query: str) -> np.ndarray:
        fused = np.zeros(len(self.chunks))
        for r in self.retrievers:
            ranks = np.empty(len(self.chunks))
            ranks[np.argsort(-r.scores(query), kind="stable")] = np.arange(1, len(self.chunks) + 1)
            fused += 1.0 / (self.k + ranks)
        return fused


def make_retriever(name: str, embedding_model: str | None = None) -> Retriever:
    """Build a retriever by name: tfidf, bm25, embedding or hybrid (bm25 + embedding)."""
    if name == "tfidf":
        return TfidfRetriever()
    if name == "bm25":
        return BM25Retriever()
    kwargs = {"model_name": embedding_model} if embedding_model else {}
    if name == "embedding":
        return EmbeddingRetriever(**kwargs)
    if name == "hybrid":
        return HybridRetriever(BM25Retriever(), EmbeddingRetriever(**kwargs))
    raise ValueError(f"Unknown retriever {name!r}")

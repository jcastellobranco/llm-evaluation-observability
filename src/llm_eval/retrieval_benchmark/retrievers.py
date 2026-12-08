"""Retrieval strategies with a shared interface: index(corpus) then search(query, k).

BM25 is dependency-free. Dense and rerank strategies take injectable encoders so
tests run without model downloads; the CLI builds real sentence-transformers models.
"""
from __future__ import annotations

import heapq
import math
import re
from collections import Counter
from typing import Callable, Protocol, Sequence

TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were which with".split()
)


def tokenize(text: str) -> list[str]:
    return [token for token in TOKEN.findall(text.lower()) if token not in STOPWORDS]


class Retriever(Protocol):
    name: str

    def index(self, corpus: dict[str, str]) -> None: ...

    def search(self, query: str, k: int) -> list[str]: ...


class BM25Retriever:
    """Okapi BM25 over an in-memory inverted index."""

    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[str, int]]] = {}
        self.doc_len: dict[str, int] = {}
        self.idf: dict[str, float] = {}
        self.avgdl = 0.0

    def index(self, corpus: dict[str, str]) -> None:
        postings: dict[str, list[tuple[str, int]]] = {}
        for doc_id, text in corpus.items():
            counts = Counter(tokenize(text))
            self.doc_len[doc_id] = sum(counts.values())
            for term, freq in counts.items():
                postings.setdefault(term, []).append((doc_id, freq))
        n_docs = len(corpus)
        self.avgdl = sum(self.doc_len.values()) / max(n_docs, 1)
        self.idf = {
            term: math.log(1 + (n_docs - len(docs) + 0.5) / (len(docs) + 0.5)) for term, docs in postings.items()
        }
        self.postings = postings

    def scores(self, query: str) -> dict[str, float]:
        scores: dict[str, float] = {}
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_id, freq in self.postings[term]:
                norm = self.k1 * (1 - self.b + self.b * self.doc_len[doc_id] / self.avgdl)
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * freq * (self.k1 + 1) / (freq + norm)
        return scores

    def search(self, query: str, k: int) -> list[str]:
        scores = self.scores(query)
        return [doc_id for doc_id, _ in heapq.nlargest(k, scores.items(), key=lambda item: (item[1], item[0]))]


Encoder = Callable[[Sequence[str]], "object"]


class DenseRetriever:
    """Cosine similarity over L2-normalized embeddings (exact search with numpy)."""

    name = "dense"

    def __init__(self, encode_docs: Encoder, encode_queries: Encoder | None = None, batch_size: int = 64):
        self.encode_docs = encode_docs
        self.encode_queries = encode_queries or encode_docs
        self.batch_size = batch_size
        self.doc_ids: list[str] = []
        self.matrix = None

    @staticmethod
    def _normalize(vectors):
        import numpy as np

        array = np.asarray(vectors, dtype="float32")
        norms = np.linalg.norm(array, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return array / norms

    def index(self, corpus: dict[str, str]) -> None:
        import numpy as np

        self.doc_ids = list(corpus)
        texts = [corpus[doc_id] for doc_id in self.doc_ids]
        batches = [self.encode_docs(texts[i:i + self.batch_size]) for i in range(0, len(texts), self.batch_size)]
        self.matrix = self._normalize(np.vstack([np.asarray(batch, dtype="float32") for batch in batches]))

    def search(self, query: str, k: int) -> list[str]:
        import numpy as np

        if self.matrix is None:
            raise RuntimeError("index() must be called before search()")
        scores = self.matrix @ self._normalize(self.encode_queries([query]))[0]
        k = min(k, len(self.doc_ids))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.lexsort((top, -scores[top]))]
        return [self.doc_ids[i] for i in top]


class HybridRetriever:
    """Reciprocal rank fusion of lexical and dense rankings (Cormack et al., 2009)."""

    name = "hybrid_rrf"

    def __init__(self, retrievers: Sequence[Retriever], depth: int = 50, rrf_k: int = 60):
        self.retrievers, self.depth, self.rrf_k = list(retrievers), depth, rrf_k

    def index(self, corpus: dict[str, str]) -> None:
        for retriever in self.retrievers:
            if getattr(retriever, "_indexed", False):
                continue
            retriever.index(corpus)

    def search(self, query: str, k: int) -> list[str]:
        fused: dict[str, float] = {}
        for retriever in self.retrievers:
            for rank, doc_id in enumerate(retriever.search(query, self.depth), 1):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (self.rrf_k + rank)
        return [doc_id for doc_id, _ in heapq.nlargest(k, fused.items(), key=lambda item: (item[1], item[0]))]


class RerankRetriever:
    """Rescore a first-stage candidate list with a cross-encoder."""

    name = "hybrid_rrf_rerank"

    def __init__(self, first_stage: Retriever, score_pairs: Callable[[list[tuple[str, str]]], Sequence[float]],
                 candidates: int = 50):
        self.first_stage, self.score_pairs, self.candidates = first_stage, score_pairs, candidates
        self.corpus: dict[str, str] = {}

    def index(self, corpus: dict[str, str]) -> None:
        self.corpus = corpus
        self.first_stage.index(corpus)

    def search(self, query: str, k: int) -> list[str]:
        candidates = self.first_stage.search(query, self.candidates)
        if not candidates:
            return []
        scores = self.score_pairs([(query, self.corpus[doc_id]) for doc_id in candidates])
        ranked = sorted(zip(candidates, scores), key=lambda item: (-float(item[1]), item[0]))
        return [doc_id for doc_id, _ in ranked[:k]]

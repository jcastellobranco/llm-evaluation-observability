"""Offline benchmark that compares retrieval strategies on a labeled BEIR dataset.

Strategies: BM25 (lexical), dense embeddings, hybrid reciprocal rank fusion and
hybrid + cross-encoder reranking. Scores reuse :func:`llm_eval.retrieval.evaluate_retrieval`
and add nDCG@k, the standard BEIR headline metric.
"""
from .datasets import BeirDataset, download_beir, load_beir
from .metrics import ndcg_at_k
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever
from .runner import run_benchmark

__all__ = [
    "BeirDataset", "download_beir", "load_beir", "ndcg_at_k",
    "BM25Retriever", "DenseRetriever", "HybridRetriever", "RerankRetriever",
    "run_benchmark",
]

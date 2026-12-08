"""Graded ranking metrics not covered by llm_eval.retrieval."""
from __future__ import annotations

import math
from statistics import mean


def ndcg_at_k(ranked: list[str], relevance: dict[str, int], k: int = 10) -> float:
    """Normalized discounted cumulative gain with graded relevance (BEIR convention)."""
    if k < 1:
        raise ValueError("k must be positive")
    dcg = sum(relevance.get(doc_id, 0) / math.log2(rank + 1) for rank, doc_id in enumerate(ranked[:k], 1))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        raise ValueError("No values")
    ordered = sorted(values)
    index = max(0, math.ceil(pct / 100 * len(ordered)) - 1)
    return ordered[index]


def mean_ndcg(runs: dict[str, list[str]], qrels: dict[str, dict[str, int]], k: int) -> float:
    return mean(ndcg_at_k(runs[qid], qrels[qid], k) for qid in qrels)

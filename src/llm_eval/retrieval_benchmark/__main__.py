"""CLI: python -m llm_eval.retrieval_benchmark --dataset scifact --out benchmarks/results

Downloads the BEIR dataset and the models on first use (needs internet), then
runs fully offline. Exits 1 when a --gates threshold is missed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .datasets import download_beir, load_beir
from .retrievers import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever
from .runner import check_gates, run_benchmark, write_reports

DEFAULT_EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
ALL = ["bm25", "dense", "hybrid", "rerank"]


def build(strategies: list[str], embedding_model: str, reranker_model: str, candidates: int):
    bm25 = BM25Retriever()
    base, chosen = [bm25], {}
    dense = None
    if {"dense", "hybrid", "rerank"} & set(strategies):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(embedding_model)
        dense = DenseRetriever(lambda texts: model.encode(list(texts), normalize_embeddings=True,
                                                          show_progress_bar=False))
        base.append(dense)
    hybrid = HybridRetriever([bm25, dense]) if dense else None
    chosen["bm25"] = bm25
    if dense:
        chosen["dense"] = dense
        chosen["hybrid"] = hybrid
    if "rerank" in strategies:
        from sentence_transformers import CrossEncoder

        cross = CrossEncoder(reranker_model)
        chosen["rerank"] = RerankRetriever(hybrid, lambda pairs: cross.predict(pairs, show_progress_bar=False),
                                           candidates=candidates)
    # Base retrievers are indexed once and shared by the hybrid and rerank strategies.
    return [chosen[name] for name in strategies], base


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="scifact", help="BEIR dataset name (default: scifact)")
    parser.add_argument("--data-dir", default="benchmarks/data", help="Where datasets are cached")
    parser.add_argument("--dataset-path", help="Use an already extracted BEIR folder instead of downloading")
    parser.add_argument("--split", default="test")
    parser.add_argument("--strategies", default=",".join(ALL), help=f"Comma list from {ALL}")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--candidates", type=int, default=50, help="First-stage depth for reranking")
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING)
    parser.add_argument("--reranker-model", default=DEFAULT_RERANKER)
    parser.add_argument("--out", default="benchmarks/results")
    parser.add_argument("--gates", help="JSON file of minimum metric values per strategy")
    args = parser.parse_args(argv)

    strategies = [name.strip() for name in args.strategies.split(",") if name.strip()]
    unknown = set(strategies) - set(ALL)
    if unknown:
        parser.error(f"unknown strategies: {sorted(unknown)}")

    path = Path(args.dataset_path) if args.dataset_path else download_beir(args.dataset, args.data_dir)
    dataset = load_beir(path, split=args.split, max_queries=args.max_queries)
    print(f"{dataset.name}: {len(dataset.corpus)} documents, {len(dataset.queries)} queries", file=sys.stderr)

    retrievers, base = build(strategies, args.embedding_model, args.reranker_model, args.candidates)
    metadata = {"embedding_model": args.embedding_model if set(strategies) - {"bm25"} else None,
                "reranker_model": args.reranker_model if "rerank" in strategies else None,
                "rerank_candidates": args.candidates if "rerank" in strategies else None}
    report = run_benchmark(dataset, retrievers, base, k=args.k, metadata=metadata)
    json_path, md_path = write_reports(report, args.out)
    print(md_path.read_text(encoding="utf-8"))
    print(f"Wrote {json_path} and {md_path}", file=sys.stderr)

    if args.gates:
        failures = check_gates(report, json.loads(Path(args.gates).read_text(encoding="utf-8")))
        for failure in failures:
            print(f"GATE FAILED: {failure}", file=sys.stderr)
        if failures:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

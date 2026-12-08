"""Run strategies over a dataset, score them, and write JSON + Markdown reports."""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from ..retrieval import evaluate_retrieval
from .datasets import BeirDataset
from .metrics import mean_ndcg, percentile

METRIC_LABELS = [
    ("ndcg_at_10", "nDCG@10"),
    ("recall_at_k", "Recall@{k}"),
    ("mrr_at_k", "MRR@{k}"),
    ("precision_at_k", "Precision@{k}"),
    ("latency_p50_ms", "p50 ms"),
    ("latency_p95_ms", "p95 ms"),
]


def evaluate_strategy(retriever, dataset: BeirDataset, k: int) -> dict:
    runs, latencies = {}, []
    depth = max(k, 10)
    for query_id, text in dataset.queries.items():
        start = time.perf_counter()
        runs[query_id] = retriever.search(text, depth)
        latencies.append((time.perf_counter() - start) * 1000)
    cases = [{"retrieved_ids": runs[qid], "relevant_ids": list(dataset.qrels[qid])} for qid in dataset.queries]
    report = evaluate_retrieval(cases, k=k)
    report.update(
        strategy=retriever.name,
        ndcg_at_10=mean_ndcg(runs, dataset.qrels, 10),
        latency_p50_ms=percentile(latencies, 50),
        latency_p95_ms=percentile(latencies, 95),
        latency_mean_ms=mean(latencies),
    )
    return report


def run_benchmark(dataset: BeirDataset, strategies: list, base_retrievers: list, k: int = 10,
                  metadata: dict | None = None) -> dict:
    index_seconds = {}
    for retriever in base_retrievers:
        start = time.perf_counter()
        retriever.index(dataset.corpus)
        retriever._indexed = True
        index_seconds[retriever.name] = round(time.perf_counter() - start, 2)
    for retriever in strategies:
        if retriever not in base_retrievers:
            retriever.index(dataset.corpus)
    results = [evaluate_strategy(retriever, dataset, k) for retriever in strategies]
    return {
        "dataset": {
            "name": dataset.name, "sha256": dataset.sha256,
            "documents": len(dataset.corpus), "queries": len(dataset.queries),
        },
        "k": k,
        "index_seconds": index_seconds,
        "results": results,
        "environment": {
            "python": platform.python_version(), "machine": platform.machine(),
            "platform": platform.platform(terse=True),
            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **(metadata or {}),
        },
    }


def check_gates(report: dict, gates: dict) -> list[str]:
    """Return gate failures. gates = {"hybrid_rrf": {"ndcg_at_10": 0.6}, ...}"""
    by_name = {result["strategy"]: result for result in report["results"]}
    failures = []
    for strategy, thresholds in gates.items():
        if strategy.startswith("_"):
            continue
        if strategy not in by_name:
            failures.append(f"{strategy}: not run")
            continue
        for metric, minimum in thresholds.items():
            value = by_name[strategy].get(metric)
            if value is None or value < minimum:
                failures.append(f"{strategy}: {metric}={value} below {minimum}")
    return failures


def to_markdown(report: dict) -> str:
    k = report["k"]
    headers = ["Strategy"] + [label.format(k=k) for _, label in METRIC_LABELS]
    lines = [
        f"# Retrieval benchmark: {report['dataset']['name']}",
        "",
        f"{report['dataset']['documents']} documents, {report['dataset']['queries']} labeled queries, "
        f"dataset sha256 `{report['dataset']['sha256'][:12]}`. Run {report['environment']['run_at']} on "
        f"{report['environment']['platform']} ({report['environment']['machine']}).",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] + ["---:"] * len(METRIC_LABELS)) + " |",
    ]
    for result in report["results"]:
        cells = [result["strategy"]]
        for key, _ in METRIC_LABELS:
            value = result[key]
            cells.append(f"{value:.1f}" if key.startswith("latency") else f"{value:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    env = report["environment"]
    models = ", ".join(f"{key}: `{env[key]}`" for key in ("embedding_model", "reranker_model") if env.get(key))
    lines += ["", f"Index build seconds: {report['index_seconds']}." + (f" Models: {models}." if models else "")]
    lines += ["", "Latency is per query, in-process, exact search; it excludes network and database time."]
    return "\n".join(lines) + "\n"


def write_reports(report: dict, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{report['dataset']['name']}-results"
    json_path, md_path = out / f"{stem}.json", out / f"{stem}.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, md_path

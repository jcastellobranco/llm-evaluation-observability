"""Benchmark harness tests. No model downloads: dense and rerank use deterministic fakes."""
import hashlib
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from llm_eval.retrieval_benchmark import (  # noqa: E402
    BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever, load_beir, ndcg_at_k, run_benchmark,
)
from llm_eval.retrieval_benchmark.__main__ import main  # noqa: E402
from llm_eval.retrieval_benchmark.retrievers import tokenize  # noqa: E402
from llm_eval.retrieval_benchmark.runner import check_gates, to_markdown, write_reports  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "beir_tiny"


def hashed_embedding(texts, dims=64):
    """Bag-of-words hashed into a fixed vector: deterministic, semantics-free."""
    out = np.zeros((len(texts), dims), dtype="float32")
    for row, text in enumerate(texts):
        for token in tokenize(text):
            out[row, int(hashlib.md5(token.encode()).hexdigest(), 16) % dims] += 1
    return out


def overlap_scores(pairs):
    return [len(set(tokenize(q)) & set(tokenize(d))) for q, d in pairs]


@pytest.fixture
def dataset():
    return load_beir(FIXTURE)


def test_load_beir_filters_unlabeled_queries_and_missing_docs(dataset):
    assert len(dataset.corpus) == 6
    assert sorted(dataset.queries) == ["q1", "q2", "q3"]
    assert dataset.qrels["q3"] == {"d3": 2}
    assert len(dataset.sha256) == 64
    assert load_beir(FIXTURE, max_queries=1).queries.keys() == {"q1"}


def test_ndcg_graded_relevance():
    assert ndcg_at_k(["a", "b"], {"a": 1}, 10) == 1.0
    assert ndcg_at_k(["x", "a"], {"a": 1}, 10) == pytest.approx(1 / np.log2(3))
    assert ndcg_at_k(["x"], {"a": 1}, 10) == 0.0
    assert ndcg_at_k(["b", "a"], {"a": 2, "b": 1}, 10) < 1.0


def test_bm25_ranks_lexical_match_first(dataset):
    bm25 = BM25Retriever()
    bm25.index(dataset.corpus)
    assert bm25.search("vitamin d fractures", 3)[0] == "d2"
    assert bm25.search("zzz unknown", 3) == []


def test_dense_search_is_exact_and_ordered(dataset):
    dense = DenseRetriever(hashed_embedding, batch_size=2)
    dense.index(dataset.corpus)
    results = dense.search(dataset.corpus["d5"], 3)
    assert results[0] == "d5" and len(results) == 3 and len(set(results)) == 3
    with pytest.raises(RuntimeError):
        DenseRetriever(hashed_embedding).search("q", 1)


def test_hybrid_rrf_fuses_both_lists():
    class Fixed:
        def __init__(self, name, ranking):
            self.name, self.ranking = name, ranking

        def index(self, corpus):
            pass

        def search(self, query, k):
            return self.ranking[:k]

    hybrid = HybridRetriever([Fixed("a", ["x", "y", "z"]), Fixed("b", ["y", "w"])])
    hybrid.index({})
    assert hybrid.search("q", 2) == ["y", "x"]


def test_rerank_reorders_candidates(dataset):
    bm25 = BM25Retriever()
    rerank = RerankRetriever(bm25, lambda pairs: [len(doc) for _, doc in pairs], candidates=6)
    rerank.index(dataset.corpus)
    ranked = rerank.search("cardiovascular", 3)
    lengths = [len(dataset.corpus[doc_id]) for doc_id in ranked]
    assert lengths == sorted(lengths, reverse=True)


def test_run_benchmark_report_and_gates(dataset, tmp_path):
    bm25, dense = BM25Retriever(), DenseRetriever(hashed_embedding)
    hybrid = HybridRetriever([bm25, dense])
    rerank = RerankRetriever(hybrid, overlap_scores, candidates=5)
    report = run_benchmark(dataset, [bm25, dense, hybrid, rerank], [bm25, dense], k=3,
                           metadata={"embedding_model": "fake"})
    names = [result["strategy"] for result in report["results"]]
    assert names == ["bm25", "dense", "hybrid_rrf", "hybrid_rrf_rerank"]
    for result in report["results"]:
        assert 0 <= result["ndcg_at_10"] <= 1 and result["queries"] == 3
        assert result["latency_p95_ms"] >= result["latency_p50_ms"] >= 0
    assert report["dataset"]["documents"] == 6
    assert check_gates(report, {"bm25": {"ndcg_at_10": 0.0}}) == []
    assert check_gates(report, {"bm25": {"ndcg_at_10": 1.01}, "colbert": {"ndcg_at_10": 0.1}})[1] == "colbert: not run"
    assert "| bm25 |" in to_markdown(report)
    json_path, md_path = write_reports(report, tmp_path)
    assert json.loads(json_path.read_text())["k"] == 3 and md_path.exists()


def test_cli_bm25_only_runs_offline_and_enforces_gates(tmp_path, capsys):
    gates = tmp_path / "gates.json"
    gates.write_text(json.dumps({"bm25": {"ndcg_at_10": 0.5}}))
    code = main(["--dataset-path", str(FIXTURE), "--strategies", "bm25", "--k", "3",
                 "--out", str(tmp_path / "out"), "--gates", str(gates)])
    assert code == 0
    assert (tmp_path / "out" / "beir_tiny-results.json").exists()
    gates.write_text(json.dumps({"bm25": {"ndcg_at_10": 1.1}}))
    assert main(["--dataset-path", str(FIXTURE), "--strategies", "bm25", "--out", str(tmp_path / "o2"),
                 "--gates", str(gates)]) == 1
    with pytest.raises(SystemExit):
        main(["--dataset-path", str(FIXTURE), "--strategies", "colbert"])

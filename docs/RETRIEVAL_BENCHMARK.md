# Retrieval benchmark

An offline harness that answers one question with numbers: **which retrieval strategy should the ATLAS RAG service use?** It runs four strategies on a public, labeled BEIR dataset and reports ranking quality and latency side by side.

| Strategy | What it does |
| --- | --- |
| `bm25` | Okapi BM25 over an in-memory inverted index (k1 = 1.2, b = 0.75), no dependencies |
| `dense` | Cosine similarity over `all-MiniLM-L6-v2` embeddings, the model the RAG service uses (384 dimensions), exact search |
| `hybrid_rrf` | Reciprocal rank fusion of the top 50 BM25 and top 50 dense results (k = 60), the same depth and constant as the RAG service's SQL fusion |
| `hybrid_rrf_rerank` | The hybrid top 50 rescored by the `ms-marco-MiniLM-L-6-v2` cross-encoder |

Metrics: **nDCG@10** (the BEIR headline metric, graded relevance), Recall@k, MRR@k and Precision@k from `llm_eval.retrieval.evaluate_retrieval`, plus per-query p50 and p95 latency and index build time.

## Run it

Needs internet on the first run (dataset and model downloads), then works offline from the cache.

```bash
pip install -e '.[benchmark]'
python -m llm_eval.retrieval_benchmark --dataset scifact --out benchmarks/results
```

SciFact has 5,183 abstracts and 300 test queries; the full run takes a few minutes on a laptop CPU, and on Apple silicon sentence-transformers uses the GPU (MPS) automatically.

Useful flags: `--strategies bm25,hybrid`, `--max-queries 50` for a quick check, `--embedding-model` and `--reranker-model` to compare models, `--dataset nfcorpus` or `fiqa` for other domains, `--gates benchmarks/gates.json` to fail on regressions.

Each run writes `benchmarks/results/<dataset>-results.json` (all metrics, dataset SHA-256, model names, Python and hardware) and a Markdown table.

**In CI:** run the *Retrieval benchmark* workflow from the Actions tab. It publishes the table in the job summary and uploads the reports as an artifact.

## Regression gates

After the first real run, copy `benchmarks/gates.example.json` to `benchmarks/gates.json` and set each minimum slightly below the measured value. A later change that lowers nDCG or recall then exits with status 1.

## Reading the results honestly

- One dataset is one domain. SciFact is scientific claims in English; ATLAS documents may behave differently. Repeat on a second BEIR set, and on a labeled sample of real ATLAS documents, before changing production defaults.
- Retrieval here is document-level and in-memory. The service retrieves chunks from PostgreSQL with pgvector and full-text search, so its latency also includes database time.
- With 300 queries, differences of one or two nDCG points can be noise. Report the gap, not just the winner.
- Answer quality (faithfulness, citation precision) is a separate measurement; this harness covers the retrieval step only.

## Results

SciFact, 5,183 documents, 300 labeled test queries, k = 10. Run 2026-12-08 on an Apple M4 (macOS 15.6, Python 3.14), embedding model `all-MiniLM-L6-v2`, reranker `ms-marco-MiniLM-L-6-v2` over the hybrid top 50. Full report: [`benchmarks/results/scifact-results.md`](../benchmarks/results/scifact-results.md).

| Strategy | nDCG@10 | Recall@10 | MRR@10 | Precision@10 | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.663 | 0.787 | 0.632 | 0.087 | 0.6 | 1.5 |
| dense | 0.645 | 0.783 | 0.605 | 0.088 | 4.7 | 10.9 |
| hybrid_rrf | 0.690 | 0.827 | 0.652 | 0.093 | 5.9 | 6.9 |
| hybrid_rrf_rerank | 0.696 | 0.831 | 0.662 | 0.093 | 332.6 | 383.4 |

Index build: BM25 0.2 s, dense embeddings 17.3 s.

What the numbers say:

- BM25 and dense scores match the published BEIR baselines for SciFact (about 0.665 and 0.645), which is a sanity check on the harness.
- Hybrid RRF, the strategy the RAG service uses, beats BM25 by 2.7 nDCG points and dense by 4.5, and raises Recall@10 from 0.787 to 0.827, for about 5 ms more per query.
- The cross-encoder adds only 0.6 nDCG points over hybrid RRF, within noise for 300 queries, at about 56 times the latency (333 ms vs 6 ms p50 on CPU/MPS). On this dataset reranking is not worth it; keep it off by default and re-check on ATLAS documents.

The regression gates in `benchmarks/gates.json` are set slightly below these values.

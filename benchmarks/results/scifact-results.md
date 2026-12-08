# Retrieval benchmark: scifact

5183 documents, 300 labeled queries, dataset sha256 `3a716c7a1d9c`. Run 2026-12-08T11:43:58+00:00 on macOS-15.6 (arm64).

| Strategy | nDCG@10 | Recall@10 | MRR@10 | Precision@10 | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bm25 | 0.663 | 0.787 | 0.632 | 0.087 | 0.6 | 1.5 |
| dense | 0.645 | 0.783 | 0.605 | 0.088 | 4.7 | 10.9 |
| hybrid_rrf | 0.690 | 0.827 | 0.652 | 0.093 | 5.9 | 6.9 |
| hybrid_rrf_rerank | 0.696 | 0.831 | 0.662 | 0.093 | 332.6 | 383.4 |

Index build seconds: {'bm25': 0.22, 'dense': 17.25}. Models: embedding_model: `sentence-transformers/all-MiniLM-L6-v2`, reranker_model: `cross-encoder/ms-marco-MiniLM-L-6-v2`.

Latency is per query, in-process, exact search; it excludes network and database time.

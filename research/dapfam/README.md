# DAPFAM exploratory retrieval experiments — 2026-12-02

Results transcribed from successful Roihu runs reported by the project maintainer. This is a custom exploratory protocol, not a reproduction of the official MTEB leaderboard or IPRally's private benchmark.

Dataset: https://huggingface.co/datasets/datalyes/DAPFAM_patent (non-commercial research; consult upstream license). Corpus: 45,336 unique patent families; queries: 1,247; judgments: 49,869 (24,929 positive, 24,940 negative). Positive IN: 19,736; OUT: 5,193. No duplicate IDs or judgments, no dangling references or null title/abstract/claims fields in audit. 135 query IDs overlap corpus IDs; self retrieval excluded. All queries evaluated; IN recall averages over 1,217 queries, OUT over 905.

## Protocol
Title plus abstract, space separated. PaECTER mean pooling with attention mask; BGE-M3 CLS pooling; L2 normalization, FP32, max 512 tokens, batch 32. Exact FAISS inner product, top 101 then remove same-family ID and truncate to 100. Positive judgments are binary; unjudged treated as nonrelevant. Macro-average per query. BM25 k1=1.2, b=0.75, lowercase word tokens including single-character tokens, no stemming, unique query terms. Equal-weight RRF constant 60, depth 100 per source, final depth 100. Domain recall is within shared ranking, not separate official tasks.

Model revisions:
- mpi-inno-comp/paecter: 8fee86cd06a47589b0e57428c48d03261fdcc0cc
- BAAI/bge-m3: 5617a9f61b028005a4858fdac845db406aefb181

## Findings
See comparison.csv. PaECTER leads (nDCG@100 0.321765, recall@100 0.387867). All equal-weight RRF variants involving PaECTER underperform it on nDCG@100. Union of three top-100 lists has macro candidate recall 0.4612691512261005 (up to 300 candidates, not a top-100 metric). This motivates candidate-depth experiments and cross-encoder reranking, not a claim that reranking improves performance.

## Compute and smoke tests
PyTorch 2.13.0+cu130, Transformers 5.16.1, FAISS 1.15.0; NVIDIA GH200. CPU exact batch search (8 allocated CPUs): PaECTER 0.601604 s, BGE 0.610019 s for 1,247 queries; excludes model inference and index build. BM25 vocabulary 52,601; build 1.706919 s, search 5.451030 s. Encoding timings in compute.csv.
PaECTER synthetic seven-document test: intended traffic documents ranked first four, top score 0.9784, elapsed 3.774 s. BGE-M3 synthetic cross-lingual test: one translated query in eight languages, six English documents, intended document ranked first in each case; elapsed 5.570 s. These are smoke tests, not accuracy estimates.

## Reproduction
Scripts under this directory are reconstructed from the conversation, not byte-for-byte copies of the HPC files. Run with the CSC Python/PyTorch module or equivalent dependencies (torch, transformers, numpy, pandas, pyarrow, faiss, scipy, scikit-learn). Set OPA_ROOT to an external research workspace with data/benchmarks/dapfam/{corpus,queries,qrels_all}.parquet and HF_HOME to the model cache. Download pinned model snapshots separately. Run encode.py on GPU for each model, then evaluate.py on CPU. Existing HPC embeddings can also be reused. No dataset, credentials, weights, vectors or patent-level rankings are included here.

All DAPFAM results are exploratory: the entire benchmark has been inspected. Use independent held-out data for final claims, verify official protocol and training-data overlap. Citation relevance is not legal novelty; no temporal eligibility filtering was applied. Academic resources and dataset must remain within permitted uses. Reranking is proposed, not yet measured.

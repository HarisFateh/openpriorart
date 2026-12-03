# OpenPriorArt research progress

**Measured results — 2 December 2026**

45,336 patent families · 1,247 queries · 93,166 embeddings · seven retrieval configurations.

## Retrieval quality

![nDCG comparison](figures/ndcg.svg)

| Method | Hit@3 | Recall@100 | nDCG@100 |
|---|---:|---:|---:|
| PaECTER | 57.42% | 38.79% | 0.3218 |
| PaECTER + BGE-M3 | 55.09% | 37.21% | 0.3108 |
| All three (RRF) | 54.69% | 35.76% | 0.3013 |
| BM25 + PaECTER | 54.45% | 35.41% | 0.2954 |
| BM25 + BGE-M3 | 49.80% | 28.03% | 0.2439 |
| BGE-M3 | 48.04% | 27.83% | 0.2381 |
| BM25 | 45.23% | 21.85% | 0.1924 |

PaECTER leads; equal-weight fusion did not improve nDCG@100. The candidate union recovers additional relevant patents.

![Candidate coverage](figures/coverage.svg)

## Computational performance

![Encoding throughput](figures/throughput.svg)

Corpus encoding: PaECTER 251.06 s; BGE-M3 281.34 s. Peak allocated GPU memory: 2.07 and 2.90 GiB respectively.

## Multilingual smoke test

![Multilingual test](figures/multilingual.svg)

All eight translations returned the intended synthetic document at rank one. This is not a real multilingual benchmark.

## Progress

- [x] CPU/GPU infrastructure and model inference
- [x] DAPFAM acquisition, audit and two complete dense indexes
- [x] BM25 and equal-weight fusion evaluation
- [x] Candidate union coverage measured
- [ ] Deeper candidate retrieval and cross-encoder reranking
- [ ] Independent held-out evaluation
- [ ] Claim and passage retrieval
- [ ] Temporal examiner-citation benchmark
- [ ] Search API and user interface

[Methodology and limitations](README.md) · [Raw aggregate metrics](comparison.csv) · [Compute measurements](compute.csv)

Custom exploratory citation-retrieval protocol; not a legal novelty assessment, official MTEB reproduction or IPRally performance comparison. No raw licensed corpus or credentials published.

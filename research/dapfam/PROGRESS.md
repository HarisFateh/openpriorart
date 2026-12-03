# OpenPriorArt research progress

**Measured results — 2–3 December 2026**

45,336 patent families · 1,247 queries · 186,332 embeddings across four model/text configurations.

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

## Deep candidate retrieval (EXP-005)

36 configurations, Slurm job 3667492. At depth 1,000 per source, union coverage is 75.17%, hit rate 99.28%, IN coverage 84.59%, OUT coverage 48.67%; mean pool size 2,302.12. This is unordered candidate coverage, not final top-100 recall.

![Candidate depth curves](figures/depth.svg)

![Domain coverage](figures/domain-depth.svg)

PaECTER at depth 500 covers 61.92% with 500 candidates versus 55.46% for the three-source union at depth 200 (467 candidates). Equal-depth allocation is not necessarily efficient. [All 36 aggregate measurements](candidate_depth_results.csv) (rounded to six decimal places from the terminal report).

## Neural reranking pilot (EXP-006)

50 seeded queries; asymmetric candidate depths 500/100/100. BGE-Reranker-v2-M3 scored 29,228 pairs in 243.42 s (120.07 pairs/s), mean 584.56 candidates, peak allocated GPU memory 2.84 GiB. Union coverage 61.69%.

![Reranking pilot](figures/reranking.svg)

PaECTER remains strongest on overall nDCG@100 (0.311509); cross-encoder alone 0.215315; combined RRF 0.299632. Combined OUT Recall@100 rises from 0.080742 to 0.137449, but this small exploratory sample does not establish significance. Do not compare pilot averages directly to full-corpus query averages. [Pilot results](reranking_pilot.csv) · [Compute and protocol](reranking_pilot.json).

## Multi-representation retrieval (EXP-007)

Full 1,247-query benchmark, Slurm job 3673919. All three PaECTER views fused with equal-weight RRF achieve nDCG@100 **0.346124** (+7.57% relative) and Recall@100 **0.420923** (+8.52% relative) versus the original abstract baseline. Claims alone achieve the best Hit@10 (78.83%). The three-view union covers 48.05% of judged relevant patents at depth 100 per source.

![Text-view ranking comparison](figures/text-views.svg)

| Representation | Hit@3 | Hit@10 | Recall@100 | nDCG@100 |
|---|---:|---:|---:|---:|
| Title + abstract | 57.42% | 74.82% | 38.79% | 0.3218 |
| Title + claims | 57.02% | 78.83% | 39.97% | 0.3292 |
| Title + abstract + claims | 58.54% | 77.71% | 41.56% | 0.3429 |
| Abstract + claims RRF | 58.46% | 77.87% | 41.75% | 0.3430 |
| All views RRF | 58.94% | 77.63% | 42.09% | 0.3461 |

[Full aggregate results](text_views_results.csv) · [GPU metadata](text_views_compute.json). Each document representation is truncated to 512 tokens; this is not passage retrieval. All results remain exploratory on the previously inspected benchmark.

## Computational performance

![Encoding throughput](figures/throughput.svg)

Corpus encoding: PaECTER abstract 251.06 s; BGE-M3 abstract 281.34 s; PaECTER claims 424.70 s; PaECTER abstract + claims 423.50 s. Peak allocated GPU memory: 2.07–2.90 GiB.

## Multilingual smoke test

![Multilingual test](figures/multilingual.svg)

All eight translations returned the intended synthetic document at rank one. This is not a real multilingual benchmark.

## Progress

- [x] CPU/GPU infrastructure and model inference
- [x] DAPFAM acquisition, audit and two complete dense indexes
- [x] BM25 and equal-weight fusion evaluation
- [x] Candidate union coverage measured
- [x] Deeper candidate retrieval
- [x] Cross-encoder pilot (negative overall result)
- [ ] Patent-specific reranking evaluation
- [ ] Independent held-out evaluation
- [x] Truncated claim and multi-view retrieval
- [x] EP claim passage index construction (64,471 vectors)
- [x] Claim passage retrieval smoke test
- [x] Automated EP local archive pipeline and restart skip
- [x] Feature-level ranking execution test (negative qualitative evidence findings)
- [ ] Independent feature evidence relevance evaluation
- [ ] Temporal examiner-citation benchmark
- [x] Authenticated EPO OPS connectivity smoke test (HTTP 200 for authentication and bibliography)
- [x] First EPO bulk archive downloaded and 100-record pilot parsed; [ingestion results](../epo/README.md)
- [x] Object storage round-trip checksum test
- [x] Complete weekly EPO parse and normalized Parquet database
- [x] Real EPO semantic search execution test (three qualitative queries)
- [x] Database and index backup content verification
- [x] Persistent search engine and HTTP endpoint smoke test
- [x] Controlled warm-query latency benchmark (60 sequential requests)
- [ ] Browser rendering/access test
- [ ] Reusable OPS client and bulk ingestion at scale
- [ ] Search API and user interface

[Methodology and limitations](README.md) · [Raw aggregate metrics](comparison.csv) · [Compute measurements](compute.csv)

Custom exploratory citation-retrieval protocol; not a legal novelty assessment, official MTEB reproduction or IPRally performance comparison. No raw licensed corpus or credentials published.

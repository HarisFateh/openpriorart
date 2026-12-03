# EPO bulk ingestion progress

3 December 2026: public EP full-text delivery 2026/049 downloaded (curl reported 9061 MiB in 697 seconds). First 100 sequential A1 records parsed in 0.2 seconds with zero reported errors (Slurm 3676635). Allas small-file upload/download SHA-256 matched.

![Pilot counts](figures/ingestion-pilot.svg)

93 records were bibliographic only, seven contained English claims, four contained search reports. 29 citation records: 27 patent, two NPL; five records include category X. Category combinations are retained, not treated as independent labels.

[Aggregate pilot report](pilot_2026_W49.json). This is not a representative sample, and the full archive has not yet been parsed or CRC-tested. The local archive checksum was generated but not supplied. No raw patent records, credentials or account identifiers are published here.

## Full weekly delivery

![Full ingestion](figures/ingestion-full.svg)

6,697 publications, 4,896 with claims, 1,416 search reports, 5,506 search-report citation records. 72.4 seconds, zero reported parse errors. Outer ZIP CRC and processed GZIP integrity tests passed. Approximate 9,061 MiB raw to 82 MiB structured text (~99.1% reduction); images/PDFs are not retained in the text output. See [full measured report and SHA-256](full_2026_W49.json). This supersedes the pilot's pending archive integrity status. No assertion of unique patent families or complete semantic extraction.

## Normalized database

Slurm 3678670: 6,697 input and publication rows, 20,091 language text rows, 131,977 claim rows and 21,519 citation rows. Four Parquet files total 106,012,186 bytes. All three languages have 6,697 rows, but a row can contain only a title. See [manifest](normalized_2026_W49.json).

![Normalized storage](figures/normalized-storage.svg)

## First operational semantic search

GPU job 3678916 built 11,897 embeddings across three views in 99.77 seconds (sum of measured view times), covering 4,987 unique publication IDs. Three CPU search jobs returned five results each. Qualitative smoke tests only; no accuracy or legal relevance claim. Allas backup: 19 objects, 241,521,135 bytes; five database files and eight index files content-verified, zero differences.

![Search coverage](figures/search-coverage.svg)

[Measured index, search and backup report](search_2026_W49.json).

## Persistent HTTP search smoke test

Slurm 3679503: health endpoint and two search requests passed. First multi-view request 2.818651 s; subsequent claims request 0.204681 s. Both returned five results. Modes and warm-up differ, so these are not comparable controlled latency measurements. [Measured HTTP smoke report](http_smoke_2026_W49.json). The server was stopped after testing. Browser rendering and public access have not been tested.

## Controlled warm-query benchmark

Slurm 3679846: 60 measured sequential requests after four warm-ups; four allocated CPU cores, OMP and MKL threads set to four. Multi-view median server latency 71.36 ms, nearest-rank P95 79.61 ms, HTTP round-trip median 72.32 ms. Fifteen requests per mode; P95 equals maximum. [Aggregate measurements](http_benchmark_W49_summary.json).

![Warm query latency](figures/http-latency.svg)

## EXP-008: Claim passage index

Slurm 3680245: 63,125 English claims from 4,661 publications, 64,471 passage vectors in 425.74 seconds; peak allocated GPU memory 2.01 GiB. Token window 510 with 64 overlap. [Measured report](claim_passages_W49.json).

![Claim passage indexing](figures/claim-passages.svg)

## Automated acquisition and passage search smoke tests

Week 49 automated provenance reports 147.34 seconds, 9,501,309,543 source bytes, matching source SHA-256 and 6,697 retained publications. Restart job 3681414 skipped the completed partition. Passage search job 3681422 returned five passages from three publications; one publication occupied three positions. [Measured report](acquisition_and_passage_smoke_W49.json). This is not a relevance benchmark. Filename regression suite execution not reported.

## EXP-009: Multi-feature similarity ranking

Jobs 3681527 and 3681735 scored all 4,661 publications over 64,471 passages per feature in 4.68 and 3.55 seconds respectively. Each returned three distinct publications. Qualitative inspection revealed serious false evidence matches: speed measurement for V2V communication, polymer/liquid electrolyte for ceramic electrolyte, and composition for dendrite suppression. Similarity alone is inadequate for disclosure verification. [Measured scores](feature_ranking_W49.json). Next: prioritize corpus expansion and develop feature evidence verification with dependent-claim context and independently judged examples. Scores are uncalibrated and not evidence of legal disclosure. The server is not a public deployment. No family-level deduplication. Respect EPO product terms and CSC research-use/data protection requirements before retaining or redistributing datasets.

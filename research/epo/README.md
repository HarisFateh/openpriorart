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

Next: run `scripts/search_ep.py` to build three English PaECTER indexes with technical-text presence filters and test RRF search. New search code not yet execution-tested; no legal or family-level deduplication. Respect EPO product terms and CSC research-use/data protection requirements before retaining or redistributing datasets.

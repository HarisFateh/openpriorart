# EPO bulk ingestion progress

3 December 2026: public EP full-text delivery 2026/049 downloaded (curl reported 9061 MiB in 697 seconds). First 100 sequential A1 records parsed in 0.2 seconds with zero reported errors (Slurm 3676635). Allas small-file upload/download SHA-256 matched.

![Pilot counts](figures/ingestion-pilot.svg)

93 records were bibliographic only, seven contained English claims, four contained search reports. 29 citation records: 27 patent, two NPL; five records include category X. Category combinations are retained, not treated as independent labels.

[Aggregate pilot report](pilot_2026_W49.json). This is not a representative sample, and the full archive has not yet been parsed or CRC-tested. The local archive checksum was generated but not supplied. No raw patent records, credentials or account identifiers are published here.

Next: complete weekly parse; audit counts, failures and text coverage; normalize document and citation tables; build a local retrieval prototype. Respect EPO product terms and CSC research-use/data protection requirements before retaining or redistributing datasets.

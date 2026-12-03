# OpenPriorArt research and infrastructure roadmap

## Verified as of 3 December 2026

- DAPFAM exploratory benchmark: 45,336 families, 1,247 queries; best nDCG@100 0.346124.
- EP week 49: 6,697 publication records; 4,987 searchable with English abstract or claims.
- Three document-view indexes and persistent HTTP search verified on Roihu.
- Allas database/index backups verified. Controlled warm-query benchmark passed: multi-view median server latency 71.36 ms on the small EP corpus.
- LUMI access reported by project owner; allocation and software environment not yet verified.

## Next steps

1. Claim passage index built on Roihu (64,471 vectors). Test evidence retrieval and compare against document-level search without overwriting existing indexes.
2. Historical EP and worldwide DOCDB ingestion: obtain authoritative delivery manifests, schema samples and access terms; sequential staging, checksums and restartable processing.
3. LUMI portability: verify project allocation, use ROCm-compatible PyTorch, run small synthetic numerical smoke test. Verify data eligibility before transfer (especially personal data).
4. Research: passage retrieval on benchmark, patent-specific supervised ranking with temporal/family separation, multilingual evaluation, graph retrieval. Keep a held-out evaluation independent of tuning.
5. Product: private research UI and evidence comparison; commercial hosting must use resources permitted for that purpose.

The claim passage index builder and first passage search ran successfully on Roihu; relevance evaluation remains pending. Automated week 49 ingestion and restart skip verified. Explicit multi-feature similarity baseline executed on two queries; qualitative false evidence matches demonstrate need for independent evidence verification. They do not prove claim-level relevance or novelty. No private data or credentials are committed.

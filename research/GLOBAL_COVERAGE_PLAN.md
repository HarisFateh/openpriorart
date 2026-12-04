# Global coverage and competitive research plan — 2026-12-04

## Evidence and scope
WIPO WIPI 2026 reports 21.4 million rights in force in 2025, about 3.95 million filings and 2 million grants. These are not historical publication counts. IPRally advertises 130M+ searchable patents; its count and benchmark protocol are not independently verified. OpenPriorArt has 14,414,568 local DOCDB source occurrences across 11 of 170 frozen backfile archives; 770,249 abstract vectors last verified. Do not equate any of these denominators.

Sources:
- https://www.wipo.int/web-publications/world-intellectual-property-indicators-2026/en/patents-highlights.html
- https://www.iprally.com/agent
- https://www.epo.org/en/searching-for-patents/data/bulk-data-sets/docdb
- https://www.epo.org/en/searching-for-patents/data/bulk-data-sets/inpadoc
- https://docs.csc.fi/data/Allas/introduction/

## Workstreams and gates
1. Global data: complete the frozen DOCDB backfile, inventory frontfile updates, implement publisher-defined replacement/update semantics, reconcile authority/year/kind coverage. Preserve original archives and hashes; stage from object storage; no deletion without explicit authorization and verified restoration. Track occurrences, unique publications, applications, families separately.
2. Legal: discover INPADOC delivery, review license and schema, preserve event history, implement jurisdiction-specific status with as-of dates and unknown states. Cross-check official registers. Do not infer active rights from age or absence of events.
3. Full text: EP, US, WO, CN, JP, KR and other authorities according to verified access, terms and coverage. Include claims, descriptions, drawings, translations and provenance. Do not label DOCDB abstracts as full-text coverage.
4. Retrieval: complete current English shards; benchmark exact vs compressed ANN, lexical and multilingual retrieval; train patent-specific encoders and rerankers with family-separated, temporal splits. Treat examiner citations as noisy labels and preserve citation category/phase. Compare to frozen baselines and independent holdout; no training on holdout families or their duplicates.
5. Evidence: separate bibliographic citation/family graph from technical feature/relation graph. Resolve identifiers and preserve unresolved edges. Claim dependency reconstruction and feature evidence spans with human verification.
6. Product: unified text/image/claim search, filters, saved projects, feature charts and export. Legal conclusions require professional review. Keep confidential inventions outside unapproved services.
7. Competition: matched query sets, date cutoffs and candidate coverage; independent blinded relevance judgments, family-level Recall@100, nDCG@100, evidence precision, latency and cost. No claim of superiority until measured.

## Storage
EPO reports ~200 GB compressed DOCDB and ~20 GB INPADOC. 250G Roihu scratch is not a permanent archive. Request appropriate quota and use private Allas for raw/normalized/index artifacts; LUMI project eligibility and transfer must be confirmed. Initial planning request: 1 TiB scratch if approved and 2 TiB object capacity for bibliographic research, not a guarantee of sufficiency for worldwide full text. Academic allocations are for eligible research; commercial deployment requires separate resources and license review.

## Immediate execution
- Reconcile current local and remote state; complete pending GPU shards, ANN test and drawing expansion.
- Run a bounded next acquisition batch, serialized with flock; do not bypass storage guards.
- Verify raw archive backup and restoration before designing eviction.
- Discover INPADOC metadata only; do not guess delivery IDs or schemas.

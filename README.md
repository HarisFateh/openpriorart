# OpenPriorArt

**Open, reproducible patent prior-art search, built on free European Patent Office data.**

> Status: early development (v0.1.0.dev0). EPO ingestion and exploratory retrieval benchmarks are operational; production search is still under development. Interfaces may change.

Many commercial AI prior-art tools are proprietary. OpenPriorArt aims to give inventors, small companies,
universities and researchers a free, transparent alternative, and to give the research
community a public benchmark built from examiner search reports.

## Research progress

[**Research dashboard — figures, results and milestones**](research/dapfam/PROGRESS.md)

![Measured DAPFAM text-view results](research/dapfam/figures/text-views.svg)

Our first exploratory benchmark covers 45,336 patent families and 1,247 queries.
Three-view PaECTER fusion achieves nDCG@100 of 0.3461 and Recall@100 of 42.09%,
up from 0.3218 and 38.79% for the original abstract baseline. Deep three-model
candidate generation covers 75.17% of judged positives (up to 3,000 candidates,
not top-100 recall). Generic model fusion and cross-encoder reranking did not
improve overall ranking in the tested configurations. These measurements use a custom protocol,
not a directly comparable commercial or official benchmark.

## What it does today

* Reads the EPO's free weekly **EP full-text data** deliveries (BDDS product 14.12)
  straight from the ZIP files, without unpacking PDFs or images.
* Parses each `ep-patent-document` XML (DTD v1.7) into a clean record:
  bibliographic data, claims per language (with an independent-claim flag),
  abstract, description, and the **EPO search report**, with each cited document's
  category (X / Y / A …), the claims it applies to and the cited passages.
* Writes JSON Lines plus a data-quality report for every week processed.

* Authenticated EPO OPS v3.2 connectivity verified in a standalone smoke test.
  First complete public EP weekly archive processed: 6,697 publications, zero reported parsing errors; ZIP and GZIP integrity checks passed.
  Normalized database: 6,697 publications, 131,977 claim rows and 21,519 citation rows.
  Three-view semantic search is execution-tested on 4,987 searchable publications.
  A persistent loopback HTTP search service passed smoke tests and 60 measured warm queries; multi-view median server latency 71.36 ms on the small corpus. Browser UI remains untested.
  [EPO ingestion and search results](research/epo/README.md). Reusable API integration and
  full-week acquisition at scale remain under development.

## Planned

* Query/label builder: claims → examiner-cited prior art (X/Y), family-deduplicated,
  with a contamination-free test split.
* Retrieval: BM25, dense embeddings (PaECTER, PatentSBERTa, patembed, …), hybrid fusion
  and re-ranking.
* Claim-feature explanations: which passage matches which feature.
* Evaluation on our benchmark, DAPFAM and PatentMatch; Python API, CLI, REST API and
  MCP server.

## Installation

```bash
git clone https://github.com/HarisFateh/openpriorart.git
cd openpriorart
python -m venv venv
# Windows: venv\Scripts\activate    Linux/macOS: source venv/bin/activate
pip install -e ".[dev]"
```

## Quick start

1. Download one weekly file of **"14.12 EP full-text data"** from the EPO's public
   [Bulk Data Distribution Service](https://publication-bdds.apps.epo.org/raw-data/products/public/product/32)
   (free, no login), e.g. `EPRTBJV2025000050001001.zip`, into `data/raw/`.
2. Parse it:

```bash
openpriorart parse-week data/raw/EPRTBJV2025000050001001.zip \
    --out data/interim/2025-W50.jsonl.gz
```

This writes one JSON record per document and a `2025-W50.stats.json` data-quality
report (documents per type, parse errors, documents with search reports, citation
categories …). Add `--limit 50` for a quick test, `--folders EPNWA1,EPNWA3` to restrict
publication types, or `--no-description` to keep files small.

## Publication types in a weekly delivery

| Folder | Kind | Content | Role |
| --- | --- | --- | --- |
| `EPNWA1` | A1 | Application + search report (Euro-PCT A1s carry bibliography only) | Queries and labels |
| `EPNWA2` | A2 | Application without search report | Queries (labels come with the later A3) |
| `EPNWA3` | A3 | Search report published separately | Labels for earlier A2s |
| `EPNWB1` | B1 | Granted patent; cited references without categories | Corpus |

## Data and licence notes

EP full-text data is provided free of charge by the EPO. The EPO states that the XML
version of the search report is provided for convenience and may differ from the
officially published PDF. See the EPO's terms of use for the bulk data products.

The code is released under the [Apache License 2.0](LICENSE).

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If you use OpenPriorArt, please cite it using the metadata in [CITATION.cff](CITATION.cff).

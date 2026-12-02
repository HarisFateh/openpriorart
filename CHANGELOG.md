# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Parser for EPO `ep-patent-document` XML (DTD v1.7): bibliography, claims per
  language with independent-claim flag, abstract, description, search report
  citations with categories, related claims and passages, and grant citations (B560).
- Streaming reader for weekly EP full-text ZIP deliveries (reads XML only).
- `openpriorart parse-week` command with a per-week data-quality report.
- Tests with sample documents, GitHub Actions CI, project documentation.

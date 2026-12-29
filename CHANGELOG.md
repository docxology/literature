# Changelog

All notable changes to this project are documented here.

## [Unreleased]

### Fixed
- Preserve the paper body and short final spans when splitting text with or without section headings.
- Refine rejected drafts in a fresh context, using source excerpts when the revision request is too large. Regeneration honors the selected settings for both single-stage and two-stage summaries.
- Report missing chunks, retain the last rejected text for review and return claims and validated methods and tools from long papers. Save one quality record with the attempt count and any classification.
- Load search settings and menu statistics from the configured library. Use the surname in `Last, First` citation keys while retaining existing index keys.
- Reject `--keywords` and `--retry-failed` with `--meta-analysis` and correct the CLI examples.

## [1.0.0] - 2026-12-25

### Added
- Standardized docxology public-repository documentation, release metadata, tests/CI records and verification.

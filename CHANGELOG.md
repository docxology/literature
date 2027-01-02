# Changelog

All notable changes to this project are documented here.

## [Unreleased]

### Fixed
- Label reused summaries as skipped in workflow CSV reports.
- Fix #44 so Bash with `set -e` counts created, existing and failed directories
  without exiting on the first increment. Test option 1.3 on a fresh tree, a
  repeat run and file collisions.
  On Python 3.12.16, `python -m pytest -q -m 'not requires_ollama and not requires_network'` passed 1,767 tests, skipped 2 and deselected 109.
- Remove the undefined `log_file_generated` export and check every public logging name. Test four DOI formats offline, mark real arXiv and bioRxiv lookups as network-dependent and allow 60 seconds for the multi-page plot test.
  On Python 3.12.16, `python -m pytest -q -m 'not requires_ollama and not requires_network'` passed 1,764 tests, skipped 2 and deselected 109.
- Preserve the paper body and short final spans when splitting text with or without section headings.
- Refine rejected drafts in a fresh context, using source excerpts when the revision request is too large. Regeneration honors the selected settings for both single-stage and two-stage summaries.
- Report missing chunks, retain the last rejected text for review and return claims and validated methods and tools from long papers. Save one quality record with the attempt count and any classification.
- Load search settings and menu statistics from the configured library. Use the surname in `Last, First` citation keys while retaining existing index keys.
- Reject `--keywords` and `--retry-failed` with `--meta-analysis` and correct the CLI examples.
- Count only pages scanned by the link checker and avoid using a parent repository’s index for standalone copies.

### Verification

On the source commit `f0516ea282503e42d2987e4388a0b55a789ad90d`, the following checks passed in a clean checkout and a private copy of its tracked files.

- In the checkout, `python -B scripts/check_docs_links.py` passed. It reported 154 Markdown files, including 10 manuscript files excluded from the relative-link scan. In the private copy, `python scripts/check_docs_links.py` also passed.
- `python scripts/replay_manuscript_fixture.py` passed in the copy.
- `python -m pytest -q -m 'not requires_ollama and not requires_network' --timeout=120 --cov=infrastructure --cov-report=term-missing` ran in the copy. 1,762 tests passed, two skipped and 105 were deselected. Infrastructure coverage was 55.78%. Live Ollama and network integrations were outside this run.

## [2026.12.29] (planned)

### Changed

- Use calendar versions for development and cite the archived software separately.
- Resolve relative Markdown links from their containing page. Fix the two guide links in the Cursor project instructions and check for a misleading file with the same name at the root.

### Verification

In a private source copy with Python 3.12, the following checks passed.

- `python scripts/check_docs_links.py` checked 144 public Markdown files.
- `python scripts/replay_manuscript_fixture.py` reproduced the offline metadata fixture.
- `python -m pytest -q -m 'not requires_ollama and not requires_network' --timeout=120 --cov=infrastructure --cov-report=term-missing` ran with 1763 passed, 2 skipped, 105 deselected and 55.78% infrastructure coverage.

## [1.0.0] - 2026-12-25

### Added
- Standardized docxology public-repository documentation, release metadata, tests/CI records and verification.

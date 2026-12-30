# Versioning and releases

The planned development version is `2026.12.29`. Use `YYYY.MM.DD[.N]` for
new work. Keep `pyproject.toml`, `infrastructure.__version__`, the citation,
CodeMeta, the manuscript and the planned changelog heading aligned.

The [1.0.0 release notes](../releases/v1.0.0.md) retain their 2026-12-25
date. The [Zenodo software record](../manuscript-status.md) remains a
separate reference in `CITATION.cff`.

Before release: regenerate derived docs, run tests, add release notes under
`docs/releases/`, and tag only with maintainer authorization. Never move or
delete tags or minted DOIs.

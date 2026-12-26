# Verification record — Literature Search and Management System

## Local commands

```bash
python -m pytest -q -m 'not requires_ollama and not requires_network'
```

## Expectations

- Run the commands above on the exact commit under review.
- Record exact commands and results in PR descriptions and [CHANGELOG.md](../CHANGELOG.md).
- Keep documentation links valid and release metadata consistent across `pyproject.toml`/`package.json`, `CITATION.cff`, `CHANGELOG.md` and `codemeta.json`.

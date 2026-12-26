# Contributing to Literature Search and Management System

## Setup and checks

1. Read the repository [AGENTS.md](AGENTS.md) and [README.md](README.md).
2. Use the locked development environment documented there.
3. Run the verification commands in [docs/verification.md](docs/verification.md): `python -m pytest -q -m 'not requires_ollama and not requires_network'`.
4. Update [CHANGELOG.md](CHANGELOG.md), docs and tests with each change.

## Review expectations

- Keep documentation links resolvable from the repository tree.
- Preserve existing scientific results and release artifacts unless the change explicitly updates and re-verifies them.
- Do not commit generated caches, build output, secrets or private data.
- Cite and license contributions consistently with [CITATION.cff](CITATION.cff) and [LICENSE](LICENSE).

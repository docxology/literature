# Verification guide — Literature Search and Management System

Run the repository checks from a clean checkout:

```bash
python -m pytest -q -m 'not requires_ollama and not requires_network'
```

Record both the exact command and observed outcome in the PR or release note.
See [docs/verification.md](../verification.md) for the maintained verification record.

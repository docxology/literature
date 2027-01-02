# Reporting Module

Reporting with JSON/CSV/HTML export.

## Components

- **reporter.py**: `LiteratureReporter` for generating reports

## Quick Start

```python
from infrastructure.literature.reporting import LiteratureReporter

reporter = LiteratureReporter("output/reports")
reporter.generate_workflow_report(workflow_result, format="all")
```

## Features

- Multiple export formats (JSON, CSV, HTML)
- Workflow statistics
- Paper metadata export
- Summary reports. The CSV `Summary Status` column distinguishes `skipped`
  for reused summaries, `success` for new summaries, `failed` for failed
  attempts, and `not_attempted` for papers without a result.

## See Also

- [`AGENTS.md`](AGENTS.md) - Documentation
- [`../AGENTS.md`](../AGENTS.md) - Literature module overview



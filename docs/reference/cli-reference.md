# CLI Reference

Command-line interface reference.

## Literature CLI

### Create local directories

Run `bash run_literature.sh --option 1.3` to prepare `data/` and its
`pdfs/`, `summaries/`, `extracted_text/` and `output/` subdirectories.
This option works offline and reports how many directories it created or reused.
If an existing file blocks a directory, setup leaves the file intact, tries
the remaining directories, reports the failure count and exits with status 1.

### Search Command

```bash
python3 -m infrastructure.literature.core.cli search "query" [options]
```

**Options:**
- `--limit N` - Limit results per source (defaults to `LITERATURE_DEFAULT_LIMIT` or 10)
- `--sources SOURCES` - Comma-separated source list, overriding `LITERATURE_SOURCES`
- `--download` - Download PDFs automatically

Search reads the [environment settings](../guides/configuration.md), including
`LITERATURE_LIBRARY_INDEX`, `LITERATURE_BIBTEX_FILE` and `LITERATURE_DOWNLOAD_DIR`.
Use the same settings for subsequent library commands.

**Examples:**
```bash
# Basic search
python3 -m infrastructure.literature.core.cli search "machine learning"

# Search with options
python3 -m infrastructure.literature.core.cli search "transformers" \
    --limit 20 \
    --sources arxiv,semanticscholar \
    --download
```

### Library Commands

#### List

```bash
python3 -m infrastructure.literature.core.cli library list
```

The command displays every index entry.

#### Stats

```bash
python3 -m infrastructure.literature.core.cli library stats
```

#### Export

```bash
python3 -m infrastructure.literature.core.cli library export [--output FILE]
```

`list`, `stats`, and `export` use the index selected by
`LITERATURE_LIBRARY_INDEX`. If you omit `--output`, the export is written beside
that index as `<index_stem>_export.json`. For example, `data/library.json`
exports to `data/library_export.json`. An explicit output must be a separate
file. See the [export format](data-formats.md#library-export-library_exportjson).

## LLM CLI

### Query Command

```bash
python3 -m infrastructure.llm.cli query "prompt" [options]
```

**Options:**
- `--short` - Short response mode
- `--long` - Long response mode
- `--stream` - Stream output
- `--model MODEL` - Override model
- `--temperature FLOAT` - Temperature
- `--max-tokens INT` - Max tokens
- `--seed INT` - Random seed

**Examples:**
```bash
# Basic query
python3 -m infrastructure.llm.cli query "What is machine learning?"

# Short response
python3 -m infrastructure.llm.cli query --short "Define AI"

# With options
python3 -m infrastructure.llm.cli query \
    --temperature 0.0 \
    --seed 42 \
    "Test query"
```

### Check Command

```bash
python3 -m infrastructure.llm.cli check
```

### Models Command

```bash
python3 -m infrastructure.llm.cli models
```

### Template Command

```bash
# List templates
python3 -m infrastructure.llm.cli template --list

# Apply template
python3 -m infrastructure.llm.cli template TEMPLATE_NAME --input "text"
```

## Orchestrator Script

### Literature Search Script

```bash
python3 scripts/literature_search.py [options]
```

**Modes:**
- `--search` - Search for papers (orchestrated pipeline: search → download → summarize)
- `--search-only` - Search without downloading
- `--download-only` - Download PDFs only
- `--extract-text` - Extract text from PDFs
- `--summarize` - Generate summaries
- `--meta-analysis` - Analyze existing library data. This mode rejects `--keywords` and `--retry-failed`.
- `--cleanup` - Clean up library
- `--llm-operation OPERATION` - Multi-paper LLM operations

**Options:**
- `--keywords KEYWORDS` - Comma-separated keywords for search (prompts if not provided)
- `--limit N` - Papers per keyword (default: from LITERATURE_DEFAULT_LIMIT or 25)
- `--retry-failed` - Retry previously failed downloads (default: False - failed downloads are skipped)
- `--clear-pdfs` - Clear all PDFs before download (default: False, incremental/additive)
- `--clear-summaries` - Clear all summaries before generation (default: False, incremental/additive)
- `--clear-library` - Clear library index before operations (requires confirmation, default: False)
- `--paper-config PATH` - Path to YAML config file for paper selection (default: `data/paper_selection.yaml`)
- `--with-embeddings` - Enable embedding analysis for meta-analysis (requires Ollama and `--meta-analysis` flag)

**Note:** The `cli search` command accepts `--sources`; `scripts/literature_search.py` configures sources via the `LITERATURE_SOURCES` environment variable (no CLI flag). See [Configuration Guide](../guides/configuration.md) for details.

**Failed Download Behavior:**

By default, papers with previously failed downloads are **automatically skipped** to avoid wasting time on access-restricted or unavailable papers. The system tracks failures in `data/failed_downloads.json`.

- **Default (no flag)**: Failed downloads are skipped with a message: `⊘ Skipping {citation_key}: previously failed ({reason}). Use --retry-failed to retry.`
- **With `--retry-failed`**: Previously failed downloads are retried, useful for network errors or temporary issues

This flag works with:
- `--search` - Search and download workflow
- `--download-only` - Download existing bibliography entries

**Examples:**
```bash
# Search
python3 scripts/literature_search.py --search --keywords "machine learning"

# Summarize
python3 scripts/literature_search.py --summarize

# Meta-analysis (standard, no embeddings)
python3 scripts/literature_search.py --meta-analysis

# Meta-analysis with embeddings (requires Ollama)
python3 scripts/literature_search.py --meta-analysis --with-embeddings
```

## See Also

- **[API Reference](api-reference.md)** - Python API documentation
- **[Configuration Guide](../guides/configuration.md)** - Configuration options
- **[Reference AGENTS.md](AGENTS.md)** - Reference documentation standards


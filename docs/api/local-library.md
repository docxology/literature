# Local library and metadata replay

The library accepts authored metadata and stores the index and bibliography
on disk. The example uses a temporary library and needs no service credentials.
Run it from the repository root after [installation](../getting-started.md#installation).

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from infrastructure.literature.core.config import LiteratureConfig
from infrastructure.literature.library import LibraryIndex, ReferenceManager
from infrastructure.literature.sources.base import SearchResult

with TemporaryDirectory() as directory:
    root = Path(directory)
    config = LiteratureConfig(
        library_index_file=str(root / "library.json"),
        bibtex_file=str(root / "references.bib"),
        download_dir=str(root / "pdfs"),
        use_unpaywall=False,
    )
    index = LibraryIndex(config)
    references = ReferenceManager(config, index)
    key = references.add_reference(
        SearchResult(
            title="Notes on a synthetic catalog",
            authors=["Avery Example"],
            year=2026,
            abstract="An invented record for the local library example.",
            url="https://example.invalid/catalog",
            source="manual",
        )
    )

    reopened = LibraryIndex(config)
    entry = reopened.get_entry(key)
    assert entry is not None and entry.title == "Notes on a synthetic catalog"
    assert reopened.export_json().name == "library_export.json"
```

## Index and bibliography

| Call | Behavior |
| --- | --- |
| `LibraryIndex(config)` | Opens the configured JSON index. Call `reload()` to reread it after another operation changes the file. |
| `index.add_entry(title, authors, ...)` | Stores metadata and returns a citation key. An exact DOI match or a title match after lowercasing and stripping whitespace returns the existing key. |
| `index.get_entry(key)` | Returns a `LibraryEntry` or `None` if the key is absent. |
| `index.list_entries()` | Returns the entries as a list. |
| `index.has_paper(doi=None, title=None)` | Checks an exact DOI or a normalized title. |
| `index.export_json(path=None)` | Writes the entries as an array and returns the output path. The default is `<index_stem>_export.json` beside the index. The destination must differ from the index. |
| `ReferenceManager(config, library_index=index)` | Uses the supplied index when adding references. |
| `references.add_reference(result)` | Writes metadata to the linked index before handling the BibTeX write and returns the citation key. A BibTeX write error can leave the index entry saved. |
| `references.export_library(path=None)` | Delegates to the linked index. A manager constructed without an index raises `RuntimeError` on export. |

The [data formats reference](../reference/data-formats.md) describes the
index, export, and bibliography files.

## Reproduce the manuscript fixture

From the checkout root, run the fixture in a disposable checkout.

```bash
uv run python scripts/replay_manuscript_fixture.py
```

The script reads
[authored metadata](../../tests/fixtures/bibliographic_metadata.json), writes
the library, bibliography, and export under `output/fixture/`, and produces
`output/reports/metadata-fixture.json` and the plot under `output/figures/`.
Follow the [offline reproduction guide](../reproduction.md) for the index tests
and the pinned Template render.

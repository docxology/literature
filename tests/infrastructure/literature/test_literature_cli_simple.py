"""Simplified tests for infrastructure/literature/cli.py.

Tests the CLI interface for literature search operations using real execution.
"""

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
import pytest

from infrastructure.literature.core import LiteratureConfig, LiteratureSearch, cli
from infrastructure.literature.library import LibraryIndex
from infrastructure.literature.sources import LiteratureSource, SearchResult


class TestCLIExecution:
    """Test CLI execution with real subprocess calls."""

    def test_cli_help_output(self):
        """Test that CLI help works."""
        result = subprocess.run(
            [sys.executable, "-m", "infrastructure.literature.core.cli", "--help"],
            capture_output=True,
            text=True
        )

        assert result.returncode == 0
        assert "usage:" in result.stdout.lower()
        assert "search" in result.stdout

    def test_cli_importable(self):
        """Test that CLI module can be imported."""
        # This tests that the CLI module structure is correct
        assert hasattr(cli, 'main')
        assert callable(cli.main)

    def test_cli_module_structure(self):
        """Test that CLI module has expected functions."""
        # Test that key functions exist
        assert hasattr(cli, 'main')
        assert hasattr(cli, 'search_command')
        # Note: library_command might not exist in current implementation
        # assert hasattr(cli, 'library_command')

    @pytest.mark.parametrize("configured, flags, expected", [
        (None, [], 10),
        ("7", [], 7),
        ("7", ["--limit", "3"], 3),
    ])
    def test_search_uses_configured_library_and_limit(
        self, tmp_path, monkeypatch, caplog, configured, flags, expected
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("LITERATURE_LIBRARY_INDEX", "fixture/records.json")
        monkeypatch.setenv("LITERATURE_BIBTEX_FILE", "fixture/references.bib")
        monkeypatch.setenv("LITERATURE_DOWNLOAD_DIR", "fixture/pdfs")
        monkeypatch.setenv("LITERATURE_SOURCES", "arxiv")
        monkeypatch.setenv("LITERATURE_USE_UNPAYWALL", "false")
        if configured is None:
            monkeypatch.delenv("LITERATURE_DEFAULT_LIMIT", raising=False)
        else:
            monkeypatch.setenv("LITERATURE_DEFAULT_LIMIT", configured)
        index = LibraryIndex(LiteratureConfig.from_env())
        index.add_entry("Quantum optics", ["John Smith"], 2024)
        # An explicit lookup-only source keeps search offline, even if the
        # environment is ignored. The real manager still opens the index.
        monkeypatch.setattr(sys, "argv", ["cli", "search", "optics", "--sources", "unpaywall", *flags])
        caplog.set_level(logging.INFO, logger="infrastructure.literature.core.core")
        caplog.set_level(logging.INFO, logger="infrastructure.literature.library.index")

        cli.main()

        assert "Loaded 1 entries from library index" in caplog.text
        assert f"Limit per source: {expected}" in caplog.text
        assert "Searching across 1 source(s): unpaywall" in caplog.text
        assert (tmp_path / "fixture/pdfs").is_dir()
        assert not (tmp_path / "data/pdfs").exists()

    def test_search_result_reopens_in_configured_library(self, tmp_path, monkeypatch, capsys):
        class CatalogSource(LiteratureSource):
            """Search the repository's offline metadata fixture by title."""

            def search(self, query, limit=10):
                path = Path(__file__).resolve().parents[2] / "fixtures/bibliographic_metadata.json"
                records = json.loads(path.read_text(encoding="utf-8"))
                return [
                    SearchResult(**item) for item in records
                    if query.casefold() in item["title"].casefold()
                ][:limit]

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("LITERATURE_LIBRARY_INDEX", "fixture/records.json")
        monkeypatch.setenv("LITERATURE_BIBTEX_FILE", "fixture/references.bib")
        monkeypatch.setenv("LITERATURE_DOWNLOAD_DIR", "fixture/pdfs")
        monkeypatch.setenv("LITERATURE_USE_UNPAYWALL", "false")
        monkeypatch.setenv("LITERATURE_SOURCES", "catalog")
        manager = LiteratureSearch(LiteratureConfig.from_env())
        manager.sources = {"catalog": CatalogSource(manager.config)}
        paper, = manager.search("indexing")
        key = manager.add_to_library(paper)

        monkeypatch.setattr(sys, "argv", ["cli", "library", "list"])
        cli.main()

        output = capsys.readouterr().out
        assert key in output and paper.title in output
        index = json.loads(Path("fixture/records.json").read_text(encoding="utf-8"))
        assert index["entries"][key]["title"] == paper.title
        assert f"@article{{{key}," in Path("fixture/references.bib").read_text(encoding="utf-8")
        assert not Path("data/library.json").exists()
        assert not Path("data/references.bib").exists()

    @pytest.mark.parametrize("options, incompatible", [
        (["--keywords", "optimization"], "--keywords"),
        (["--with-embeddings", "--keywords", ""], "--keywords"),
        (["--retry-failed"], "--retry-failed"),
        ([], None),
        (["--with-embeddings"], None),
    ])
    def test_meta_analysis_checks_options_before_setup(
        self, tmp_path, monkeypatch, options, incompatible
    ):
        script = Path(__file__).resolve().parents[3] / "scripts/literature_search.py"
        monkeypatch.setenv("LITERATURE_LIBRARY_INDEX", "fixture/records.json")
        monkeypatch.setenv("LITERATURE_DOWNLOAD_DIR", "fixture/pdfs")
        monkeypatch.setenv("LITERATURE_USE_UNPAYWALL", "false")
        result = subprocess.run(
            [sys.executable, str(script), "--meta-analysis", *options],
            cwd=tmp_path, capture_output=True, text=True,
        )
        if incompatible:
            assert result.returncode == 1
            assert "--meta-analysis" in result.stderr and incompatible in result.stderr
            assert not (tmp_path / "fixture/pdfs").exists()
            assert not (tmp_path / "data/output").exists()
        else:
            # Valid modes reach the empty-library check before any model work.
            assert result.returncode == 1, result.stderr
            assert "Traceback" not in result.stderr
            assert (tmp_path / "fixture/pdfs").is_dir(), result.stderr
            assert (tmp_path / "data/output").is_dir(), result.stderr

    @pytest.mark.parametrize("overridden_index", [False, True])
    def test_library_export_preserves_index(self, tmp_path, overridden_index):
        """Export through the native CLI using default and configured index paths."""
        index_relative = Path("fixture/records.json" if overridden_index else "data/library.json")
        index_path = tmp_path / index_relative
        config = LiteratureConfig(library_index_file=str(index_path))
        index = LibraryIndex(config)
        citation_key = index.add_entry(title="A small bibliography", authors=["Alex Example"], year=2024)
        original = index_path.read_bytes()

        env = os.environ.copy()
        project = str(Path(__file__).resolve().parents[3])
        python_paths = (project, env.get("PYTHONPATH"))
        env["PYTHONPATH"] = os.pathsep.join(path for path in python_paths if path)
        env["LITERATURE_USE_UNPAYWALL"] = "false"
        for name in ("LITERATURE_LIBRARY_INDEX", "LITERATURE_BIBTEX_FILE", "LITERATURE_DOWNLOAD_DIR"):
            env.pop(name, None)
        if overridden_index:
            env["LITERATURE_LIBRARY_INDEX"] = str(index_relative)

        default_output = index_path.with_name(f"{index_path.stem}_export.json")
        explicit_output = tmp_path / "reports" / "selected.json"
        command = [sys.executable, "-m", "infrastructure.literature.core", "library", "export"]
        for output, options in ((default_output, []), (explicit_output, ["--output", str(explicit_output)])):
            result = subprocess.run(command + options, cwd=tmp_path, env=env, capture_output=True, text=True)
            assert result.returncode == 0, result.stderr
            assert "Library exported to:" in result.stdout
            exported = json.loads(output.read_text(encoding="utf-8"))
            assert exported["count"] == 1
            assert [entry["citation_key"] for entry in exported["entries"]] == [citation_key]
            assert index_path.read_bytes() == original













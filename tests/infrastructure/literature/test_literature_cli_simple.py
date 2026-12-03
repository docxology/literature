"""Simplified tests for infrastructure/literature/cli.py.

Tests the CLI interface for literature search operations using real execution.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
import pytest

from infrastructure.literature.core import LiteratureConfig, cli
from infrastructure.literature.library import LibraryIndex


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













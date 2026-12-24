"""Tests for infrastructure.literature.library.clear module.

Clear operations must resolve paths from the supplied configuration so
non-default library layouts are supported without touching hardcoded
``data/`` directories.
"""

import json
from pathlib import Path

from infrastructure.literature.core.config import LiteratureConfig
from infrastructure.literature.library import (
    LibraryIndex,
    clear_library,
    clear_pdfs,
    clear_summaries,
)


def make_config(tmp_path: Path) -> LiteratureConfig:
    """Build a configuration whose paths all live under tmp_path."""
    config = LiteratureConfig()
    config.download_dir = str(tmp_path / "custom" / "pdfs")
    config.summary_dir = str(tmp_path / "custom" / "summaries")
    config.extracted_text_dir = str(tmp_path / "custom" / "extracted_text")
    config.bibtex_file = str(tmp_path / "custom" / "references.bib")
    config.library_index_file = str(tmp_path / "custom" / "library.json")
    config.progress_file = str(tmp_path / "custom" / "summarization_progress.json")
    return config


class TestClearPdfs:
    """Tests for configured PDF clearing."""

    def test_clear_pdfs_nonexistent_directory(self, tmp_path):
        config = make_config(tmp_path)

        result = clear_pdfs(confirm=False, config=config)

        assert result["success"] is True
        assert result["files_removed"] == 0
        assert "does not exist" in result["message"]

    def test_clear_pdfs_no_files(self, tmp_path):
        config = make_config(tmp_path)
        Path(config.download_dir).mkdir(parents=True)

        result = clear_pdfs(confirm=False, config=config)

        assert result["success"] is True
        assert result["files_removed"] == 0
        assert "No PDFs to clear" in result["message"]

    def test_clear_pdfs_with_files_updates_index(self, tmp_path):
        config = make_config(tmp_path)
        pdf_dir = Path(config.download_dir)
        pdf_dir.mkdir(parents=True)
        pdf_one = pdf_dir / "paper1.pdf"
        pdf_two = pdf_dir / "paper2.pdf"
        pdf_one.write_bytes(b"pdf content 1" * 100)
        pdf_two.write_bytes(b"pdf content 2" * 100)

        index = LibraryIndex(config)
        key = index.add_entry(title="Paper One", authors=["Author"], year=2024)
        index.update_pdf_path(key, str(pdf_one))

        result = clear_pdfs(confirm=False, config=config)

        assert result["success"] is True
        assert result["files_removed"] == 2
        assert result["size_freed_mb"] > 0
        assert not pdf_one.exists()
        assert not pdf_two.exists()
        assert LibraryIndex(config).get_entry(key).pdf_path is None

    def test_clear_pdfs_ignores_default_directory(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        default_pdf = tmp_path / "data" / "pdfs" / "keep.pdf"
        default_pdf.parent.mkdir(parents=True)
        default_pdf.write_bytes(b"keep me")

        config = make_config(tmp_path)
        custom_dir = Path(config.download_dir)
        custom_dir.mkdir(parents=True)
        custom_pdf = custom_dir / "mine.pdf"
        custom_pdf.write_bytes(b"mine")

        result = clear_pdfs(confirm=False, config=config)

        assert result["success"] is True
        assert result["files_removed"] == 1
        assert not custom_pdf.exists()
        assert default_pdf.exists()

    def test_clear_pdfs_interactive_cancelled(self, tmp_path, monkeypatch):
        config = make_config(tmp_path)
        pdf_dir = Path(config.download_dir)
        pdf_dir.mkdir(parents=True)
        (pdf_dir / "paper.pdf").write_bytes(b"content")

        monkeypatch.setattr("builtins.input", lambda *_args: "n")

        result = clear_pdfs(confirm=True, interactive=True, config=config)

        assert result["success"] is False
        assert result["files_removed"] == 0
        assert "cancelled" in result["message"].lower()


class TestClearSummaries:
    """Tests for configured summary clearing."""

    def test_clear_summaries_nonexistent_directory(self, tmp_path):
        config = make_config(tmp_path)

        result = clear_summaries(confirm=False, config=config)

        assert result["success"] is True
        assert result["files_removed"] == 0
        assert "does not exist" in result["message"]

    def test_clear_summaries_no_files(self, tmp_path):
        config = make_config(tmp_path)
        Path(config.summary_dir).mkdir(parents=True)

        result = clear_summaries(confirm=False, config=config)

        assert result["success"] is True
        assert result["files_removed"] == 0
        assert "No summaries to clear" in result["message"]

    def test_clear_summaries_with_files(self, tmp_path):
        config = make_config(tmp_path)
        summaries_dir = Path(config.summary_dir)
        summaries_dir.mkdir(parents=True)
        summary_one = summaries_dir / "paper1_summary.md"
        summary_two = summaries_dir / "paper2_summary.md"
        summary_one.write_text("# Summary 1")
        summary_two.write_text("# Summary 2")

        result = clear_summaries(confirm=False, config=config)

        assert result["success"] is True
        assert result["files_removed"] == 2
        assert result["size_freed_mb"] >= 0
        assert not summary_one.exists()
        assert not summary_two.exists()

    def test_clear_summaries_ignores_default_directory(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        default_summary = tmp_path / "data" / "summaries" / "keep_summary.md"
        default_summary.parent.mkdir(parents=True)
        default_summary.write_text("# keep")

        config = make_config(tmp_path)
        custom_dir = Path(config.summary_dir)
        custom_dir.mkdir(parents=True)
        custom_summary = custom_dir / "mine_summary.md"
        custom_summary.write_text("# mine")

        result = clear_summaries(confirm=False, config=config)

        assert result["success"] is True
        assert result["files_removed"] == 1
        assert not custom_summary.exists()
        assert default_summary.exists()

    def test_clear_summaries_interactive_cancelled(self, tmp_path, monkeypatch):
        config = make_config(tmp_path)
        summaries_dir = Path(config.summary_dir)
        summaries_dir.mkdir(parents=True)
        (summaries_dir / "paper_summary.md").write_text("# Summary")

        monkeypatch.setattr("builtins.input", lambda *_args: "n")

        result = clear_summaries(confirm=True, interactive=True, config=config)

        assert result["success"] is False
        assert result["files_removed"] == 0
        assert "cancelled" in result["message"].lower()


class TestClearLibrary:
    """Tests for complete configured clearing."""

    def test_clear_library_already_empty(self, tmp_path):
        config = make_config(tmp_path)

        result = clear_library(confirm=False, config=config)

        assert result["success"] is True
        assert result["entries_removed"] == 0
        assert result["pdfs_removed"] == 0
        assert result["summaries_removed"] == 0
        assert "already empty" in result["message"].lower()

    def test_clear_library_complete(self, tmp_path):
        config = make_config(tmp_path)
        pdf_dir = Path(config.download_dir)
        pdf_dir.mkdir(parents=True)
        pdf_one = pdf_dir / "paper1.pdf"
        pdf_one.write_bytes(b"pdf content")

        summaries_dir = Path(config.summary_dir)
        summaries_dir.mkdir(parents=True)
        summary_one = summaries_dir / "paper1_summary.md"
        summary_one.write_text("# Summary")

        progress_file = Path(config.progress_file)
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress_file.write_text("{}")

        bibtex_file = Path(config.bibtex_file)
        bibtex_file.parent.mkdir(parents=True, exist_ok=True)
        bibtex_file.write_text("@article{test2024}")

        index = LibraryIndex(config)
        index.add_entry(title="Paper One", authors=["Author"], year=2024)

        result = clear_library(confirm=False, config=config)

        assert result["success"] is True
        assert result["entries_removed"] == 1
        assert result["pdfs_removed"] == 1
        assert result["summaries_removed"] == 1
        assert result["progress_file_removed"] is True
        assert result["bibtex_file_removed"] is True
        assert not pdf_one.exists()
        assert not summary_one.exists()
        assert not progress_file.exists()
        assert not bibtex_file.exists()
        index_file = Path(config.library_index_file)
        assert index_file.exists()
        index_data = json.loads(index_file.read_text())
        assert index_data["count"] == 0
        assert index_data["entries"] == {}

    def test_clear_library_ignores_default_paths(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        default_files = [
            tmp_path / "data" / "pdfs" / "keep.pdf",
            tmp_path / "data" / "summaries" / "keep_summary.md",
            tmp_path / "data" / "references.bib",
            tmp_path / "literature" / "summarization_progress.json",
        ]
        for path in default_files:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("keep")

        config = make_config(tmp_path)
        Path(config.download_dir).mkdir(parents=True)
        (Path(config.download_dir) / "mine.pdf").write_bytes(b"mine")
        Path(config.summary_dir).mkdir(parents=True)
        (Path(config.summary_dir) / "mine_summary.md").write_text("# mine")
        Path(config.progress_file).parent.mkdir(parents=True, exist_ok=True)
        Path(config.progress_file).write_text("{}")
        Path(config.bibtex_file).parent.mkdir(parents=True, exist_ok=True)
        Path(config.bibtex_file).write_text("@article{mine}")
        LibraryIndex(config).add_entry(title="Mine", authors=["Author"], year=2024)

        result = clear_library(confirm=False, config=config)

        assert result["success"] is True
        assert all(path.exists() for path in default_files)

    def test_clear_library_interactive_cancelled(self, tmp_path, monkeypatch):
        config = make_config(tmp_path)
        pdf_dir = Path(config.download_dir)
        pdf_dir.mkdir(parents=True)
        (pdf_dir / "paper.pdf").write_bytes(b"content")
        LibraryIndex(config).add_entry(title="Paper", authors=["Author"], year=2024)

        monkeypatch.setattr("builtins.input", lambda *_args: "n")

        result = clear_library(confirm=True, interactive=True, config=config)

        assert result["success"] is False
        assert result["entries_removed"] == 0
        assert "cancelled" in result["message"].lower()

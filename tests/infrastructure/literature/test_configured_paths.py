"""Regression tests for configured output paths and extracted-text freshness."""

import os
import time
from pathlib import Path

from infrastructure.literature.core.config import LiteratureConfig
from infrastructure.literature.core.core import LiteratureSearch
from infrastructure.literature.library.index import LibraryEntry
from infrastructure.literature.summarization.extractor import TextExtractor
from infrastructure.literature.summarization.orchestrator import (
    find_papers_needing_extraction,
    find_papers_needing_summary,
    get_library_analysis,
)
from infrastructure.literature.workflow import LiteratureWorkflow, WorkflowResult
from infrastructure.literature.workflow.operations.search import run_search


def make_config(tmp_path: Path) -> LiteratureConfig:
    config = LiteratureConfig()
    config.download_dir = str(tmp_path / "custom" / "pdfs")
    config.summary_dir = str(tmp_path / "custom" / "summaries")
    config.extracted_text_dir = str(tmp_path / "custom" / "extracted_text")
    config.bibtex_file = str(tmp_path / "custom" / "refs.bib")
    config.library_index_file = str(tmp_path / "custom" / "library.json")
    config.progress_file = str(tmp_path / "custom" / "progress.json")
    return config


class TestTextExtractorConfig:
    def test_uses_configured_extracted_text_dir(self, tmp_path):
        config = make_config(tmp_path)

        extractor = TextExtractor(config=config)

        assert extractor.extracted_text_dir == Path(config.extracted_text_dir)
        assert extractor.extracted_text_dir.exists()

    def test_stale_cache_is_ignored_and_refreshed(self, tmp_path):
        config = make_config(tmp_path)
        extractor = TextExtractor(config=config)
        text_file = extractor.extracted_text_dir / "paper2024test.txt"
        text_file.write_text("stale text")
        pdf_path = Path(config.download_dir) / "paper2024test.pdf"
        pdf_path.parent.mkdir(parents=True)
        pdf_path.write_bytes(b"%PDF-1.4")

        old = time.time() - 100
        os.utime(text_file, (old, old))

        assert extractor.has_extracted_text("paper2024test", pdf_path=pdf_path) is False
        assert extractor.load_extracted_text("paper2024test", pdf_path=pdf_path) is None

        text_file.write_text("fresh text")
        fresh = time.time() + 10
        os.utime(text_file, (fresh, fresh))

        assert extractor.has_extracted_text("paper2024test", pdf_path=pdf_path) is True
        assert extractor.load_extracted_text("paper2024test", pdf_path=pdf_path) == "fresh text"


class TestOrchestratorConfiguredPaths:
    def test_find_papers_needing_extraction_and_summary(self, tmp_path):
        config = make_config(tmp_path)
        pdf_dir = Path(config.download_dir)
        pdf_dir.mkdir(parents=True)
        extracted_dir = Path(config.extracted_text_dir)
        extracted_dir.mkdir(parents=True)
        summary_dir = Path(config.summary_dir)
        summary_dir.mkdir(parents=True)

        pdf_path = pdf_dir / "paper2024test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4")
        entry = LibraryEntry(
            citation_key="paper2024test",
            title="Paper",
            authors=["Author"],
            year=2024,
            pdf_path=str(pdf_path),
        )

        needing_extraction = find_papers_needing_extraction([entry], config=config)
        assert [path.name for _, path in needing_extraction] == ["paper2024test.pdf"]

        extracted_file = extracted_dir / "paper2024test.txt"
        extracted_file.write_text("text")
        fresh = time.time() + 10
        os.utime(extracted_file, (fresh, fresh))

        assert find_papers_needing_extraction([entry], config=config) == []
        needing_summary = find_papers_needing_summary([entry], config=config)
        assert [path.name for _, path in needing_summary] == ["paper2024test.pdf"]

        (summary_dir / "paper2024test_summary.md").write_text("# Summary")
        assert find_papers_needing_summary([entry], config=config) == []

        analysis = get_library_analysis([entry], config=config)
        assert analysis["total_papers"] == 1
        assert analysis["papers_with_pdf"] == 1
        assert analysis["papers_with_summary"] == 1
        assert analysis["total_pdfs_filesystem"] == 1
        assert analysis["total_extracted_texts_filesystem"] == 1
        assert analysis["total_summaries_filesystem"] == 1

    def test_workflow_summary_path_uses_config(self, tmp_path):
        config = make_config(tmp_path)
        search = LiteratureSearch(config)
        workflow = LiteratureWorkflow(search)

        summary_path = workflow._get_summary_path("paper2024test")

        assert summary_path == Path(config.summary_dir) / "paper2024test_summary.md"


class TestRunSearchClearUsesConfiguredPaths:
    def _prepare(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        config = make_config(tmp_path)

        default_pdf = tmp_path / "data" / "pdfs" / "default2024paper.pdf"
        default_pdf.parent.mkdir(parents=True)
        default_pdf.write_bytes(b"%PDF-1.4 default")
        default_summary = tmp_path / "data" / "summaries" / "default2024paper_summary.md"
        default_summary.parent.mkdir(parents=True)
        default_summary.write_text("default summary")
        default_library = tmp_path / "data" / "library.json"
        default_library.write_text('{"version": "1.0", "entries": {}}')

        custom_pdf = Path(config.download_dir) / "custom2024paper.pdf"
        custom_pdf.parent.mkdir(parents=True)
        custom_pdf.write_bytes(b"%PDF-1.4 custom")
        custom_summary = Path(config.summary_dir) / "custom2024paper_summary.md"
        custom_summary.parent.mkdir(parents=True)
        custom_summary.write_text("custom summary")

        search = LiteratureSearch(config)
        workflow = LiteratureWorkflow(search)
        monkeypatch.setattr(
            workflow,
            "execute_search_and_summarize",
            lambda **kwargs: WorkflowResult(keywords=["test"]),
        )
        monkeypatch.setattr(search, "get_source_health_status", lambda: {})
        return workflow, default_pdf, default_summary, default_library, custom_pdf, custom_summary

    def _run(self, workflow, **flags):
        return run_search(
            workflow,
            keywords=["test"],
            limit=1,
            interactive=False,
            sources=["arxiv"],
            **flags,
        )

    def test_clear_pdfs_uses_configured_download_dir(self, tmp_path, monkeypatch):
        (workflow, default_pdf, _, _, custom_pdf, _
        ) = self._prepare(tmp_path, monkeypatch)

        assert self._run(workflow, clear_pdfs=True) == 0

        assert not custom_pdf.exists()
        assert default_pdf.exists()

    def test_clear_summaries_uses_configured_summary_dir(self, tmp_path, monkeypatch):
        (workflow, _, default_summary, _, _, custom_summary
        ) = self._prepare(tmp_path, monkeypatch)

        assert self._run(workflow, clear_summaries=True) == 0

        assert not custom_summary.exists()
        assert default_summary.exists()

    def test_clear_library_uses_configured_paths(self, tmp_path, monkeypatch):
        (workflow, default_pdf, default_summary, default_library, custom_pdf, custom_summary
        ) = self._prepare(tmp_path, monkeypatch)

        assert self._run(workflow, clear_library=True) == 0

        assert not custom_pdf.exists()
        assert not custom_summary.exists()
        assert default_pdf.exists()
        assert default_summary.exists()
        assert default_library.exists()

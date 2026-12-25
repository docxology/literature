"""Regression tests for the HTML text fallback pipeline (issue #18)."""

from pathlib import Path

from infrastructure.literature.core.config import LiteratureConfig
from infrastructure.literature.core.core import LiteratureSearch
from infrastructure.literature.library.index import LibraryIndex
from infrastructure.literature.pdf.handler import PDFHandler
from infrastructure.literature.sources import SearchResult
from infrastructure.literature.summarization.orchestrator import (
    find_papers_needing_extraction,
    find_papers_needing_summary,
)
from infrastructure.literature.workflow.operations.download import (
    find_papers_needing_pdf,
)


def make_config(tmp_path: Path) -> LiteratureConfig:
    config = LiteratureConfig()
    config.download_dir = str(tmp_path / "custom" / "pdfs")
    config.summary_dir = str(tmp_path / "custom" / "summaries")
    config.extracted_text_dir = str(tmp_path / "custom" / "extracted_text")
    config.bibtex_file = str(tmp_path / "custom" / "refs.bib")
    config.library_index_file = str(tmp_path / "custom" / "library.json")
    config.progress_file = str(tmp_path / "custom" / "progress.json")
    return config


def html_page() -> bytes:
    body = " ".join(f"term{index}" for index in range(400))
    return (
        "<html><body><article>"
        "<h1>An HTML only paper</h1>"
        "<p>Abstract. Introduction. Methods. Results. Discussion. Conclusion. "
        f"{body}</p></article></body></html>"
    ).encode()


def make_result() -> SearchResult:
    return SearchResult(
        title="An HTML only paper",
        authors=["Test Author"],
        year=2024,
        abstract="Abstract",
        url="https://example.com/paper",
        pdf_url="https://example.com/paper.pdf",
        source="arxiv",
    )


class FakeResponse:
    def __init__(self, content: bytes):
        self.status_code = 200
        self.headers = {"Content-Type": "text/html; charset=utf-8"}
        self.content = content


class TestHtmlFallbackPipeline:
    def test_html_fallback_is_indexed_and_selectable(self, tmp_path, monkeypatch):
        config = make_config(tmp_path)
        library = LibraryIndex(config)
        result = make_result()
        citation_key = library.add_entry(
            title=result.title,
            authors=result.authors,
            year=result.year,
            url=result.url,
            pdf_url=result.pdf_url,
            source=result.source,
        )
        handler = PDFHandler(config, library)

        monkeypatch.setattr(
            handler._downloader,
            "download_with_enhanced_retry",
            lambda *args, **kwargs: (
                False,
                Exception("HTML received"),
                "html_response",
                ["https://example.com/paper.pdf"],
            ),
        )
        requests_made = []

        def fake_get(url, **kwargs):
            requests_made.append(url)
            return FakeResponse(html_page())

        monkeypatch.setattr("requests.get", fake_get)

        downloaded_path = handler.download_pdf(result.pdf_url, result=result)

        assert downloaded_path.suffix == ".txt"
        assert downloaded_path.parent == Path(config.extracted_text_dir)
        assert downloaded_path.exists()

        entry = library.get_entry(citation_key)
        assert entry.text_path == str(downloaded_path)
        assert entry.pdf_path is None

        assert find_papers_needing_extraction([entry], config=config) == []
        needing_summary = find_papers_needing_summary([entry], config=config)
        assert [path for _, path in needing_summary] == [downloaded_path]
        assert find_papers_needing_pdf([entry], config=config) == []

        # A subsequent run reuses the extracted text instead of re-downloading.
        request_count = len(requests_made)
        second_path = handler.download_pdf(result.pdf_url, result=result)
        assert second_path == downloaded_path
        assert len(requests_made) == request_count

    def test_download_result_distinguishes_text_fallback(self, tmp_path, monkeypatch):
        config = make_config(tmp_path)
        search = LiteratureSearch(config)
        result = make_result()
        citation_key = search.library_index.add_entry(
            title=result.title,
            authors=result.authors,
            year=result.year,
            url=result.url,
            pdf_url=result.pdf_url,
            source=result.source,
        )
        text_path = Path(config.extracted_text_dir) / f"{citation_key}.txt"
        text_path.parent.mkdir(parents=True)
        text_path.write_text("HTML extracted text")

        monkeypatch.setattr(
            search.pdf_handler, "download_pdf", lambda *args, **kwargs: text_path
        )

        download_result = search.download_paper_with_result(result)

        assert download_result.success is True
        assert download_result.is_text_fallback is True
        assert download_result.text_path == text_path
        assert download_result.pdf_path is None
        assert download_result.to_dict()["text_path"] == str(text_path)

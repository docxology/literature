"""Tests for bounded-memory streaming PDF downloads."""

from pathlib import Path

from infrastructure.literature.core.config import LiteratureConfig
from infrastructure.literature.pdf.downloader import PDFDownloader


class FakeStreamingResponse:
    """Minimal streaming response double that flags full-body access."""

    def __init__(self, chunks, headers=None, status_code=200):
        self._chunks = list(chunks)
        self.headers = headers or {}
        self.status_code = status_code
        self.closed = False
        self.content_accessed = False

    @property
    def content(self):
        self.content_accessed = True
        return b"".join(self._chunks)

    def iter_content(self, chunk_size=8192):
        for chunk in self._chunks:
            yield chunk

    def close(self):
        self.closed = True


def make_config(tmp_path: Path, max_mb: float = 1.0) -> LiteratureConfig:
    config = LiteratureConfig()
    config.download_dir = str(tmp_path / "pdfs")
    config.max_pdf_download_size_mb = max_mb
    return config


class TestStreamingDownload:
    def test_download_never_accesses_response_content(self, tmp_path, monkeypatch):
        pdf_bytes = b"%PDF-1.4\n" + b"x" * 5000
        response = FakeStreamingResponse(
            [pdf_bytes[:100], pdf_bytes[100:]],
            headers={"Content-Type": "application/pdf"},
        )
        monkeypatch.setattr(
            "infrastructure.literature.pdf.downloader.requests.get",
            lambda *args, **kwargs: response,
        )
        downloader = PDFDownloader(make_config(tmp_path))
        output = Path(downloader.config.download_dir) / "paper.pdf"

        success, error, reason = downloader._download_single_attempt(
            "https://example.com/paper.pdf", output
        )

        assert success is True
        assert error is None
        assert reason is None
        assert response.content_accessed is False
        assert response.closed is True
        assert output.read_bytes() == pdf_bytes

    def test_content_length_above_limit_is_rejected(self, tmp_path, monkeypatch):
        response = FakeStreamingResponse(
            [b"%PDF-1.4"],
            headers={
                "Content-Type": "application/pdf",
                "Content-Length": "10000000",
            },
        )
        monkeypatch.setattr(
            "infrastructure.literature.pdf.downloader.requests.get",
            lambda *args, **kwargs: response,
        )
        downloader = PDFDownloader(make_config(tmp_path, max_mb=0.001))
        output = Path(downloader.config.download_dir) / "paper.pdf"

        success, _error, reason = downloader._download_single_attempt(
            "https://example.com/paper.pdf", output
        )

        assert success is False
        assert reason == "file_too_large"
        assert not output.exists()
        assert response.closed is True

    def test_stream_overflow_aborts_and_removes_partial_file(
        self, tmp_path, monkeypatch
    ):
        chunks = [b"%PDF-1.4\n", b"x" * 4096, b"y" * 4096]
        response = FakeStreamingResponse(
            chunks, headers={"Content-Type": "application/pdf"}
        )
        monkeypatch.setattr(
            "infrastructure.literature.pdf.downloader.requests.get",
            lambda *args, **kwargs: response,
        )
        downloader = PDFDownloader(make_config(tmp_path, max_mb=0.0005))
        output = Path(downloader.config.download_dir) / "paper.pdf"

        success, _error, reason = downloader._download_single_attempt(
            "https://example.com/paper.pdf", output
        )

        assert success is False
        assert reason == "file_too_large"
        assert not output.exists()
        assert response.closed is True

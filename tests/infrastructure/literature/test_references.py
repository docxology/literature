"""Tests for BibTeX reference management."""

from pathlib import Path

from infrastructure.literature.core.config import LiteratureConfig
from infrastructure.literature.core.core import LiteratureSearch
from infrastructure.literature.library.references import ReferenceManager
from infrastructure.literature.sources import SearchResult


def make_config(tmp_path: Path) -> LiteratureConfig:
    config = LiteratureConfig()
    config.bibtex_file = str(tmp_path / "references.bib")
    config.library_index_file = str(tmp_path / "library.json")
    config.download_dir = str(tmp_path / "pdfs")
    return config


def make_result(
    title: str = "Machine Learning",
    authors=None,
    doi: str = "10.1234/test",
) -> SearchResult:
    return SearchResult(
        title=title,
        authors=authors or ["John Smith"],
        year=2024,
        abstract="An abstract",
        url="https://example.com/paper",
        doi=doi,
        source="arxiv",
        venue="Journal of Tests",
    )


def unescaped_brace_count(text: str) -> int:
    """Count braces that are not escaped with a preceding backslash."""
    count = 0
    for index, char in enumerate(text):
        escaped = index > 0 and text[index - 1] == "\\"
        if char in "{}" and not escaped:
            count += 1
    return count


class TestBibtexKeyMatching:
    def test_prefix_key_is_not_treated_as_duplicate(self, tmp_path):
        manager = ReferenceManager(make_config(tmp_path))
        path = Path(manager.config.bibtex_file)

        manager._append_to_bibtex("@article{smith2024machine2,\n  title={First}\n}\n")
        manager._append_to_bibtex("@article{smith2024machine,\n  title={Second}\n}\n")

        content = path.read_text()
        assert "@article{smith2024machine," in content
        assert "@article{smith2024machine2," in content

    def test_exact_key_is_deduplicated(self, tmp_path):
        manager = ReferenceManager(make_config(tmp_path))
        path = Path(manager.config.bibtex_file)

        manager._append_to_bibtex("@article{smith2024machine,\n  title={First}\n}\n")
        manager._append_to_bibtex("@article{smith2024machine,\n  title={Second}\n}\n")

        content = path.read_text()
        assert content.count("@article{smith2024machine,") == 1
        assert "Second" not in content


class TestBibtexEscaping:
    def test_braces_and_special_characters_are_escaped(self, tmp_path):
        config = make_config(tmp_path)
        manager = ReferenceManager(config)
        result = make_result(
            title="A {broken title} & 50% done",
            authors=["Jane {Doe}"],
        )
        result.abstract = "Abstract with } unbalanced brace"

        manager.add_reference(result)
        content = Path(config.bibtex_file).read_text()

        assert r"\{broken title\}" in content
        assert r"\&" in content
        assert r"50\%" in content
        assert r"\{Doe\}" in content
        assert unescaped_brace_count(content) % 2 == 0

    def test_url_and_doi_are_escaped(self, tmp_path):
        config = make_config(tmp_path)
        manager = ReferenceManager(config)
        result = make_result(doi="10.1234/a&b%c")
        result.url = "https://example.com/a?x=1&y=2%20z"

        manager.add_reference(result)
        content = Path(config.bibtex_file).read_text()

        assert r"url={https://example.com/a?x=1\&y=2\%20z}" in content
        assert r"doi={10.1234/a\&b\%c}" in content
        assert unescaped_brace_count(content) % 2 == 0

    def test_escaped_entries_round_trip_through_remove(self, tmp_path):
        config = make_config(tmp_path)
        manager = ReferenceManager(config)
        key = manager.add_reference(
            make_result(title="Title with {braces}", authors=["Jane Doe"])
        )

        content = Path(config.bibtex_file).read_text()
        assert unescaped_brace_count(content) % 2 == 0
        assert manager.remove_reference(key) is True
        assert Path(config.bibtex_file).read_text().strip() == ""


class TestBibtexRemoval:
    def test_remove_reference_only_removes_exact_key(self, tmp_path):
        manager = ReferenceManager(make_config(tmp_path))
        path = Path(manager.config.bibtex_file)
        manager._append_to_bibtex("@article{smith2024machine,\n  title={One}\n}\n")
        manager._append_to_bibtex("@article{smith2024machine2,\n  title={Two}\n}\n")

        assert manager.remove_reference("smith2024machine") is True

        content = path.read_text()
        assert "@article{smith2024machine," not in content
        assert "@article{smith2024machine2," in content
        assert manager.remove_reference("missing2024key") is False

    def test_remove_paper_removes_bibtex_entry(self, tmp_path):
        config = make_config(tmp_path)
        search = LiteratureSearch(config)
        first = search.add_to_library(
            make_result(title="First Paper", authors=["Alice Smith"], doi="10.1234/first")
        )
        second = search.add_to_library(
            make_result(title="Second Paper", authors=["Bob Jones"], doi="10.1234/second")
        )

        assert search.remove_paper(first) is True

        content = Path(config.bibtex_file).read_text()
        assert f"@article{{{first}," not in content
        assert f"@article{{{second}," in content
        assert search.library_index.get_entry(first) is None
        assert search.library_index.get_entry(second) is not None

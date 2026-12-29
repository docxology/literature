"""Offline regression tests for rejected drafts and multi-chunk extraction."""

import json
import logging
from pathlib import Path

import pytest

from infrastructure.literature.sources import SearchResult
from infrastructure.literature.summarization.core import SummarizationEngine
from infrastructure.literature.summarization.models import SummarizationContext
from infrastructure.literature.summarization.multi_stage_summarizer import MultiStageSummarizer
from infrastructure.literature.summarization.prompt_builder import SummarizationPromptBuilder
from infrastructure.literature.summarization.quality_tracker import QualityTracker
from infrastructure.literature.summarization.validator import SummaryQualityValidator
from infrastructure.llm.core.config import LLMConfig
from infrastructure.llm.core.context import ConversationContext


class MarkdownReader:
    """Extract paragraphs and tool lists directly from a local Markdown paper."""

    def __init__(self, path, max_tokens=10000):
        self.path = path
        self.context = ConversationContext(max_tokens=max_tokens)
        self.config = LLMConfig(default_model="gemma3:4b")
        self.options = []
        self.prompts = []
        self.extractions = 0
        self.classifications = 0
        self.history_sizes = []
        self.remaining_tokens = []

    def check_connection(self):
        return self.path.is_file()

    def stream_query(self, prompt, *, options):
        """Extract a pull quote or lead line, expanding on a revision request."""
        self.history_sizes.append(len(self.context.messages))
        self.context.add_message("user", prompt)
        # Count only requests that actually reached generation.
        self.prompts.append(prompt)
        self.options.append(options)
        if "Issues to fix:" in prompt or "Fix these issues" in prompt:
            if "Issues to fix:" in prompt:
                draft, text = prompt.split("=== FULL PAPER TEXT ===\n", 1)
                text = text.split("\n\n=== REVISE TO ===", 1)[0]
            else:
                draft, text = prompt.split("Paper text:\n", 1)
                text = text.split("\n\nRewrite the summary", 1)[0]
            # Expand the draft using only the supplied source excerpts.
            quotes = (line for line in (draft + text).splitlines() if line.startswith("> "))
            summary = "\n".join(dict.fromkeys(quotes)) or text.strip()
        else:
            text = prompt.split("=== FULL PAPER TEXT ===", 1)[1].split("=== INSTRUCTIONS ===", 1)[0]
            lines = text.strip().splitlines()
            quotes = [line for line in lines if line.startswith("> ")]
            # For repeated readings of the same passage, try the next pull quote.
            if quotes:
                summary = quotes[min(self.prompts.count(prompt), len(quotes)) - 1]
            else:
                summary = lines[0] if lines else ""
            # The low-temperature reading keeps only distinct clauses.
            if options.temperature < 0.2:
                prefix = "> " if summary.startswith("> ") else ""
                clauses = summary.removeprefix(prefix).split(", ")
                summary = prefix + ", ".join(dict.fromkeys(clauses))
        self.context.add_message("assistant", summary)
        self.remaining_tokens.append(self.context.estimate_available_tokens())
        yield summary

    def query(self, prompt, *, options, reset_context):
        """Read the requested Markdown list from just this excerpt."""
        if reset_context:
            self.context.clear()
        self.context.add_message("user", prompt)
        self.extractions += 1
        excerpt = prompt.split("PAPER TEXT:\n", 1)[1].split("\n\n=== END PAPER CONTENT ===", 1)[0]
        heading = (
            "## Key Claims and Hypotheses" if "TASK: Extract key claims" in prompt
            else "## Software Frameworks and Libraries"
        )
        lines = []
        section = None
        for line in excerpt.splitlines():
            if line.startswith("## "):
                section = line
            if section == heading and line.startswith(("## ", "* ")):
                lines.append(line)
        output = "\n".join(lines)
        self.context.add_message("assistant", output)
        return output

    def query_structured(self, *, prompt, schema, options, use_native_json):
        """Read a declared category from the paper's metadata."""
        self.context.add_message("user", f"Return JSON matching {json.dumps(schema, indent=2)}\n{prompt}")
        self.classifications += 1
        category = next(line[10:] for line in prompt.splitlines() if line.startswith("Category: "))
        assert category in schema["properties"]["category"]["enum"]
        result = {"category": category, "confidence": 1.0}
        self.context.add_message("assistant", json.dumps(result))
        return result


def validation_decisions(events):
    return [
        event.metadata["should_accept"] for event in events
        if event.stage == "validation" and event.status == "completed"
    ]


@pytest.fixture
def paper(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = (
        "Library indexing records each title, author, year and DOI in a JSON index "
        "so previously imported papers retain a stable citation key.\n\n"
        "After reopening the library, the export writes a separate list of entries "
        "while the original index remains available for lookup."
    )
    path = tmp_path / "paper.md"
    path.write_text(text, encoding="utf-8")
    context = SummarizationContext("Library indexing", "", "", "", [], [], full_text=text)
    return MarkdownReader(path), context


@pytest.mark.parametrize("budget, minimum, attempts, accepted", [
    (0, 30, 1, False),
    (2, 30, 2, True),
    (2, 100, 3, False),
])
def test_rejected_draft_obeys_refinement_budget(paper, budget, minimum, attempts, accepted):
    reader, context = paper
    summarizer = MultiStageSummarizer(
        reader, SummaryQualityValidator(min_words=minimum), SummarizationPromptBuilder(reader),
        max_refinement_attempts=budget, two_stage_enabled=False,
    )
    events = []

    summary, validation, total = summarizer.summarize_with_refinement(
        context, context.full_text, {"citation_key": "index"}, "index", events.append
    )

    assert validation_decisions(events) == [False] * (attempts - 1) + [accepted]
    assert total == len(reader.options) == attempts
    assert validation.is_valid is accepted
    assert ("separate list" in summary) is (budget > 0)
    assert (reader.options[0].temperature, reader.options[0].max_tokens) == (0.3, 2000)


def test_regeneration_fits_after_discarding_rejected_chat_history(paper):
    reader, context = paper
    clause = "Library indexing preserves the original identifier assigned to each work in the catalog"
    context.full_text = ", ".join([clause] * 3)
    reader.path.write_text(context.full_text, encoding="utf-8")
    metadata = {"citation_key": "index", "authors": ["Smith, John"], "year": "2024"}
    builder = SummarizationPromptBuilder(reader)
    prompt = builder.build_draft_prompt(context, metadata)
    reader.context = ConversationContext(max_tokens=len(prompt) // 3)
    summarizer = MultiStageSummarizer(
        reader, SummaryQualityValidator(min_words=10), builder,
        max_refinement_attempts=1, two_stage_enabled=False,
    )
    events = []

    summary, validation, attempts = summarizer.summarize_with_refinement(
        context, context.full_text, metadata, "index", events.append
    )

    assert len(prompt) // 4 > reader.remaining_tokens[0]
    assert reader.history_sizes == [0, 0]
    assert reader.context.messages[0].content == prompt
    assert [(o.temperature, o.max_tokens) for o in reader.options] == [(0.3, 2000), (0.1, 3000)]
    assert validation_decisions(events) == [False, True]
    assert attempts == 2 and validation.is_valid and summary == clause


def test_low_score_too_short_uses_larger_output_limit(paper):
    reader, context = paper
    # The source contains the off-topic term, so it lowers the score below
    # 0.3 without triggering the separate hallucination strategy.
    context.full_text = context.full_text.replace("DOI", "email address")
    reader.path.write_text(context.full_text, encoding="utf-8")
    summarizer = MultiStageSummarizer(
        reader, SummaryQualityValidator(min_words=100), SummarizationPromptBuilder(reader),
        max_refinement_attempts=1, two_stage_enabled=False,
    )
    events = []

    _, validation, attempts = summarizer.summarize_with_refinement(
        context, context.full_text, {"citation_key": "index"}, "index", events.append
    )

    assert any(error.startswith("Too short:") for error in validation.errors)
    assert validation.score < 0.3
    assert attempts == 2 and validation_decisions(events) == [False, False]
    assert [(o.temperature, o.max_tokens) for o in reader.options] == [(0.3, 2000), (0.4, 4000)]


@pytest.mark.parametrize("all_empty", [False, True])
def test_chunk_progress_identifies_missing_source_numbers(paper, all_empty):
    reader, context = paper
    first = "> Library indexing assigns stable keys."
    last = "> Exported entries retain their keys."
    # The middle 4,000-character window (including overlap) has no readable lines.
    context.full_text = " " * 10000 if all_empty else first.ljust(8100) + last.ljust(1900)
    reader.path.write_text(context.full_text, encoding="utf-8")
    summarizer = MultiStageSummarizer(
        reader, SummaryQualityValidator(), SummarizationPromptBuilder(reader),
        two_stage_enabled=True, two_stage_threshold=1000, chunk_size=4000,
    )
    events = []

    if all_empty:
        with pytest.raises(ValueError, match="No chunk summaries generated"):
            summarizer.generate_draft(context, {"citation_key": "index"}, events.append)
        assert len(reader.prompts) == 3
        assert not any(e.stage == "final_summarization" for e in events)
    else:
        assert summarizer.generate_draft(context, {"citation_key": "index"}, events.append) == first
        assert len(reader.prompts) == 4
        assert f"=== Chunk 3 Summary ===\n{last}" in reader.prompts[-1]
        assert "=== Chunk 2 Summary ===" not in reader.prompts[-1]
        final, = [
            e.metadata for e in events if e.stage == "final_summarization" and "chunks_used" in e.metadata
        ]
        assert final["chunks_used"] == 2 and final["total_chunks"] == 3
        assert final["missing_chunks"] == [2]

    coverage, = [
        e for e in events if e.stage == "chunk_summarization" and e.status in {"completed", "failed"}
    ]
    assert coverage.status == ("failed" if all_empty else "completed")
    assert coverage.metadata["total_chunks"] == 3
    assert coverage.metadata["chunks_summarized"] == (0 if all_empty else 2)
    assert coverage.metadata["missing_chunks"] == ([1, 2, 3] if all_empty else [2])


def summarize_cached_paper(
    tmp_path, monkeypatch, mock_config, caplog, text, title, *,
    max_tokens=10000, chunk_size=15000, min_words=10, max_retries=0,
):
    """Exercise the public engine with its normal extracted-text cache."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LITERATURE_TWO_STAGE_ENABLED", "true")
    monkeypatch.setenv("LITERATURE_AUTO_TWO_STAGE", "true")
    monkeypatch.setenv("LITERATURE_TWO_STAGE_THRESHOLD", "200000")
    monkeypatch.setenv("LITERATURE_CHUNK_SIZE", str(chunk_size))
    cache = Path(mock_config.extracted_text_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "records.txt"
    path.write_text(text, encoding="utf-8")
    reader = MarkdownReader(path, max_tokens=max_tokens)
    engine = SummarizationEngine(
        reader, quality_validator=SummaryQualityValidator(min_words=min_words), config=mock_config
    )
    paper = SearchResult(title, ["Smith, John"], 2024, "", "")
    caplog.set_level(logging.INFO, logger="infrastructure.literature.summarization.quality_tracker")
    events = []

    result = engine.summarize_paper(
        paper, tmp_path / "records.pdf", max_retries=max_retries, progress_callback=events.append
    )

    metrics = [
        message for message in caplog.messages
        if message.startswith("Quality tracking: Recorded operation records ")
    ]
    assert len(metrics) == 1
    assert f"success: {result.success}" in metrics[0]
    metric, = QualityTracker().operation_history
    assert metric.citation_key == "records"
    assert metric.success is result.success
    assert metric.quality_score == result.quality_score
    assert metric.attempts == result.attempts
    assert metric.paper_classification == (result.classification.category if result.classification else None)
    return result, events, reader


def test_engine_includes_failed_draft_in_attempts(tmp_path, monkeypatch, mock_config, caplog):
    full_quote = (
        "> Library indexing preserves all assigned citation keys when the local collection "
        "is exported to a bibliography and reopened."
    )
    text = "Category: translation_tool\n> Library indexing.\n" + full_quote
    result, events, reader = summarize_cached_paper(
        tmp_path, monkeypatch, mock_config, caplog, text, "Library indexing", max_retries=1,
    )

    # The first pull quote is too short even to validate. The reader finds
    # the next quote when the outer loop requests the same paper again.
    assert reader.history_sizes == [0, 0]
    assert reader.prompts[0] == reader.prompts[1]
    assert result.success and result.summary_text == full_quote
    assert result.attempts == len(reader.prompts) == 2
    assert validation_decisions(events) == [True]


@pytest.mark.parametrize("expanded", [True, False], ids=["accepted", "exhausted"])
def test_engine_refines_oversize_paper_with_bounded_requests(
    tmp_path, monkeypatch, mock_config, caplog, expanded
):
    # A title-matching draft with no quotations scores 0.30 at the default
    # minimum, so it needs ordinary revision, not low-score regeneration.
    lead = (
        "> Library indexing preserves citation keys when analysts import records from multiple "
        "repositories. The study follows each identifier through export, deletion of the working "
        "copy, and restoration into a separate catalog so that changes can be traced to their source."
    )
    assert len(lead.split()) == 40
    rows = "".join(f"Catalog row {i:04d} retained its original identifier.\n" for i in range(900))
    evidence = (
        "## Key Claims and Hypotheses\n* Citation keys survive export.\n"
        "## Software Frameworks and Libraries\n* NumPy\n"
    )
    start = "Category: translation_tool\n" + evidence + rows[:6000] + "\n" + lead + "\n"
    middle = (
        "> Across 120 participants, curators checked the title, author list and date of every "
        "publication against the original deposit. A second group reviewed discrepancies without "
        "seeing the proposed identifiers. Each group received its own copy of the catalog and "
        "logged changes to a separate file. In 98% of comparisons the names agreed exactly. "
        "Differences in punctuation accounted for the remaining cases. Repeating the exercise "
        "with entries sorted by publication year yielded the same mapping, even when several "
        "items had identical surnames and dates."
    ) if expanded else ""
    end = (
        "> Restoring the complete collection took 31 seconds on a local drive. The exported "
        "bibliography contained one entry per publication, including two separate editions of a "
        "single textbook. A comparison of the saved index with the restored copy showed that "
        "every identifier still pointed to the intended title. Reviewers also inspected a sample "
        "of annotated references and found no broken links. The experiment covered local files "
        "only. Future work could test the behavior of simultaneous edits made on separate hosts "
        "while a shared catalog is temporarily unavailable."
    ) if expanded else "> All keys survived three checks."
    body = start + rows[:20000 - len(start)] + "\n" + evidence + middle + "\n"
    tail = "\n" + evidence + end
    text = body + rows[:40000 - len(body) - len(tail)] + tail

    result, events, reader = summarize_cached_paper(
        tmp_path, monkeypatch, mock_config, caplog, text, "Library indexing",
        max_tokens=6000, chunk_size=8000, min_words=200,
    )

    assert result.input_chars == len(text) == 40000
    assert len(text[:30000]) // 4 > reader.context.max_tokens
    chunks, = [e.metadata for e in events if e.stage == "chunking" and e.status == "completed"]
    assert chunks["total_chunks"] == 6
    assert "=== Chunk 1 Summary ===" in reader.prompts[6]
    revisions = reader.prompts[7:]  # Six chunk requests and one synthesis.
    assert len(revisions) == (1 if expanded else 2)
    assert "Issues to fix:" in revisions[0]
    if not expanded:
        assert "Fix these issues" in revisions[1]
    assert reader.history_sizes == [0] * len(reader.prompts)
    assert [(o.temperature, o.max_tokens) for o in reader.options[7:]] == [(0.35, 2500)] * len(revisions)
    for prompt in revisions:
        assert len(prompt) // 4 <= 4800
        assert "Too short:" in prompt and lead in prompt and end in prompt
        assert "[... omitted ...]" in prompt
        # Only the original PDF contains this validator-sensitive phrase
        # outside the draft. Validating against excerpts would flag hallucination.
        assert prompt.count("import records") == 1
    scores = [e.metadata["score"] for e in events if e.stage == "validation" and e.status == "completed"]
    assert scores == pytest.approx([0.3, 0.8] if expanded else [0.3, 0.3, 0.3])
    assert validation_decisions(events) == ([False, True] if expanded else [False, False, False])
    assert result.attempts == len(scores) == 1 + len(revisions)
    assert result.success is expanded
    assert result.summary_text == "\n".join(filter(None, [lead, middle, end]))
    assert reader.extractions == 6  # Claims and tools each use three 15,000-character chunks.
    assert reader.classifications == 1
    assert result.classification.category == "translation_tool"
    if expanded:
        assert result.error is None and result.output_words >= 200
    else:
        assert result.error.startswith("Validation failed after 3 attempts")
        assert result.validation_errors == [f"Too short: {result.output_words} words (minimum 200)"]


@pytest.mark.parametrize("repetitions, decisions", [(1, [True]), (3, [False, True])])
def test_engine_accepts_chunked_paper_and_extracts_late_evidence(
    tmp_path, monkeypatch, mock_config, caplog, repetitions, decisions
):
    clause = (
        "Library indexing preserves each original citation key when the collection "
        "is exported and reopened from a separate file"
    )

    # Independent excerpts contain different claims and tools. The last two
    # lists are in the gap between the introduction and the conclusion.
    def rows(start):
        return "".join(
            f"Record {i:04d} retained its original library identifier.\n"
            for i in range(start, start + 200)
        )

    text = (
        "Category: translation_tool\nAbstract\n> " + ", ".join([clause] * repetitions)
        + "\nIntroduction\n## Key Claims and Hypotheses\n* Citation keys remain stable.\n"
        "## Software Frameworks and Libraries\n* NumPy\nMethods\n" + rows(0)
        + "## Key Claims and Hypotheses\n* Each record carries its own creation date.\n"
        "## Software Frameworks and Libraries\n* NumPy\n" + rows(200)
        + "Results\n## Key Claims and Hypotheses\n* All 600 exported keys matched.\n"
        "## Software Frameworks and Libraries\n* SciPy\n" + rows(400)
        + "Conclusion\nReopening the library preserves its original index."
    )

    result, events, reader = summarize_cached_paper(
        tmp_path, monkeypatch, mock_config, caplog, text, "Library indexing"
    )

    assert result.success and result.error is None and result.attempts == len(decisions)
    assert result.summary_text == "> " + clause
    assert validation_decisions(events) == decisions
    assert len(text) // 4 > reader.context.max_tokens * 0.8
    completed = [event for event in events if event.status == "completed"]
    chunks = [e.metadata["total_chunks"] for e in completed if e.stage == "chunking"]
    assert chunks == [3] * len(decisions)
    # Three independent chunks plus the combined summary on each attempt.
    assert reader.history_sizes == [0] * (4 * len(decisions))
    expected = [(0.3, 2000)] * 4
    if repetitions > 1:
        expected += [(0.1, 3000)] * 4
    assert [(o.temperature, o.max_tokens) for o in reader.options] == expected
    claims, = [e.metadata for e in completed if e.stage == "claims_extraction"]
    assert claims["successful_chunks"] == claims["total_chunks"] == 3
    assert "All 600 exported keys matched" in result.claims_quotes_text
    methods, = [e.metadata for e in completed if e.stage == "methods_analysis"]
    assert methods["chunks_processed"] == methods["total_chunks"] == 3
    assert methods["words"] == len(result.methods_tools_text.split())
    assert result.methods_tools_text.count("NumPy") == 1
    assert "SciPy" in result.methods_tools_text
    assert result.classification.category == "translation_tool"


def test_engine_preserves_hard_failure_for_review(tmp_path, monkeypatch, mock_config, caplog):
    text = (
        "Library indexing preserves original keys when the collection is exported and reopened. "
        "Timestamps remain stable across repeated exports.\n\n"
        "The bibliography and the index assign the same key to each record."
    )
    result, events, _ = summarize_cached_paper(
        tmp_path, monkeypatch, mock_config, caplog, text, "Quantum optics"
    )

    assert not result.success and result.error.startswith("Hard failure: Title mismatch")
    assert result.summary_text == text
    assert result.attempts == 2 and validation_decisions(events) == [False, False]
    assert result.claims_quotes_text is None and result.methods_tools_text is None
    assert not any(e.stage in {"claims_extraction", "methods_analysis"} for e in events)

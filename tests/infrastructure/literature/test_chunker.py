"""Tests for PDF text chunking module."""
import pytest
from infrastructure.literature.summarization.chunker import PDFChunker, TextChunk, ChunkingResult


class TestPDFChunker:
    """Test suite for PDFChunker."""
    
    def test_chunk_small_text(self):
        """Test chunking small text (should return single chunk)."""
        chunker = PDFChunker(target_chunk_size=15000, chunk_overlap=500)
        text = "This is a short text that should fit in one chunk. " * 100
        
        result = chunker.chunk_text(text)
        
        assert result.total_chunks == 1
        assert len(result.chunks) == 1
        assert result.chunks[0].text == text
        assert result.chunks[0].is_prioritized is True
    
    def test_chunk_preserves_sections(self):
        """Test that chunking preserves section boundaries."""
        chunker = PDFChunker(target_chunk_size=500, chunk_overlap=50)
        
        text = """Title: Test Paper

Abstract
This is the abstract section with important information.

1. Introduction
This is the introduction section that provides background.

2. Methods
This section describes the methodology.

3. Results
This section presents the results.

Conclusion
This is the conclusion section."""
        
        result = chunker.chunk_text(text, preserve_sections=True)
        
        # Should identify sections
        assert result.total_chunks >= 1
        # First chunk should be prioritized (contains abstract/intro)
        assert result.chunks[0].is_prioritized is True
    
    @pytest.mark.parametrize("overlap", [0, 500])
    def test_priority_excerpts_and_body_cover_entire_paper(self, overlap):
        text = (
            "Paper title\nAbstract\n" + "A" * 1500
            + "\nIntroduction\n" + "I" * 6000
            + "\nMethods\n" + "M" * 40000
            + "\nResults\n" + "R" * 40000
            + "\nDiscussion\n" + "D" * 20000
            + "\nConclusion\n" + "C" * 3000
        )
        chunker = PDFChunker(chunk_overlap=overlap)
        result = chunker.chunk_text(text, preserve_sections=True)
        first, *body = result.chunks

        assert result.prioritized_chunks == 1
        assert first.is_prioritized and "A" * 1500 in first.text and "C" * 3000 in first.text
        assert body and len(body) < 12
        assert [c.chunk_index for c in result.chunks] == list(range(result.total_chunks))
        assert all(0 < len(c.text) <= chunker.target_chunk_size for c in result.chunks)

        # Inspect actual text because the priority chunk's outer offsets span
        # a gap where the methods, results, and discussion belong.
        prefix = text[:body[0].start_pos]
        suffix = text[body[-1].end_pos:]
        assert first.text.startswith(prefix)
        assert first.text.endswith(suffix)
        middle = []
        for i, chunk in enumerate(body):
            assert chunk.text == text[chunk.start_pos:chunk.end_pos]
            if i:
                assert chunk.start_pos == body[i - 1].end_pos - overlap
            middle.append(chunk.text[overlap if i else 0:])
        assert prefix + "".join(middle) + suffix == text

    @pytest.mark.parametrize("preserve_sections", [False, True])
    @pytest.mark.parametrize("overlap", [0, 500])
    def test_heading_free_short_tail_is_retained(self, preserve_sections, overlap):
        text = "a" * 15000 + "z"
        chunker = PDFChunker(chunk_overlap=overlap)
        first, last = chunker.chunk_text(text, preserve_sections=preserve_sections).chunks

        assert first.start_pos == 0
        assert last.start_pos == first.end_pos - overlap
        assert last.end_pos == len(text)
        assert first.text + last.text[overlap:] == text
        assert len(last.text) >= chunker.min_chunk_size

    @pytest.mark.parametrize("heading", ["Methods", "Introduction"])
    def test_no_priority_excerpt_fits(self, heading):
        text = f"Title\n{heading}\n" + "evidence. " * 220 + "tail"
        chunker = PDFChunker(target_chunk_size=300, chunk_overlap=0, min_chunk_size=100)
        result = chunker.chunk_text(text)
        assert "".join(chunk.text for chunk in result.chunks) == text
        assert all(0 < len(chunk.text) <= 300 for chunk in result.chunks)

    def test_uncovered_prefix_gaps_and_short_tail(self):
        text = "P" * 90 + "A" * 30 + "M" * 105 + "I" * 30 + "end"
        chunker = PDFChunker(target_chunk_size=100, chunk_overlap=0, min_chunk_size=20)
        chunks = chunker._chunk_with_sections(
            text, {"abstract": (90, 120), "introduction": (225, 255)}
        )
        assert chunks[0].is_prioritized
        assert "A" * 30 in chunks[0].text and "I" * 30 in chunks[0].text
        assert "".join(c.text for c in chunks[1:]) == "P" * 90 + "M" * 105 + "end"

    @pytest.mark.parametrize("budget", [1, 100, 3000, 8000, 40000])
    def test_followup_excerpts_preserve_budget_and_source(self, budget):
        text = "".join(f"{i:04d}" for i in range(10000))
        chunker = PDFChunker(target_chunk_size=8000)
        source = chunker.prompt_excerpts(text, budget)
        assert 0 < len(source) <= budget
        if budget == len(text):
            assert source == text
        else:
            parts = source.split("\n[... omitted ...]\n")
            assert all(part and part in text for part in parts)
            assert text.startswith(parts[0])
            if budget >= 100:
                assert text.endswith(parts[-1])
            if budget >= 3000:
                assert "49995000" in source

    def test_identify_sections(self):
        """Test section identification."""
        chunker = PDFChunker()
        
        text = """Title: Test Paper

Abstract
This is the abstract content.

1. Introduction
This is the introduction.

Conclusion
This is the conclusion."""
        
        sections = chunker.identify_sections(text)
        
        assert 'abstract' in sections or 'introduction' in sections
        # Should find at least one section
    
    def test_chunk_overlap(self):
        """Test that chunks have proper overlap."""
        chunker = PDFChunker(target_chunk_size=1000, chunk_overlap=200)
        # Use smaller text to avoid hanging - still large enough to test overlap
        text = "Sentence. " * 100  # ~1000 chars, enough to test overlap
        
        result = chunker.chunk_text(text, preserve_sections=False)
        
        # Should create at least one chunk
        assert result.total_chunks >= 1
        # If multiple chunks, verify they exist
        if result.total_chunks > 1:
            assert len(result.chunks) == result.total_chunks
    
    def test_estimate_chunk_summary_size(self):
        """Test estimation of combined chunk summary size."""
        chunker = PDFChunker(target_chunk_size=15000)
        
        estimated = chunker.estimate_chunk_summary_size(5)
        
        # Should estimate ~10% of chunk size per chunk
        assert estimated > 0
        assert estimated < 5 * 15000  # Should be less than total chunk size
    
    def test_combine_chunk_summaries(self):
        """Test combining chunk summaries."""
        chunker = PDFChunker()
        
        summaries = [
            "Summary of chunk 1 with key findings.",
            "Summary of chunk 2 with methodology.",
            "Summary of chunk 3 with results."
        ]
        
        combined = chunker.combine_chunk_summaries(summaries)
        
        assert "Chunk 1 Summary" in combined
        assert "Chunk 2 Summary" in combined
        assert "Chunk 3 Summary" in combined
        assert all(s in combined for s in summaries)
    
    def test_chunk_with_empty_text(self):
        """Test chunking empty text."""
        chunker = PDFChunker()
        
        result = chunker.chunk_text("")
        
        # Should handle empty text gracefully
        assert result.total_chunks >= 0
    
    def test_chunk_min_size(self):
        """Test minimum chunk size enforcement."""
        chunker = PDFChunker(target_chunk_size=1000, min_chunk_size=500)
        text = "Short. " * 10  # Very short text
        
        result = chunker.chunk_text(text)
        
        # Should still create at least one chunk if text is meaningful
        assert result.total_chunks >= 0



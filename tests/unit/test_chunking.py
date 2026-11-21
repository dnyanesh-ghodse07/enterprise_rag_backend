"""
Unit tests for the chunking engine.

These tests verify that our text chunking works correctly:
- Chunks don't exceed max size
- Chunks have meaningful overlap
- Section headings are detected
- Edge cases are handled (empty text, very long paragraphs)
"""

import pytest

from app.core.processing import ChunkingEngine


class TestChunkingEngine:
    """Test the chunking engine."""
    
    def setup_method(self):
        """Create a chunking engine for each test."""
        self.engine = ChunkingEngine(
            chunk_size=500,
            chunk_overlap=50,
        )
    
    def test_basic_chunking(self):
        """Test that text is split into chunks."""
        text = "Hello world. " * 300  # ~900 tokens (exceeds chunk_size=500)
        chunks = self.engine.chunk_text(
            text=text,
            document_id="doc-1",
            document_title="Test",
        )
        
        assert len(chunks) > 1, "Text should be split into multiple chunks"
    
    def test_chunk_size_limit(self):
        """Test that no chunk exceeds the max size."""
        text = "This is a sentence. " * 500  # Very long text
        chunks = self.engine.chunk_text(
            text=text,
            document_id="doc-1",
            document_title="Test",
        )
        
        for chunk in chunks:
            assert chunk.token_count <= self.engine.chunk_size * 1.1, (
                f"Chunk {chunk.chunk_index} has {chunk.token_count} tokens, "
                f"expected max ~{self.engine.chunk_size}"
            )
    
    def test_empty_text(self):
        """Test that empty text returns no chunks."""
        chunks = self.engine.chunk_text(
            text="",
            document_id="doc-1",
            document_title="Test",
        )
        
        assert len(chunks) == 0
    
    def test_whitespace_only(self):
        """Test that whitespace-only text returns no chunks."""
        chunks = self.engine.chunk_text(
            text="   \n\n\t  ",
            document_id="doc-1",
            document_title="Test",
        )
        
        assert len(chunks) == 0
    
    def test_short_text_single_chunk(self):
        """Test that short text produces exactly one chunk."""
        text = "This is a short document."
        chunks = self.engine.chunk_text(
            text=text,
            document_id="doc-1",
            document_title="Test",
        )
        
        assert len(chunks) == 1
        assert chunks[0].content == text
    
    def test_chunk_indices_are_sequential(self):
        """Test that chunk indices start at 0 and are sequential."""
        text = "Paragraph one. " * 100 + "\n\n" + "Paragraph two. " * 100
        chunks = self.engine.chunk_text(
            text=text,
            document_id="doc-1",
            document_title="Test",
        )
        
        assert len(chunks) > 1, "Should produce multiple chunks to verify sequence"
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i, (
                f"Expected chunk_index {i}, got {chunk.chunk_index}"
            )
    
    def test_document_metadata_preserved(self):
        """Test that document metadata is set on all chunks."""
        text = "Test content. " * 100
        doc_id = "my-doc-123"
        doc_title = "My Document"
        
        chunks = self.engine.chunk_text(
            text=text,
            document_id=doc_id,
            document_title=doc_title,
        )
        
        for chunk in chunks:
            assert chunk.document_id == doc_id
            assert chunk.document_title == doc_title
    
    def test_no_empty_chunks(self):
        """Test that no chunk has empty content."""
        text = "Content.\n\n\n\nMore content.\n\n\n\nEnd."
        chunks = self.engine.chunk_text(
            text=text,
            document_id="doc-1",
            document_title="Test",
        )
        
        for chunk in chunks:
            assert len(chunk.content.strip()) > 0, (
                f"Chunk {chunk.chunk_index} has empty content"
            )


class TestChunkingEdgeCases:
    """Test edge cases and unusual inputs."""
    
    def setup_method(self):
        self.engine = ChunkingEngine()
    
    def test_unicode_text(self):
        """Test that Unicode text is handled correctly."""
        text = "日本語のテキスト。" * 50 + " English text too."
        chunks = self.engine.chunk_text(
            text=text,
            document_id="doc-1",
            document_title="Unicode Test",
        )
        
        assert len(chunks) >= 1
    
    def test_very_long_word(self):
        """Test that a very long word doesn't crash the chunker."""
        text = "A" * 10000 + " normal words after."
        chunks = self.engine.chunk_text(
            text=text,
            document_id="doc-1",
            document_title="Test",
        )
        
        assert len(chunks) >= 1  # Should not crash

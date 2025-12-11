"""
Tests for Pydantic data models.

This module tests the validation, serialization, and behavior
of all data models used in the RAG system.
"""

import pytest
from datetime import datetime, date
from uuid import uuid4, UUID
from pydantic import ValidationError

from src.models import (
    Document, Chunk, SearchFilters, SearchResult, 
    Citation, RAGResponse
)


class TestDocument:
    """Test Document model validation and behavior."""
    
    def test_document_creation_minimal(self):
        """Test creating a document with minimal required fields."""
        doc = Document(
            title="Test Document",
            content="This is test content."
        )
        
        assert doc.title == "Test Document"
        assert doc.content == "This is test content."
        assert isinstance(doc.id, UUID)
        assert doc.word_count == 0
        assert doc.authors == []
        assert doc.metadata == {}
    
    def test_document_creation_full(self):
        """Test creating a document with all fields."""
        doc_id = uuid4()
        pub_date = date(2023, 1, 15)
        
        doc = Document(
            id=doc_id,
            title="CKD Management Guidelines",
            content="Comprehensive guidelines for chronic kidney disease management.",
            publication_date=pub_date,
            specialty="nephrology",
            evidence_level="systematic_review",
            source_url="https://example.com/ckd-guidelines",
            authors=["Dr. Smith", "Dr. Johnson"],
            journal="Nephrology Today",
            doi="10.1000/example.doi",
            word_count=1500,
            metadata={"impact_factor": 4.2}
        )
        
        assert doc.id == doc_id
        assert doc.publication_date == pub_date
        assert doc.specialty == "nephrology"
        assert doc.evidence_level == "systematic_review"
        assert len(doc.authors) == 2
        assert doc.metadata["impact_factor"] == 4.2
    
    def test_document_specialty_validation(self):
        """Test specialty validation."""
        # Valid specialty
        doc = Document(title="Test", content="Content", specialty="nephrology")
        assert doc.specialty == "nephrology"
        
        # Invalid specialty should raise ValidationError
        with pytest.raises(ValidationError):
            Document(title="Test", content="Content", specialty="invalid_specialty")
    
    def test_document_evidence_level_validation(self):
        """Test evidence level validation."""
        # Valid evidence level
        doc = Document(title="Test", content="Content", evidence_level="RCT")
        assert doc.evidence_level == "RCT"
        
        # Invalid evidence level should raise ValidationError
        with pytest.raises(ValidationError):
            Document(title="Test", content="Content", evidence_level="invalid_level")
    
    def test_document_word_count_validation(self):
        """Test word count validation."""
        # Valid word count
        doc = Document(title="Test", content="Content", word_count=100)
        assert doc.word_count == 100
        
        # Negative word count should raise ValidationError
        with pytest.raises(ValidationError):
            Document(title="Test", content="Content", word_count=-1)


class TestChunk:
    """Test Chunk model validation and behavior."""
    
    def test_chunk_creation(self):
        """Test creating a chunk with required fields."""
        doc_id = uuid4()
        chunk = Chunk(
            document_id=doc_id,
            content="This is a chunk of text.",
            chunk_index=0,
            token_count=50
        )
        
        assert chunk.document_id == doc_id
        assert chunk.content == "This is a chunk of text."
        assert chunk.chunk_index == 0
        assert chunk.token_count == 50
        assert isinstance(chunk.id, UUID)
    
    def test_chunk_with_embedding(self):
        """Test creating a chunk with embedding."""
        doc_id = uuid4()
        embedding = [0.1] * 1536  # OpenAI ada-002 dimension
        
        chunk = Chunk(
            document_id=doc_id,
            content="Text with embedding",
            chunk_index=1,
            token_count=25,
            embedding=embedding
        )
        
        assert len(chunk.embedding) == 1536
        assert chunk.embedding[0] == 0.1
    
    def test_chunk_index_validation(self):
        """Test chunk index validation."""
        doc_id = uuid4()
        
        # Valid chunk index
        chunk = Chunk(document_id=doc_id, content="Test", chunk_index=0, token_count=10)
        assert chunk.chunk_index == 0
        
        # Negative chunk index should raise ValidationError
        with pytest.raises(ValidationError):
            Chunk(document_id=doc_id, content="Test", chunk_index=-1, token_count=10)
    
    def test_token_count_validation(self):
        """Test token count validation."""
        doc_id = uuid4()
        
        # Valid token count
        chunk = Chunk(document_id=doc_id, content="Test", chunk_index=0, token_count=10)
        assert chunk.token_count == 10
        
        # Zero or negative token count should raise ValidationError
        with pytest.raises(ValidationError):
            Chunk(document_id=doc_id, content="Test", chunk_index=0, token_count=0)
        
        with pytest.raises(ValidationError):
            Chunk(document_id=doc_id, content="Test", chunk_index=0, token_count=-5)
    
    def test_embedding_dimension_validation(self):
        """Test embedding dimension validation."""
        doc_id = uuid4()
        
        # Wrong embedding dimension should raise ValidationError
        with pytest.raises(ValidationError):
            Chunk(
                document_id=doc_id,
                content="Test",
                chunk_index=0,
                token_count=10,
                embedding=[0.1] * 512  # Wrong dimension
            )


class TestSearchFilters:
    """Test SearchFilters model validation and behavior."""
    
    def test_search_filters_defaults(self):
        """Test default values for search filters."""
        filters = SearchFilters()
        
        assert filters.specialty is None
        assert filters.evidence_level is None
        assert filters.date_from is None
        assert filters.date_to is None
        assert filters.max_results == 5
    
    def test_search_filters_with_values(self):
        """Test search filters with specific values."""
        filters = SearchFilters(
            specialty="nephrology",
            evidence_level="RCT",
            date_from=date(2020, 1, 1),
            date_to=date(2023, 12, 31),
            max_results=10
        )
        
        assert filters.specialty == "nephrology"
        assert filters.evidence_level == "RCT"
        assert filters.date_from == date(2020, 1, 1)
        assert filters.date_to == date(2023, 12, 31)
        assert filters.max_results == 10
    
    def test_max_results_validation(self):
        """Test max_results validation."""
        # Valid max_results
        filters = SearchFilters(max_results=10)
        assert filters.max_results == 10
        
        # Zero or negative max_results should raise ValidationError
        with pytest.raises(ValidationError):
            SearchFilters(max_results=0)
        
        with pytest.raises(ValidationError):
            SearchFilters(max_results=-1)
        
        # Too large max_results should raise ValidationError
        with pytest.raises(ValidationError):
            SearchFilters(max_results=100)
    
    def test_date_range_validation(self):
        """Test date range validation."""
        # Valid date range
        filters = SearchFilters(
            date_from=date(2020, 1, 1),
            date_to=date(2023, 12, 31)
        )
        assert filters.date_from < filters.date_to
        
        # Invalid date range should raise ValidationError
        with pytest.raises(ValidationError):
            SearchFilters(
                date_from=date(2023, 12, 31),
                date_to=date(2020, 1, 1)
            )


class TestSearchResult:
    """Test SearchResult model validation and behavior."""
    
    def test_search_result_creation(self):
        """Test creating a search result."""
        chunk_id = uuid4()
        doc_id = uuid4()
        
        result = SearchResult(
            chunk_id=chunk_id,
            document_id=doc_id,
            content="Retrieved chunk content",
            chunk_index=0,
            document_title="Source Document",
            similarity_score=0.85,
            bm25_score=2.5,
            combined_score=0.92
        )
        
        assert result.chunk_id == chunk_id
        assert result.document_id == doc_id
        assert result.similarity_score == 0.85
        assert result.bm25_score == 2.5
        assert result.combined_score == 0.92
    
    def test_score_validation(self):
        """Test score validation."""
        chunk_id = uuid4()
        doc_id = uuid4()
        
        # Valid similarity score
        result = SearchResult(
            chunk_id=chunk_id,
            document_id=doc_id,
            content="Test",
            chunk_index=0,
            document_title="Test",
            similarity_score=0.5
        )
        assert result.similarity_score == 0.5
        
        # Invalid similarity score should raise ValidationError
        with pytest.raises(ValidationError):
            SearchResult(
                chunk_id=chunk_id,
                document_id=doc_id,
                content="Test",
                chunk_index=0,
                document_title="Test",
                similarity_score=1.5  # > 1
            )
        
        # Negative BM25 score should raise ValidationError
        with pytest.raises(ValidationError):
            SearchResult(
                chunk_id=chunk_id,
                document_id=doc_id,
                content="Test",
                chunk_index=0,
                document_title="Test",
                bm25_score=-1.0
            )


class TestCitation:
    """Test Citation model validation and behavior."""
    
    def test_citation_creation(self):
        """Test creating a citation."""
        doc_id = uuid4()
        
        citation = Citation(
            document_id=doc_id,
            title="Important Research Paper",
            authors=["Dr. Smith", "Dr. Johnson"],
            journal="Medical Journal",
            publication_date=date(2023, 6, 15),
            doi="10.1000/example.doi",
            relevance_score=0.9
        )
        
        assert citation.document_id == doc_id
        assert citation.title == "Important Research Paper"
        assert len(citation.authors) == 2
        assert citation.relevance_score == 0.9


class TestRAGResponse:
    """Test RAGResponse model validation and behavior."""
    
    def test_rag_response_creation(self):
        """Test creating a RAG response."""
        response = RAGResponse(
            query="What is CKD?",
            answer="Chronic kidney disease is...",
            retrieval_time_ms=150.0,
            generation_time_ms=300.0,
            total_time_ms=450.0
        )
        
        assert response.query == "What is CKD?"
        assert response.answer == "Chronic kidney disease is..."
        assert response.retrieval_time_ms == 150.0
        assert response.generation_time_ms == 300.0
        assert response.total_time_ms == 450.0
    
    def test_timing_validation(self):
        """Test timing validation."""
        # Valid timing
        response = RAGResponse(
            query="Test",
            answer="Answer",
            retrieval_time_ms=100.0,
            generation_time_ms=200.0,
            total_time_ms=300.0
        )
        assert response.total_time_ms >= (response.retrieval_time_ms + response.generation_time_ms)
        
        # Negative timing should raise ValidationError
        with pytest.raises(ValidationError):
            RAGResponse(
                query="Test",
                answer="Answer",
                retrieval_time_ms=-10.0,
                generation_time_ms=200.0,
                total_time_ms=300.0
            )
        
        # Inconsistent total time should raise ValidationError
        with pytest.raises(ValidationError):
            RAGResponse(
                query="Test",
                answer="Answer",
                retrieval_time_ms=200.0,
                generation_time_ms=300.0,
                total_time_ms=100.0  # Less than sum of components
            )
    
    def test_context_token_count_validation(self):
        """Test context token count validation."""
        # Valid token count
        response = RAGResponse(
            query="Test",
            answer="Answer",
            retrieval_time_ms=100.0,
            generation_time_ms=200.0,
            total_time_ms=300.0,
            context_token_count=1000
        )
        assert response.context_token_count == 1000
        
        # Negative token count should raise ValidationError
        with pytest.raises(ValidationError):
            RAGResponse(
                query="Test",
                answer="Answer",
                retrieval_time_ms=100.0,
                generation_time_ms=200.0,
                total_time_ms=300.0,
                context_token_count=-100
            )


def test_model_serialization():
    """Test that models can be serialized to JSON."""
    doc = Document(title="Test", content="Content")
    doc_dict = doc.model_dump()
    
    assert doc_dict['title'] == "Test"
    assert doc_dict['content'] == "Content"
    assert 'id' in doc_dict
    
    # Test JSON serialization
    doc_json = doc.model_dump_json()
    assert isinstance(doc_json, str)
    assert "Test" in doc_json


def test_model_deserialization():
    """Test that models can be created from dictionaries."""
    doc_data = {
        'title': 'Test Document',
        'content': 'Test content',
        'specialty': 'nephrology',
        'word_count': 100
    }
    
    doc = Document(**doc_data)
    assert doc.title == 'Test Document'
    assert doc.specialty == 'nephrology'
    assert doc.word_count == 100
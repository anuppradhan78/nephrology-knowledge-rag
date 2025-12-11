"""
Pydantic data models for the Nephrology Knowledge RAG system.

This module defines the core data structures used throughout the RAG pipeline,
including documents, chunks, search filters, results, and responses.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, field_validator, ConfigDict
from datetime import datetime, date, timezone
from uuid import UUID, uuid4


class Document(BaseModel):
    """
    Represents a medical document in the knowledge base.
    
    This model corresponds to the documents table in PostgreSQL and contains
    the full text and metadata for nephrology literature.
    """
    id: UUID = Field(default_factory=uuid4, description="Unique document identifier")
    title: str = Field(..., description="Document title")
    content: str = Field(..., description="Full document content")
    publication_date: Optional[date] = Field(None, description="Date of publication")
    specialty: Optional[str] = Field(None, description="Medical specialty (nephrology, dialysis, CKD, transplant)")
    evidence_level: Optional[str] = Field(None, description="Evidence level (systematic_review, RCT, cohort_study, case_report)")
    source_url: Optional[str] = Field(None, description="URL to original source")
    authors: List[str] = Field(default_factory=list, description="List of authors")
    journal: Optional[str] = Field(None, description="Journal name")
    doi: Optional[str] = Field(None, description="Digital Object Identifier")
    word_count: int = Field(default=0, description="Word count of the document")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Creation timestamp")
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Last update timestamp")

    @field_validator('specialty')
    @classmethod
    def validate_specialty(cls, v):
        """Validate specialty values."""
        if v is not None:
            allowed_specialties = {'nephrology', 'dialysis', 'CKD', 'transplant'}
            if v not in allowed_specialties:
                raise ValueError(f'Specialty must be one of: {allowed_specialties}')
        return v

    @field_validator('evidence_level')
    @classmethod
    def validate_evidence_level(cls, v):
        """Validate evidence level values."""
        if v is not None:
            allowed_levels = {'systematic_review', 'RCT', 'cohort_study', 'case_report', 'expert_opinion'}
            if v not in allowed_levels:
                raise ValueError(f'Evidence level must be one of: {allowed_levels}')
        return v

    @field_validator('word_count')
    @classmethod
    def validate_word_count(cls, v):
        """Ensure word count is non-negative."""
        if v < 0:
            raise ValueError('Word count must be non-negative')
        return v

    model_config = ConfigDict()


class Chunk(BaseModel):
    """
    Represents a text chunk derived from a parent document.
    
    Chunks are smaller segments used for embedding and retrieval,
    while maintaining references to their parent documents.
    """
    id: UUID = Field(default_factory=uuid4, description="Unique chunk identifier")
    document_id: UUID = Field(..., description="Reference to parent document")
    content: str = Field(..., description="Chunk text content")
    chunk_index: int = Field(..., description="Position within parent document")
    token_count: int = Field(..., description="Number of tokens in chunk")
    embedding: Optional[List[float]] = Field(None, description="Vector embedding")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Creation timestamp")

    @field_validator('chunk_index')
    @classmethod
    def validate_chunk_index(cls, v):
        """Ensure chunk index is non-negative."""
        if v < 0:
            raise ValueError('Chunk index must be non-negative')
        return v

    @field_validator('token_count')
    @classmethod
    def validate_token_count(cls, v):
        """Ensure token count is positive."""
        if v <= 0:
            raise ValueError('Token count must be positive')
        return v

    @field_validator('embedding')
    @classmethod
    def validate_embedding(cls, v):
        """Validate embedding dimensions if provided."""
        if v is not None:
            if len(v) != 1536:  # OpenAI ada-002 dimension
                raise ValueError('Embedding must have 1536 dimensions for OpenAI ada-002')
        return v

    model_config = ConfigDict()


class SearchFilters(BaseModel):
    """
    Filters for constraining search results by metadata.
    
    These filters are applied before vector search to reduce
    the search space and improve relevance.
    """
    specialty: Optional[str] = Field(None, description="Filter by medical specialty")
    evidence_level: Optional[str] = Field(None, description="Filter by evidence level")
    date_from: Optional[date] = Field(None, description="Filter by publication date (from)")
    date_to: Optional[date] = Field(None, description="Filter by publication date (to)")
    max_results: int = Field(default=5, description="Maximum number of results to return")

    @field_validator('specialty')
    @classmethod
    def validate_specialty(cls, v):
        """Validate specialty values."""
        if v is not None:
            allowed_specialties = {'nephrology', 'dialysis', 'CKD', 'transplant'}
            if v not in allowed_specialties:
                raise ValueError(f'Specialty must be one of: {allowed_specialties}')
        return v

    @field_validator('evidence_level')
    @classmethod
    def validate_evidence_level(cls, v):
        """Validate evidence level values."""
        if v is not None:
            allowed_levels = {'systematic_review', 'RCT', 'cohort_study', 'case_report', 'expert_opinion'}
            if v not in allowed_levels:
                raise ValueError(f'Evidence level must be one of: {allowed_levels}')
        return v

    @field_validator('max_results')
    @classmethod
    def validate_max_results(cls, v):
        """Ensure max_results is positive and reasonable."""
        if v <= 0:
            raise ValueError('max_results must be positive')
        if v > 50:
            raise ValueError('max_results cannot exceed 50')
        return v

    @field_validator('date_to')
    @classmethod
    def validate_date_range(cls, v, info):
        """Ensure date_to is after date_from if both are provided."""
        if v is not None and info.data.get('date_from') is not None:
            if v < info.data['date_from']:
                raise ValueError('date_to must be after date_from')
        return v

    model_config = ConfigDict()


class SearchResult(BaseModel):
    """
    Represents a single search result with scores and metadata.
    
    Contains the retrieved chunk information along with various
    relevance scores from different search methods.
    """
    chunk_id: UUID = Field(..., description="Unique chunk identifier")
    document_id: UUID = Field(..., description="Parent document identifier")
    content: str = Field(..., description="Chunk content")
    chunk_index: int = Field(..., description="Position within parent document")
    
    # Scores from different search methods
    similarity_score: Optional[float] = Field(None, description="Vector similarity score (0-1)")
    bm25_score: Optional[float] = Field(None, description="BM25 relevance score")
    combined_score: Optional[float] = Field(None, description="Combined RRF score")
    
    # Document metadata
    document_title: str = Field(..., description="Title of parent document")
    publication_date: Optional[date] = Field(None, description="Publication date")
    specialty: Optional[str] = Field(None, description="Medical specialty")
    evidence_level: Optional[str] = Field(None, description="Evidence level")
    authors: List[str] = Field(default_factory=list, description="Document authors")
    journal: Optional[str] = Field(None, description="Journal name")
    
    # Additional metadata
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")

    @field_validator('similarity_score')
    @classmethod
    def validate_similarity_score(cls, v):
        """Ensure similarity score is between 0 and 1."""
        if v is not None and (v < 0 or v > 1):
            raise ValueError('Similarity score must be between 0 and 1')
        return v

    @field_validator('bm25_score')
    @classmethod
    def validate_bm25_score(cls, v):
        """Ensure BM25 score is non-negative."""
        if v is not None and v < 0:
            raise ValueError('BM25 score must be non-negative')
        return v

    @field_validator('combined_score')
    @classmethod
    def validate_combined_score(cls, v):
        """Ensure combined score is non-negative."""
        if v is not None and v < 0:
            raise ValueError('Combined score must be non-negative')
        return v

    model_config = ConfigDict()


class Citation(BaseModel):
    """
    Represents a citation to a source document.
    
    Used in RAG responses to provide proper attribution
    for generated answers.
    """
    document_id: UUID = Field(..., description="Document identifier")
    title: str = Field(..., description="Document title")
    authors: List[str] = Field(default_factory=list, description="Document authors")
    journal: Optional[str] = Field(None, description="Journal name")
    publication_date: Optional[date] = Field(None, description="Publication date")
    doi: Optional[str] = Field(None, description="Digital Object Identifier")
    source_url: Optional[str] = Field(None, description="URL to original source")
    relevance_score: Optional[float] = Field(None, description="Relevance score for this citation")

    model_config = ConfigDict()


class RAGResponse(BaseModel):
    """
    Complete response from the RAG system.
    
    Contains the generated answer, supporting evidence,
    and performance metrics for the query.
    """
    query: str = Field(..., description="Original user query")
    answer: str = Field(..., description="Generated answer")
    citations: List[Citation] = Field(default_factory=list, description="Source citations")
    retrieved_chunks: List[SearchResult] = Field(default_factory=list, description="Retrieved chunks")
    
    # Timing information
    retrieval_time_ms: float = Field(..., description="Time spent on retrieval (milliseconds)")
    generation_time_ms: float = Field(..., description="Time spent on generation (milliseconds)")
    total_time_ms: float = Field(..., description="Total processing time (milliseconds)")
    
    # Applied filters and metadata
    applied_filters: Optional[SearchFilters] = Field(None, description="Filters applied to search")
    context_token_count: int = Field(default=0, description="Number of tokens in assembled context")
    
    # Observability
    trace_url: Optional[str] = Field(None, description="LangSmith trace URL")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc), description="Response timestamp")

    @field_validator('retrieval_time_ms')
    @classmethod
    def validate_retrieval_time(cls, v):
        """Ensure retrieval time is non-negative."""
        if v < 0:
            raise ValueError('Retrieval time must be non-negative')
        return v

    @field_validator('generation_time_ms')
    @classmethod
    def validate_generation_time(cls, v):
        """Ensure generation time is non-negative."""
        if v < 0:
            raise ValueError('Generation time must be non-negative')
        return v

    @field_validator('total_time_ms')
    @classmethod
    def validate_total_time(cls, v, info):
        """Ensure total time is consistent with component times."""
        if v < 0:
            raise ValueError('Total time must be non-negative')
        
        # Check if total time is at least the sum of component times
        retrieval_time = info.data.get('retrieval_time_ms', 0)
        generation_time = info.data.get('generation_time_ms', 0)
        if v < (retrieval_time + generation_time):
            raise ValueError('Total time must be at least the sum of retrieval and generation times')
        return v

    @field_validator('context_token_count')
    @classmethod
    def validate_context_token_count(cls, v):
        """Ensure context token count is non-negative."""
        if v < 0:
            raise ValueError('Context token count must be non-negative')
        return v

    model_config = ConfigDict()


# Export all models for easy importing
__all__ = [
    'Document',
    'Chunk', 
    'SearchFilters',
    'SearchResult',
    'Citation',
    'RAGResponse'
]
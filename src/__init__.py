"""
Nephrology Knowledge RAG System

A proof-of-concept retrieval-augmented generation application demonstrating
advanced RAG patterns using PostgreSQL with PGVector, hybrid search,
parent-document retrieval, and metadata filtering.
"""

__version__ = "0.1.0"

# Import main classes for easy access
try:
    from .models import Document, Chunk, SearchFilters, SearchResult, Citation, RAGResponse
    from .pgvector_store import PGVectorStore
    from .document_processor import DocumentProcessor, ChunkingStrategy
    from .hybrid_search import HybridSearchEngine
    from .parent_document_retriever import ParentDocumentRetriever
except ImportError:
    # Fallback for direct execution
    from models import Document, Chunk, SearchFilters, SearchResult, Citation, RAGResponse
    from pgvector_store import PGVectorStore
    from document_processor import DocumentProcessor, ChunkingStrategy
    from hybrid_search import HybridSearchEngine
    from parent_document_retriever import ParentDocumentRetriever

__all__ = [
    'Document',
    'Chunk', 
    'SearchFilters',
    'SearchResult',
    'Citation',
    'RAGResponse',
    'PGVectorStore',
    'DocumentProcessor',
    'ChunkingStrategy',
    'HybridSearchEngine',
    'ParentDocumentRetriever'
]

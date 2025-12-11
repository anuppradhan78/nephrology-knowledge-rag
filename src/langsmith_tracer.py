"""
LangSmith Tracing Integration for the Nephrology Knowledge RAG system.

This module provides comprehensive tracing and observability for the RAG pipeline
using LangSmith, enabling detailed monitoring of retrieval and generation steps.
"""

import os
import logging
from typing import Dict, Any, List, Optional, Callable
from functools import wraps
import time
from datetime import datetime
import uuid

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not available, environment variables should be set manually

try:
    from langsmith import Client, traceable
    from langsmith.run_helpers import get_current_run_tree
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False
    # Create dummy decorators if LangSmith is not available
    def traceable(name: str = None, **kwargs):
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)
            return wrapper
        return decorator

try:
    from .models import SearchResult, SearchFilters, RAGResponse
except ImportError:
    from models import SearchResult, SearchFilters, RAGResponse

# Set up logging
logger = logging.getLogger(__name__)


class RAGTracerError(Exception):
    """Custom exception for RAGTracer operations."""
    pass


class RAGTracer:
    """
    LangSmith tracer for the Nephrology Knowledge RAG system.
    
    This class provides comprehensive tracing capabilities for:
    - Hybrid search operations (BM25 + vector)
    - Parent document retrieval
    - Context assembly
    - LLM generation
    - Complete RAG pipeline execution
    """
    
    def __init__(self, project_name: str = "nephrology-rag"):
        """
        Initialize RAGTracer with LangSmith configuration.
        
        Args:
            project_name: LangSmith project name for organizing traces
        """
        self.project_name = project_name
        self.client = None
        self.enabled = False
        
        # Initialize LangSmith client if available
        if LANGSMITH_AVAILABLE:
            try:
                # Get API key from environment
                api_key = os.getenv("LANGSMITH_API_KEY")
                if not api_key:
                    logger.warning("LANGSMITH_API_KEY not found in environment. Tracing disabled.")
                    return
                
                # Initialize client
                self.client = Client(api_key=api_key)
                
                # Set environment variables for LangSmith
                os.environ["LANGCHAIN_TRACING_V2"] = "true"
                os.environ["LANGCHAIN_PROJECT"] = project_name
                
                # Check if tracing is explicitly enabled
                tracing_enabled = os.getenv("LANGSMITH_TRACING_V2", "false").lower() == "true"
                
                if tracing_enabled:
                    self.enabled = True
                    logger.info(f"LangSmith tracing enabled for project: {project_name}")
                else:
                    logger.info("LangSmith tracing disabled (LANGSMITH_TRACING_V2 not set to 'true')")
                    
            except Exception as e:
                logger.error(f"Failed to initialize LangSmith client: {e}")
                self.enabled = False
        else:
            logger.warning("LangSmith not available. Install with: pip install langsmith")
    
    def is_enabled(self) -> bool:
        """Check if tracing is enabled."""
        return self.enabled and LANGSMITH_AVAILABLE
    
    def get_trace_url(self, run_id: Optional[str] = None) -> Optional[str]:
        """
        Get the LangSmith dashboard URL for a trace.
        
        Args:
            run_id: Optional run ID. If not provided, uses current run.
            
        Returns:
            URL to LangSmith dashboard or None if tracing disabled
        """
        if not self.is_enabled():
            return None
        
        try:
            if run_id is None:
                # Try to get current run
                current_run = get_current_run_tree()
                if current_run:
                    run_id = str(current_run.id)
                else:
                    return None
            
            # Construct LangSmith dashboard URL
            base_url = "https://smith.langchain.com"
            return f"{base_url}/public/{run_id}/r"
            
        except Exception as e:
            logger.warning(f"Failed to generate trace URL: {e}")
            return None
    
    def create_search_tracer(self) -> Callable:
        """
        Create a traceable decorator for search operations.
        
        Returns:
            Decorator function for tracing search methods
        """
        if not self.is_enabled():
            # Return pass-through decorator if tracing disabled
            def dummy_decorator(func):
                return func
            return dummy_decorator
        
        return traceable(
            name="hybrid_search",
            project_name=self.project_name,
            tags=["search", "retrieval", "hybrid"],
            metadata={"component": "search_engine"}
        )
    
    def create_retrieval_tracer(self) -> Callable:
        """
        Create a traceable decorator for parent document retrieval.
        
        Returns:
            Decorator function for tracing retrieval methods
        """
        if not self.is_enabled():
            # Return pass-through decorator if tracing disabled
            def dummy_decorator(func):
                return func
            return dummy_decorator
        
        return traceable(
            name="parent_document_retrieval",
            project_name=self.project_name,
            tags=["retrieval", "parent_documents"],
            metadata={"component": "document_retriever"}
        )
    
    def create_generation_tracer(self) -> Callable:
        """
        Create a traceable decorator for LLM generation.
        
        Returns:
            Decorator function for tracing generation methods
        """
        if not self.is_enabled():
            # Return pass-through decorator if tracing disabled
            def dummy_decorator(func):
                return func
            return dummy_decorator
        
        return traceable(
            name="llm_generation",
            project_name=self.project_name,
            tags=["generation", "llm"],
            metadata={"component": "llm_generator"}
        )
    
    def create_pipeline_tracer(self) -> Callable:
        """
        Create a traceable decorator for the complete RAG pipeline.
        
        Returns:
            Decorator function for tracing the full pipeline
        """
        if not self.is_enabled():
            # Return pass-through decorator if tracing disabled
            def dummy_decorator(func):
                return func
            return dummy_decorator
        
        return traceable(
            name="rag_pipeline",
            project_name=self.project_name,
            tags=["pipeline", "rag", "end_to_end"],
            metadata={"component": "rag_orchestrator"}
        )
    
    def log_search_inputs(self, query: str, filters: Optional[SearchFilters] = None, 
                         query_embedding: Optional[List[float]] = None) -> Dict[str, Any]:
        """
        Log search inputs for tracing.
        
        Args:
            query: Search query text
            filters: Applied search filters
            query_embedding: Query vector embedding
            
        Returns:
            Dictionary of logged inputs
        """
        inputs = {
            "query": query,
            "query_length": len(query),
            "has_embedding": query_embedding is not None,
            "embedding_dimension": len(query_embedding) if query_embedding else None,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        if filters:
            inputs["filters"] = {
                "specialty": filters.specialty,
                "evidence_level": filters.evidence_level,
                "date_from": filters.date_from.isoformat() if filters.date_from else None,
                "date_to": filters.date_to.isoformat() if filters.date_to else None,
                "max_results": filters.max_results
            }
        
        return inputs
    
    def log_search_outputs(self, results: List[SearchResult], 
                          retrieval_time_ms: float) -> Dict[str, Any]:
        """
        Log search outputs for tracing.
        
        Args:
            results: Search results
            retrieval_time_ms: Time spent on retrieval
            
        Returns:
            Dictionary of logged outputs
        """
        outputs = {
            "result_count": len(results),
            "retrieval_time_ms": retrieval_time_ms,
            "unique_documents": len(set(r.document_id for r in results)),
            "timestamp": datetime.utcnow().isoformat()
        }
        
        if results:
            # Log score statistics
            similarity_scores = [r.similarity_score for r in results if r.similarity_score is not None]
            bm25_scores = [r.bm25_score for r in results if r.bm25_score is not None]
            combined_scores = [r.combined_score for r in results if r.combined_score is not None]
            
            if similarity_scores:
                outputs["similarity_scores"] = {
                    "min": min(similarity_scores),
                    "max": max(similarity_scores),
                    "avg": sum(similarity_scores) / len(similarity_scores)
                }
            
            if bm25_scores:
                outputs["bm25_scores"] = {
                    "min": min(bm25_scores),
                    "max": max(bm25_scores),
                    "avg": sum(bm25_scores) / len(bm25_scores)
                }
            
            if combined_scores:
                outputs["combined_scores"] = {
                    "min": min(combined_scores),
                    "max": max(combined_scores),
                    "avg": sum(combined_scores) / len(combined_scores)
                }
            
            # Log document metadata distribution
            specialties = [r.specialty for r in results if r.specialty]
            evidence_levels = [r.evidence_level for r in results if r.evidence_level]
            
            if specialties:
                specialty_counts = {}
                for specialty in specialties:
                    specialty_counts[specialty] = specialty_counts.get(specialty, 0) + 1
                outputs["specialty_distribution"] = specialty_counts
            
            if evidence_levels:
                evidence_counts = {}
                for level in evidence_levels:
                    evidence_counts[level] = evidence_counts.get(level, 0) + 1
                outputs["evidence_level_distribution"] = evidence_counts
            
            # Log top results for inspection
            outputs["top_results"] = [
                {
                    "chunk_id": str(r.chunk_id),
                    "document_id": str(r.document_id),
                    "document_title": r.document_title,
                    "similarity_score": r.similarity_score,
                    "bm25_score": r.bm25_score,
                    "combined_score": r.combined_score,
                    "content_preview": r.content[:200] + "..." if len(r.content) > 200 else r.content
                }
                for r in results[:3]  # Log top 3 results
            ]
        
        return outputs
    
    def log_retrieval_inputs(self, search_results: List[SearchResult]) -> Dict[str, Any]:
        """
        Log parent document retrieval inputs.
        
        Args:
            search_results: Search results to retrieve parents for
            
        Returns:
            Dictionary of logged inputs
        """
        document_ids = list(set(r.document_id for r in search_results))
        
        return {
            "search_result_count": len(search_results),
            "unique_document_count": len(document_ids),
            "document_ids": [str(doc_id) for doc_id in document_ids],
            "timestamp": datetime.utcnow().isoformat()
        }
    
    def log_retrieval_outputs(self, parent_documents: List[Dict[str, Any]], 
                             context: str, retrieval_time_ms: float) -> Dict[str, Any]:
        """
        Log parent document retrieval outputs.
        
        Args:
            parent_documents: Retrieved parent documents
            context: Assembled context string
            retrieval_time_ms: Time spent on retrieval
            
        Returns:
            Dictionary of logged outputs
        """
        outputs = {
            "parent_document_count": len(parent_documents),
            "context_length": len(context),
            "context_token_estimate": len(context) // 4,  # Rough token estimate
            "retrieval_time_ms": retrieval_time_ms,
            "timestamp": datetime.utcnow().isoformat()
        }
        
        if parent_documents:
            # Log document metadata
            outputs["documents"] = [
                {
                    "id": str(doc["id"]),
                    "title": doc["title"],
                    "specialty": doc.get("specialty"),
                    "evidence_level": doc.get("evidence_level"),
                    "publication_date": doc.get("publication_date").isoformat() if doc.get("publication_date") else None,
                    "word_count": doc.get("word_count", 0),
                    "content_preview": doc["content"][:200] + "..." if len(doc["content"]) > 200 else doc["content"]
                }
                for doc in parent_documents
            ]
            
            # Log aggregated statistics
            word_counts = [doc.get("word_count", 0) for doc in parent_documents]
            if word_counts:
                outputs["word_count_stats"] = {
                    "total": sum(word_counts),
                    "avg": sum(word_counts) / len(word_counts),
                    "min": min(word_counts),
                    "max": max(word_counts)
                }
        
        return outputs
    
    def log_generation_inputs(self, query: str, context: str, 
                             context_token_count: int) -> Dict[str, Any]:
        """
        Log LLM generation inputs.
        
        Args:
            query: User query
            context: Assembled context
            context_token_count: Number of tokens in context
            
        Returns:
            Dictionary of logged inputs
        """
        return {
            "query": query,
            "query_length": len(query),
            "context_length": len(context),
            "context_token_count": context_token_count,
            "context_preview": context[:500] + "..." if len(context) > 500 else context,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    def log_generation_outputs(self, answer: str, citations: List[Dict[str, Any]], 
                              generation_time_ms: float) -> Dict[str, Any]:
        """
        Log LLM generation outputs.
        
        Args:
            answer: Generated answer
            citations: Source citations
            generation_time_ms: Time spent on generation
            
        Returns:
            Dictionary of logged outputs
        """
        return {
            "answer": answer,
            "answer_length": len(answer),
            "answer_token_estimate": len(answer) // 4,  # Rough token estimate
            "citation_count": len(citations),
            "generation_time_ms": generation_time_ms,
            "citations": citations,
            "timestamp": datetime.utcnow().isoformat()
        }
    
    def log_pipeline_summary(self, response: RAGResponse) -> Dict[str, Any]:
        """
        Log complete pipeline execution summary.
        
        Args:
            response: Complete RAG response
            
        Returns:
            Dictionary of logged summary
        """
        return {
            "query": response.query,
            "answer_length": len(response.answer),
            "citation_count": len(response.citations),
            "retrieved_chunk_count": len(response.retrieved_chunks),
            "retrieval_time_ms": response.retrieval_time_ms,
            "generation_time_ms": response.generation_time_ms,
            "total_time_ms": response.total_time_ms,
            "context_token_count": response.context_token_count,
            "applied_filters": response.applied_filters.model_dump() if response.applied_filters else None,
            "trace_url": response.trace_url,
            "timestamp": response.timestamp.isoformat()
        }


# Global tracer instance
_global_tracer: Optional[RAGTracer] = None


def get_tracer(project_name: str = "nephrology-rag") -> RAGTracer:
    """
    Get or create the global RAGTracer instance.
    
    Args:
        project_name: LangSmith project name
        
    Returns:
        RAGTracer instance
    """
    global _global_tracer
    
    if _global_tracer is None:
        _global_tracer = RAGTracer(project_name=project_name)
    
    return _global_tracer


def reset_tracer():
    """Reset the global tracer instance."""
    global _global_tracer
    _global_tracer = None


# Convenience decorators using global tracer
def trace_search(func):
    """Decorator for tracing search operations."""
    tracer = get_tracer()
    decorator = tracer.create_search_tracer()
    return decorator(func)


def trace_retrieval(func):
    """Decorator for tracing retrieval operations."""
    tracer = get_tracer()
    decorator = tracer.create_retrieval_tracer()
    return decorator(func)


def trace_generation(func):
    """Decorator for tracing generation operations."""
    tracer = get_tracer()
    decorator = tracer.create_generation_tracer()
    return decorator(func)


def trace_pipeline(func):
    """Decorator for tracing complete pipeline operations."""
    tracer = get_tracer()
    decorator = tracer.create_pipeline_tracer()
    return decorator(func)
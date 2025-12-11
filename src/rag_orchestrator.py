"""
RAG Orchestrator for the Nephrology Knowledge RAG system.

This module provides the main orchestration class that coordinates all RAG components:
hybrid search, parent document retrieval, context assembly, and LLM generation.
"""

import logging
from typing import List, Dict, Any, Optional
import time
from datetime import datetime

try:
    from .hybrid_search import HybridSearchEngine
    from .parent_document_retriever import ParentDocumentRetriever
    from .llm_generator import LLMGenerator
    from .models import SearchFilters, RAGResponse, SearchResult, Citation
    from .langsmith_tracer import get_tracer, trace_pipeline
except ImportError:
    from hybrid_search import HybridSearchEngine
    from parent_document_retriever import ParentDocumentRetriever
    from llm_generator import LLMGenerator
    from models import SearchFilters, RAGResponse, SearchResult, Citation
    from langsmith_tracer import get_tracer, trace_pipeline

# Set up logging
logger = logging.getLogger(__name__)


class RAGOrchestratorError(Exception):
    """Custom exception for RAGOrchestrator operations."""
    pass


class NephrologyRAG:
    """
    Main RAG orchestration class for the Nephrology Knowledge system.
    
    This class coordinates the complete RAG pipeline:
    1. Query embedding generation
    2. Hybrid search (BM25 + vector similarity)
    3. Parent document retrieval
    4. Context assembly
    5. LLM answer generation
    6. Response formatting with citations
    """
    
    def __init__(self, search_engine: HybridSearchEngine, 
                 document_retriever: ParentDocumentRetriever,
                 llm_generator: LLMGenerator):
        """
        Initialize NephrologyRAG with component dependencies.
        
        Args:
            search_engine: HybridSearchEngine for retrieval
            document_retriever: ParentDocumentRetriever for context assembly
            llm_generator: LLMGenerator for answer generation
        """
        self.search_engine = search_engine
        self.document_retriever = document_retriever
        self.llm_generator = llm_generator
        self.tracer = get_tracer()
        
        logger.info("NephrologyRAG orchestrator initialized")
    
    @trace_pipeline
    def query(self, query: str, filters: Optional[SearchFilters] = None,
              max_context_tokens: int = 4000) -> RAGResponse:
        """
        Execute complete RAG pipeline for a query.
        
        Args:
            query: User query text
            filters: Optional search filters
            max_context_tokens: Maximum tokens for assembled context
            
        Returns:
            RAGResponse with answer, citations, and metadata
            
        Raises:
            RAGOrchestratorError: If pipeline execution fails
        """
        try:
            pipeline_start_time = time.time()
            
            # Use default filters if none provided
            if filters is None:
                filters = SearchFilters()
            
            logger.info(f"Starting RAG pipeline for query: '{query}'")
            
            # Step 1: Generate query embedding
            embedding_start_time = time.time()
            query_embedding = self.llm_generator.generate_embedding(query)
            embedding_time = (time.time() - embedding_start_time) * 1000
            logger.info(f"Query embedding generated in {embedding_time:.2f}ms")
            
            # Step 2: Perform hybrid search
            search_start_time = time.time()
            search_results = self.search_engine.search(
                query=query,
                query_embedding=query_embedding,
                filters=filters,
                max_results=filters.max_results
            )
            search_time = (time.time() - search_start_time) * 1000
            logger.info(f"Hybrid search completed in {search_time:.2f}ms, found {len(search_results)} results")
            
            # Step 3: Retrieve parent documents
            retrieval_start_time = time.time()
            parent_documents = self.document_retriever.retrieve_parent_documents(search_results)
            retrieval_time = (time.time() - retrieval_start_time) * 1000
            logger.info(f"Parent document retrieval completed in {retrieval_time:.2f}ms, retrieved {len(parent_documents)} documents")
            
            # Step 4: Assemble context
            context_start_time = time.time()
            context = self.document_retriever.assemble_context(
                parent_documents=parent_documents,
                max_tokens=max_context_tokens
            )
            context_time = (time.time() - context_start_time) * 1000
            context_token_count = self.llm_generator.estimate_tokens(context)
            logger.info(f"Context assembled in {context_time:.2f}ms, {context_token_count} tokens")
            
            # Step 5: Generate answer
            generation_start_time = time.time()
            answer, citations = self.llm_generator.generate_answer(
                query=query,
                context=context,
                parent_documents=parent_documents
            )
            generation_time = (time.time() - generation_start_time) * 1000
            logger.info(f"Answer generated in {generation_time:.2f}ms, {len(answer)} characters")
            
            # Calculate total times
            total_retrieval_time = search_time + retrieval_time + context_time
            total_time = (time.time() - pipeline_start_time) * 1000
            
            # Get trace URL if tracing is enabled
            trace_url = self.tracer.get_trace_url() if self.tracer.is_enabled() else None
            
            # Create response
            response = RAGResponse(
                query=query,
                answer=answer,
                citations=citations,
                retrieved_chunks=search_results,
                retrieval_time_ms=total_retrieval_time,
                generation_time_ms=generation_time,
                total_time_ms=total_time,
                applied_filters=filters,
                context_token_count=context_token_count,
                trace_url=trace_url,
                timestamp=datetime.utcnow()
            )
            
            # Log pipeline summary for tracing
            if self.tracer.is_enabled():
                summary = self.tracer.log_pipeline_summary(response)
                logger.debug(f"Pipeline summary logged: {summary}")
            
            logger.info(f"RAG pipeline completed in {total_time:.2f}ms")
            return response
            
        except Exception as e:
            logger.error(f"RAG pipeline failed: {e}")
            raise RAGOrchestratorError(f"Pipeline execution failed: {e}")
    
    def search_only(self, query: str, filters: Optional[SearchFilters] = None) -> List[SearchResult]:
        """
        Perform search-only operation without generation.
        
        Args:
            query: User query text
            filters: Optional search filters
            
        Returns:
            List of SearchResult objects
            
        Raises:
            RAGOrchestratorError: If search fails
        """
        try:
            logger.info(f"Performing search-only for query: '{query}'")
            
            # Use default filters if none provided
            if filters is None:
                filters = SearchFilters()
            
            # Generate query embedding
            query_embedding = self.llm_generator.generate_embedding(query)
            
            # Perform hybrid search
            search_results = self.search_engine.search(
                query=query,
                query_embedding=query_embedding,
                filters=filters,
                max_results=filters.max_results
            )
            
            logger.info(f"Search-only completed, found {len(search_results)} results")
            return search_results
            
        except Exception as e:
            logger.error(f"Search-only failed: {e}")
            raise RAGOrchestratorError(f"Search failed: {e}")
    
    def get_context_preview(self, query: str, filters: Optional[SearchFilters] = None,
                           max_context_tokens: int = 4000) -> Dict[str, Any]:
        """
        Get a preview of the context that would be assembled for a query.
        
        Args:
            query: User query text
            filters: Optional search filters
            max_context_tokens: Maximum tokens for assembled context
            
        Returns:
            Dictionary with context preview and metadata
            
        Raises:
            RAGOrchestratorError: If context preview fails
        """
        try:
            logger.info(f"Generating context preview for query: '{query}'")
            
            # Use default filters if none provided
            if filters is None:
                filters = SearchFilters()
            
            # Generate query embedding
            query_embedding = self.llm_generator.generate_embedding(query)
            
            # Perform hybrid search
            search_results = self.search_engine.search(
                query=query,
                query_embedding=query_embedding,
                filters=filters,
                max_results=filters.max_results
            )
            
            # Retrieve parent documents
            parent_documents = self.document_retriever.retrieve_parent_documents(search_results)
            
            # Assemble context
            context = self.document_retriever.assemble_context(
                parent_documents=parent_documents,
                max_tokens=max_context_tokens
            )
            
            # Get context summary
            context_summary = self.document_retriever.get_context_summary(parent_documents)
            
            preview = {
                "query": query,
                "search_results_count": len(search_results),
                "parent_documents_count": len(parent_documents),
                "context_length": len(context),
                "context_token_count": self.llm_generator.estimate_tokens(context),
                "context_preview": context[:1000] + "..." if len(context) > 1000 else context,
                "context_summary": context_summary,
                "applied_filters": filters.model_dump(),
                "document_titles": [doc["title"] for doc in parent_documents]
            }
            
            logger.info(f"Context preview generated: {len(parent_documents)} documents, {preview['context_token_count']} tokens")
            return preview
            
        except Exception as e:
            logger.error(f"Context preview failed: {e}")
            raise RAGOrchestratorError(f"Context preview failed: {e}")
    
    def validate_setup(self) -> Dict[str, bool]:
        """
        Validate that all components are properly configured.
        
        Returns:
            Dictionary with validation results for each component
        """
        validation_results = {
            "search_engine": False,
            "document_retriever": False,
            "llm_generator": False,
            "tracing": False
        }
        
        try:
            # Test search engine
            if self.search_engine and hasattr(self.search_engine, 'vector_store'):
                validation_results["search_engine"] = True
            
            # Test document retriever
            if self.document_retriever and hasattr(self.document_retriever, 'vector_store'):
                validation_results["document_retriever"] = True
            
            # Test LLM generator
            if self.llm_generator and hasattr(self.llm_generator, 'client'):
                validation_results["llm_generator"] = True
            
            # Test tracing
            validation_results["tracing"] = self.tracer.is_enabled()
            
        except Exception as e:
            logger.error(f"Setup validation failed: {e}")
        
        logger.info(f"Setup validation results: {validation_results}")
        return validation_results
    
    def get_system_info(self) -> Dict[str, Any]:
        """
        Get system information and configuration.
        
        Returns:
            Dictionary with system information
        """
        return {
            "components": {
                "search_engine": type(self.search_engine).__name__,
                "document_retriever": type(self.document_retriever).__name__,
                "llm_generator": type(self.llm_generator).__name__
            },
            "llm_model": getattr(self.llm_generator, 'model', 'unknown'),
            "tracing_enabled": self.tracer.is_enabled(),
            "tracing_project": getattr(self.tracer, 'project_name', 'unknown'),
            "timestamp": datetime.utcnow().isoformat()
        }
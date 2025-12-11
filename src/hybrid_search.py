"""
Hybrid Search Engine for the Nephrology Knowledge RAG system.

This module implements hybrid search combining BM25 full-text search and vector similarity search,
using Reciprocal Rank Fusion (RRF) to combine results from both methods.
"""

import logging
from typing import List, Dict, Any, Tuple, Optional
from uuid import UUID
import time

try:
    from .pgvector_store import PGVectorStore, PGVectorStoreError
    from .models import SearchFilters, SearchResult
    from .langsmith_tracer import get_tracer, trace_search
except ImportError:
    from pgvector_store import PGVectorStore, PGVectorStoreError
    from models import SearchFilters, SearchResult
    from langsmith_tracer import get_tracer, trace_search

# Set up logging
logger = logging.getLogger(__name__)


class HybridSearchEngineError(Exception):
    """Custom exception for HybridSearchEngine operations."""
    pass


class HybridSearchEngine:
    """
    Hybrid search engine combining BM25 and vector similarity search.
    
    This class provides methods for:
    - BM25 full-text search using PostgreSQL tsvector
    - Vector similarity search using PGVector
    - Reciprocal Rank Fusion (RRF) for score combination
    - Metadata filtering for both search methods
    """
    
    def __init__(self, vector_store: PGVectorStore):
        """Initialize HybridSearchEngine with PGVectorStore dependency.
        
        Args:
            vector_store: PGVectorStore instance for database operations
        """
        self.vector_store = vector_store
        self.tracer = get_tracer()
        logger.info("HybridSearchEngine initialized")
    
    @trace_search
    def search(self, query: str, query_embedding: Optional[List[float]] = None, 
               filters: Optional[SearchFilters] = None, max_results: int = 5) -> List[SearchResult]:
        """
        Perform hybrid search with RRF score fusion.
        
        Args:
            query: Text query for BM25 search
            query_embedding: Vector embedding for similarity search (optional)
            filters: SearchFilters for metadata filtering
            max_results: Maximum number of results to return
            
        Returns:
            List of SearchResult objects sorted by combined RRF score
            
        Raises:
            HybridSearchEngineError: If search fails
        """
        try:
            start_time = time.time()
            
            # Log search inputs for tracing
            if self.tracer.is_enabled():
                inputs = self.tracer.log_search_inputs(query, filters, query_embedding)
                logger.debug(f"Search inputs logged: {inputs}")
            
            # Use default filters if none provided
            if filters is None:
                filters = SearchFilters()
            
            # Get BM25 results
            logger.info(f"Performing BM25 search for query: '{query}'")
            bm25_results = self._bm25_search(query, filters)
            logger.info(f"BM25 search returned {len(bm25_results)} results")
            
            # Get vector similarity results if embedding provided
            vector_results = []
            if query_embedding is not None:
                logger.info("Performing vector similarity search")
                vector_results = self._vector_search(query_embedding, filters)
                logger.info(f"Vector search returned {len(vector_results)} results")
            
            # Combine using Reciprocal Rank Fusion
            if vector_results:
                logger.info("Combining BM25 and vector results using RRF")
                combined_results = self._reciprocal_rank_fusion(bm25_results, vector_results)
            else:
                logger.info("Using BM25 results only (no vector embedding provided)")
                combined_results = self._convert_to_search_results(bm25_results, bm25_only=True)
            
            # Limit results
            final_results = combined_results[:max_results]
            
            search_time = (time.time() - start_time) * 1000
            logger.info(f"Hybrid search completed in {search_time:.2f}ms, returning {len(final_results)} results")
            
            # Log search outputs for tracing
            if self.tracer.is_enabled():
                outputs = self.tracer.log_search_outputs(final_results, search_time)
                logger.debug(f"Search outputs logged: {outputs}")
            
            return final_results
            
        except Exception as e:
            logger.error(f"Hybrid search failed: {e}")
            raise HybridSearchEngineError(f"Search failed: {e}")
    
    def _bm25_search(self, query: str, filters: SearchFilters) -> List[Dict[str, Any]]:
        """
        Perform BM25 full-text search using PostgreSQL tsvector.
        
        Args:
            query: Text query for search
            filters: SearchFilters for metadata filtering
            
        Returns:
            List of dictionaries containing search results with BM25 scores
            
        Raises:
            HybridSearchEngineError: If BM25 search fails
        """
        try:
            # Build filter conditions
            filter_clause, params = self._build_filter_conditions(filters)
            
            # Construct SQL query for BM25 search
            sql = f"""
                SELECT 
                    c.id as chunk_id,
                    c.document_id,
                    c.content,
                    c.chunk_index,
                    d.title as document_title,
                    d.publication_date,
                    d.specialty,
                    d.evidence_level,
                    d.authors,
                    d.journal,
                    d.doi,
                    d.source_url,
                    ts_rank(c.search_vector, plainto_tsquery('english', %s)) as bm25_score
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE c.search_vector @@ plainto_tsquery('english', %s)
                {filter_clause}
                ORDER BY bm25_score DESC
                LIMIT 20
            """
            
            # Execute query
            with self.vector_store.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, [query, query] + params)
                    results = cur.fetchall()
            
            # Convert to list of dictionaries
            return [dict(result) for result in results]
            
        except Exception as e:
            logger.error(f"BM25 search failed: {e}")
            raise HybridSearchEngineError(f"BM25 search failed: {e}")
    
    def _vector_search(self, query_embedding: List[float], 
                      filters: SearchFilters) -> List[Dict[str, Any]]:
        """
        Perform vector similarity search using PGVector.
        
        Args:
            query_embedding: Vector embedding for similarity search
            filters: SearchFilters for metadata filtering
            
        Returns:
            List of dictionaries containing search results with similarity scores
            
        Raises:
            HybridSearchEngineError: If vector search fails
        """
        try:
            # Build filter conditions
            filter_clause, params = self._build_filter_conditions(filters)
            
            # Convert embedding to proper format for PostgreSQL
            # Try to use pgvector format first, fallback to string representation
            try:
                import numpy as np
                embedding_array = np.array(query_embedding, dtype=np.float32)
                embedding_param = embedding_array
            except ImportError:
                # Fallback: convert to string format that PostgreSQL can parse
                embedding_str = '[' + ','.join(map(str, query_embedding)) + ']'
                embedding_param = embedding_str
            
            # Construct SQL query for vector similarity search
            sql = f"""
                SELECT 
                    c.id as chunk_id,
                    c.document_id,
                    c.content,
                    c.chunk_index,
                    d.title as document_title,
                    d.publication_date,
                    d.specialty,
                    d.evidence_level,
                    d.authors,
                    d.journal,
                    d.doi,
                    d.source_url,
                    GREATEST(0, LEAST(1, 1 - (c.embedding <=> %s::vector))) as similarity_score
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE c.embedding IS NOT NULL
                {filter_clause}
                ORDER BY c.embedding <=> %s::vector
                LIMIT 20
            """
            
            # Execute query
            with self.vector_store.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, [embedding_param] + params + [embedding_param])
                    results = cur.fetchall()
            
            # Convert to list of dictionaries
            return [dict(result) for result in results]
            
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            raise HybridSearchEngineError(f"Vector search failed: {e}")
    
    def _reciprocal_rank_fusion(self, bm25_results: List[Dict], 
                               vector_results: List[Dict], 
                               k: int = 60) -> List[SearchResult]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).
        
        RRF formula: RRF(d) = Σ(1 / (k + rank(d)))
        where k is a constant (typically 60) and rank(d) is the rank of document d.
        
        Args:
            bm25_results: Results from BM25 search
            vector_results: Results from vector search
            k: RRF constant (default: 60)
            
        Returns:
            List of SearchResult objects sorted by combined RRF score
        """
        try:
            # Create score dictionaries with RRF scores
            bm25_scores = {}
            for i, result in enumerate(bm25_results):
                chunk_id = result['chunk_id']
                bm25_scores[chunk_id] = 1 / (k + i + 1)
            
            vector_scores = {}
            for i, result in enumerate(vector_results):
                chunk_id = result['chunk_id']
                vector_scores[chunk_id] = 1 / (k + i + 1)
            
            # Combine all unique chunk IDs
            all_chunk_ids = set(bm25_scores.keys()) | set(vector_scores.keys())
            
            # Create result mapping for easy lookup
            result_map = {}
            for result in bm25_results + vector_results:
                chunk_id = result['chunk_id']
                if chunk_id not in result_map:
                    result_map[chunk_id] = result
            
            # Calculate combined scores and create SearchResult objects
            combined_results = []
            for chunk_id in all_chunk_ids:
                rrf_score = bm25_scores.get(chunk_id, 0) + vector_scores.get(chunk_id, 0)
                
                result_data = result_map[chunk_id]
                
                # Create SearchResult object
                search_result = SearchResult(
                    chunk_id=chunk_id,
                    document_id=result_data['document_id'],
                    content=result_data['content'],
                    chunk_index=result_data['chunk_index'],
                    similarity_score=result_data.get('similarity_score'),
                    bm25_score=result_data.get('bm25_score'),
                    combined_score=rrf_score,
                    document_title=result_data['document_title'],
                    publication_date=result_data.get('publication_date'),
                    specialty=result_data.get('specialty'),
                    evidence_level=result_data.get('evidence_level'),
                    authors=result_data.get('authors') or [],
                    journal=result_data.get('journal')
                )
                
                combined_results.append(search_result)
            
            # Sort by combined RRF score (descending)
            combined_results.sort(key=lambda x: x.combined_score, reverse=True)
            
            logger.info(f"RRF fusion completed, combined {len(all_chunk_ids)} unique results")
            return combined_results
            
        except Exception as e:
            logger.error(f"RRF fusion failed: {e}")
            raise HybridSearchEngineError(f"RRF fusion failed: {e}")
    
    def _convert_to_search_results(self, results: List[Dict], bm25_only: bool = False) -> List[SearchResult]:
        """
        Convert raw database results to SearchResult objects.
        
        Args:
            results: Raw database results
            bm25_only: Whether these are BM25-only results
            
        Returns:
            List of SearchResult objects
        """
        search_results = []
        
        for result in results:
            search_result = SearchResult(
                chunk_id=result['chunk_id'],
                document_id=result['document_id'],
                content=result['content'],
                chunk_index=result['chunk_index'],
                similarity_score=result.get('similarity_score'),
                bm25_score=result.get('bm25_score'),
                combined_score=result.get('bm25_score') if bm25_only else result.get('similarity_score'),
                document_title=result['document_title'],
                publication_date=result.get('publication_date'),
                specialty=result.get('specialty'),
                evidence_level=result.get('evidence_level'),
                authors=result.get('authors') or [],
                journal=result.get('journal')
            )
            search_results.append(search_result)
        
        return search_results
    
    def _build_filter_conditions(self, filters: SearchFilters) -> Tuple[str, List[Any]]:
        """
        Build SQL filter conditions from SearchFilters object.
        
        Args:
            filters: SearchFilters object containing filter criteria
            
        Returns:
            Tuple of (WHERE clause string, parameter list)
        """
        conditions = []
        params = []
        
        # Filter by specialty
        if filters.specialty:
            conditions.append("d.specialty = %s")
            params.append(filters.specialty)
        
        # Filter by evidence level
        if filters.evidence_level:
            conditions.append("d.evidence_level = %s")
            params.append(filters.evidence_level)
        
        # Filter by publication date range
        if filters.date_from:
            conditions.append("d.publication_date >= %s")
            params.append(filters.date_from)
        
        if filters.date_to:
            conditions.append("d.publication_date <= %s")
            params.append(filters.date_to)
        
        # Build WHERE clause
        where_clause = ""
        if conditions:
            where_clause = "AND " + " AND ".join(conditions)
        
        return where_clause, params
    
    def bm25_search_only(self, query: str, filters: Optional[SearchFilters] = None, 
                        max_results: int = 20) -> List[SearchResult]:
        """
        Perform BM25-only search for testing and comparison purposes.
        
        Args:
            query: Text query for search
            filters: SearchFilters for metadata filtering
            max_results: Maximum number of results to return
            
        Returns:
            List of SearchResult objects sorted by BM25 score
            
        Raises:
            HybridSearchEngineError: If search fails
        """
        try:
            if filters is None:
                filters = SearchFilters()
            
            logger.info(f"Performing BM25-only search for query: '{query}'")
            bm25_results = self._bm25_search(query, filters)
            
            # Convert to SearchResult objects
            search_results = self._convert_to_search_results(bm25_results, bm25_only=True)
            
            # Limit results
            final_results = search_results[:max_results]
            
            logger.info(f"BM25-only search returned {len(final_results)} results")
            return final_results
            
        except Exception as e:
            logger.error(f"BM25-only search failed: {e}")
            raise HybridSearchEngineError(f"BM25-only search failed: {e}")
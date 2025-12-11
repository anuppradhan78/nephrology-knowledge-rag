"""
Parent Document Retriever for the Nephrology Knowledge RAG system.

This module implements parent document retrieval, a key RAG pattern where small chunks
are used for search but larger parent documents are retrieved for LLM context.
"""

import logging
from typing import List, Dict, Any, Optional
from uuid import UUID
import time
import tiktoken

try:
    from .pgvector_store import PGVectorStore, PGVectorStoreError
    from .models import SearchResult, Document
    from .langsmith_tracer import get_tracer, trace_retrieval
except ImportError:
    from pgvector_store import PGVectorStore, PGVectorStoreError
    from models import SearchResult, Document
    from langsmith_tracer import get_tracer, trace_retrieval

# Set up logging
logger = logging.getLogger(__name__)


class ParentDocumentRetrieverError(Exception):
    """Custom exception for ParentDocumentRetriever operations."""
    pass


class ParentDocumentRetriever:
    """
    Retrieve parent documents for retrieved chunks.
    
    This class implements the parent-document retrieval pattern where:
    1. Small chunks (200-400 tokens) are used for search
    2. Larger parent documents (1000-2000 tokens) are retrieved for context
    3. Parent documents are deduplicated when multiple chunks from same document
    4. Context is assembled with token limits for LLM consumption
    """
    
    def __init__(self, vector_store: PGVectorStore):
        """Initialize ParentDocumentRetriever with PGVectorStore dependency.
        
        Args:
            vector_store: PGVectorStore instance for database operations
        """
        self.vector_store = vector_store
        self.tracer = get_tracer()
        
        # Initialize tokenizer for token counting
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")  # GPT-4 tokenizer
        except Exception as e:
            logger.warning(f"Failed to initialize tiktoken: {e}. Using character-based approximation.")
            self.tokenizer = None
        
        logger.info("ParentDocumentRetriever initialized")
    
    @trace_retrieval
    def retrieve_parent_documents(self, search_results: List[SearchResult]) -> List[Dict[str, Any]]:
        """
        Retrieve parent documents and deduplicate.
        
        This method extracts unique document IDs from search results,
        queries the documents table for full parent documents,
        and returns deduplicated parent documents.
        
        Args:
            search_results: List of SearchResult objects from hybrid search
            
        Returns:
            List of dictionaries containing parent document data
            
        Raises:
            ParentDocumentRetrieverError: If parent document retrieval fails
        """
        try:
            start_time = time.time()
            
            # Log retrieval inputs for tracing
            if self.tracer.is_enabled():
                inputs = self.tracer.log_retrieval_inputs(search_results)
                logger.debug(f"Retrieval inputs logged: {inputs}")
            
            if not search_results:
                logger.info("No search results provided, returning empty list")
                return []
            
            # Extract unique document IDs from search results
            document_ids = list(set(result.document_id for result in search_results))
            logger.info(f"Extracting {len(document_ids)} unique document IDs from {len(search_results)} search results")
            
            if not document_ids:
                logger.warning("No document IDs found in search results")
                return []
            
            # Query for parent documents
            parent_documents = self._query_parent_documents(document_ids)
            
            retrieval_time = (time.time() - start_time) * 1000
            logger.info(f"Retrieved {len(parent_documents)} parent documents in {retrieval_time:.2f}ms")
            
            return parent_documents
            
        except Exception as e:
            logger.error(f"Parent document retrieval failed: {e}")
            raise ParentDocumentRetrieverError(f"Parent document retrieval failed: {e}")
    
    def _query_parent_documents(self, document_ids: List[UUID]) -> List[Dict[str, Any]]:
        """
        Query documents table for parent documents.
        
        Args:
            document_ids: List of document UUIDs to retrieve
            
        Returns:
            List of dictionaries containing document data
            
        Raises:
            ParentDocumentRetrieverError: If database query fails
        """
        try:
            if not document_ids:
                return []
            
            # Create placeholders for parameterized query
            placeholders = ','.join(['%s'] * len(document_ids))
            
            # SQL query to retrieve parent documents with all metadata
            sql = f"""
                SELECT 
                    id, 
                    title, 
                    content, 
                    publication_date, 
                    specialty, 
                    evidence_level, 
                    source_url, 
                    authors, 
                    journal, 
                    doi, 
                    word_count,
                    created_at,
                    updated_at
                FROM documents
                WHERE id IN ({placeholders})
                ORDER BY 
                    CASE 
                        WHEN evidence_level = 'systematic_review' THEN 1
                        WHEN evidence_level = 'RCT' THEN 2
                        WHEN evidence_level = 'cohort_study' THEN 3
                        WHEN evidence_level = 'case_report' THEN 4
                        ELSE 5
                    END,
                    publication_date DESC NULLS LAST,
                    title
            """
            
            # Convert UUIDs to strings for psycopg2 compatibility
            document_id_strings = [str(doc_id) for doc_id in document_ids]
            
            # Execute query
            with self.vector_store.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, document_id_strings)
                    results = cur.fetchall()
            
            # Convert to list of dictionaries
            parent_documents = [dict(result) for result in results]
            
            logger.info(f"Successfully queried {len(parent_documents)} parent documents")
            return parent_documents
            
        except Exception as e:
            logger.error(f"Failed to query parent documents: {e}")
            raise ParentDocumentRetrieverError(f"Database query failed: {e}")
    
    @trace_retrieval
    def assemble_context(self, parent_documents: List[Dict[str, Any]], 
                        max_tokens: int = 4000) -> str:
        """
        Assemble context from parent documents with token limit.
        
        This method combines parent documents into a single context string
        while respecting token limits for LLM consumption. Documents are
        included in order of relevance/quality until the token limit is reached.
        
        Args:
            parent_documents: List of parent document dictionaries
            max_tokens: Maximum number of tokens in assembled context
            
        Returns:
            Assembled context string with document separators
            
        Raises:
            ParentDocumentRetrieverError: If context assembly fails
        """
        try:
            start_time = time.time()
            
            if not parent_documents:
                logger.info("No parent documents provided, returning empty context")
                return ""
            
            context_parts = []
            current_tokens = 0
            documents_included = 0
            
            logger.info(f"Assembling context from {len(parent_documents)} documents with max {max_tokens} tokens")
            
            for doc in parent_documents:
                # Estimate tokens for this document
                doc_tokens = self._estimate_tokens(doc['content'])
                
                # Estimate tokens for formatted document (including headers and separators)
                formatted_part = self._format_document_context(doc, doc['content'])
                formatted_tokens = self._estimate_tokens(formatted_part)
                
                # Add separator tokens if this isn't the first document
                separator_tokens = self._estimate_tokens("\n\n---\n\n") if documents_included > 0 else 0
                total_tokens_needed = current_tokens + formatted_tokens + separator_tokens
                
                # Check if adding this document would exceed the limit
                if total_tokens_needed > max_tokens:
                    # Try to include a truncated version if we haven't included any documents yet
                    if documents_included == 0:
                        remaining_tokens = max_tokens - current_tokens - separator_tokens
                        if remaining_tokens > 200:  # Only truncate if we have reasonable space
                            # Estimate header tokens
                            header_part = self._format_document_context(doc, "", truncated=False)
                            header_tokens = self._estimate_tokens(header_part)
                            content_tokens_available = remaining_tokens - header_tokens - 20  # Buffer for truncation notice
                            
                            if content_tokens_available > 50:  # Minimum viable content
                                truncated_content = self._truncate_to_tokens(doc['content'], content_tokens_available)
                                context_part = self._format_document_context(doc, truncated_content, truncated=True)
                                context_parts.append(context_part)
                                documents_included += 1
                                logger.info(f"Included truncated document '{doc['title']}' (~{content_tokens_available} content tokens)")
                    break
                
                # Include full document
                context_part = self._format_document_context(doc, doc['content'])
                context_parts.append(context_part)
                current_tokens = total_tokens_needed - separator_tokens  # Update with actual formatted tokens
                documents_included += 1
                
                logger.debug(f"Included document '{doc['title']}' ({formatted_tokens} tokens, total: {current_tokens})")
            
            # Join context parts with separators
            assembled_context = "\n\n---\n\n".join(context_parts)
            
            assembly_time = (time.time() - start_time) * 1000
            final_tokens = self._estimate_tokens(assembled_context)
            
            logger.info(f"Context assembled in {assembly_time:.2f}ms: {documents_included} documents, {final_tokens} tokens")
            
            # Log retrieval outputs for tracing
            if self.tracer.is_enabled():
                outputs = self.tracer.log_retrieval_outputs(parent_documents, assembled_context, assembly_time)
                logger.debug(f"Retrieval outputs logged: {outputs}")
            
            return assembled_context
            
        except Exception as e:
            logger.error(f"Context assembly failed: {e}")
            raise ParentDocumentRetrieverError(f"Context assembly failed: {e}")
    
    def _format_document_context(self, doc: Dict[str, Any], content: str, truncated: bool = False) -> str:
        """
        Format a document for inclusion in context.
        
        Args:
            doc: Document dictionary
            content: Document content (may be truncated)
            truncated: Whether the content has been truncated
            
        Returns:
            Formatted document string
        """
        # Build document header with metadata
        header_parts = [f"Title: {doc['title']}"]
        
        if doc.get('authors'):
            authors_str = ', '.join(doc['authors'][:3])  # Limit to first 3 authors
            if len(doc['authors']) > 3:
                authors_str += ' et al.'
            header_parts.append(f"Authors: {authors_str}")
        
        if doc.get('journal'):
            header_parts.append(f"Journal: {doc['journal']}")
        
        if doc.get('publication_date'):
            header_parts.append(f"Date: {doc['publication_date']}")
        
        if doc.get('evidence_level'):
            header_parts.append(f"Evidence Level: {doc['evidence_level']}")
        
        if doc.get('specialty'):
            header_parts.append(f"Specialty: {doc['specialty']}")
        
        header = "\n".join(header_parts)
        
        # Add truncation notice if needed
        truncation_notice = "\n[Content truncated due to token limit]" if truncated else ""
        
        return f"{header}\n\nContent:\n{content}{truncation_notice}"
    
    def _estimate_tokens(self, text: str) -> int:
        """
        Estimate the number of tokens in text.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Estimated number of tokens
        """
        if self.tokenizer:
            try:
                return len(self.tokenizer.encode(text))
            except Exception as e:
                logger.warning(f"Tokenizer failed: {e}. Using character-based approximation.")
        
        # Fallback: rough approximation (1 token ≈ 4 characters)
        return len(text) // 4
    
    def _truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """
        Truncate text to approximately max_tokens.
        
        Args:
            text: Text to truncate
            max_tokens: Maximum number of tokens
            
        Returns:
            Truncated text
        """
        if self.tokenizer:
            try:
                # Encode and truncate
                tokens = self.tokenizer.encode(text)
                if len(tokens) <= max_tokens:
                    return text
                
                truncated_tokens = tokens[:max_tokens]
                return self.tokenizer.decode(truncated_tokens)
            except Exception as e:
                logger.warning(f"Token-based truncation failed: {e}. Using character-based approximation.")
        
        # Fallback: character-based approximation
        max_chars = max_tokens * 4
        if len(text) <= max_chars:
            return text
        
        # Try to truncate at word boundary
        truncated = text[:max_chars]
        last_space = truncated.rfind(' ')
        if last_space > max_chars * 0.8:  # If we can find a space in the last 20%
            truncated = truncated[:last_space]
        
        return truncated
    
    def get_document_by_id(self, document_id: UUID) -> Optional[Dict[str, Any]]:
        """
        Retrieve a single document by ID.
        
        Args:
            document_id: UUID of the document to retrieve
            
        Returns:
            Document dictionary or None if not found
            
        Raises:
            ParentDocumentRetrieverError: If retrieval fails
        """
        try:
            logger.info(f"Retrieving document by ID: {document_id}")
            
            documents = self._query_parent_documents([document_id])
            
            if documents:
                logger.info(f"Successfully retrieved document: {documents[0]['title']}")
                return documents[0]
            else:
                logger.warning(f"Document not found: {document_id}")
                return None
                
        except Exception as e:
            logger.error(f"Failed to retrieve document {document_id}: {e}")
            raise ParentDocumentRetrieverError(f"Document retrieval failed: {e}")
    
    def get_context_summary(self, parent_documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Get summary information about parent documents for context.
        
        Args:
            parent_documents: List of parent document dictionaries
            
        Returns:
            Dictionary with summary information
        """
        if not parent_documents:
            return {
                'document_count': 0,
                'total_tokens': 0,
                'specialties': [],
                'evidence_levels': [],
                'date_range': None
            }
        
        # Calculate summary statistics
        total_tokens = sum(self._estimate_tokens(doc['content']) for doc in parent_documents)
        specialties = list(set(doc.get('specialty') for doc in parent_documents if doc.get('specialty')))
        evidence_levels = list(set(doc.get('evidence_level') for doc in parent_documents if doc.get('evidence_level')))
        
        # Get date range
        dates = [doc.get('publication_date') for doc in parent_documents if doc.get('publication_date')]
        date_range = None
        if dates:
            dates.sort()
            date_range = {
                'earliest': dates[0],
                'latest': dates[-1]
            }
        
        return {
            'document_count': len(parent_documents),
            'total_tokens': total_tokens,
            'specialties': specialties,
            'evidence_levels': evidence_levels,
            'date_range': date_range,
            'titles': [doc['title'] for doc in parent_documents]
        }
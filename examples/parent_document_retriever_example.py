#!/usr/bin/env python3
"""
Example usage of ParentDocumentRetriever.

This example demonstrates how to use the ParentDocumentRetriever class
to retrieve parent documents from search results and assemble context.
"""

import os
import sys
from uuid import UUID
from datetime import date

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# Load environment variables
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from pgvector_store import PGVectorStore
from parent_document_retriever import ParentDocumentRetriever
from models import SearchResult


def main():
    """Demonstrate ParentDocumentRetriever usage."""
    
    # Get database connection
    database_url = os.getenv('DATABASE_URL')
    if not database_url:
        print("ERROR: DATABASE_URL environment variable not set")
        return
    
    # Initialize components
    print("Initializing ParentDocumentRetriever...")
    vector_store = PGVectorStore(database_url)
    retriever = ParentDocumentRetriever(vector_store)
    
    # Get some real search results from the database
    print("Getting sample search results...")
    with vector_store.get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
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
                    d.journal
                FROM chunks c
                JOIN documents d ON c.document_id = d.id
                WHERE c.content ILIKE '%kidney%'
                LIMIT 3
            """)
            results = cur.fetchall()
    
    if not results:
        print("No chunks found. Please ensure documents are ingested.")
        return
    
    # Convert to SearchResult objects
    search_results = []
    for result in results:
        search_result = SearchResult(
            chunk_id=result['chunk_id'],
            document_id=result['document_id'],
            content=result['content'],
            chunk_index=result['chunk_index'],
            similarity_score=0.85,
            bm25_score=0.75,
            combined_score=0.80,
            document_title=result['document_title'],
            publication_date=result.get('publication_date'),
            specialty=result.get('specialty'),
            evidence_level=result.get('evidence_level'),
            authors=result.get('authors', []),
            journal=result.get('journal')
        )
        search_results.append(search_result)
    
    print(f"Created {len(search_results)} search results")
    
    # Retrieve parent documents
    print("\n1. Retrieving parent documents...")
    parent_documents = retriever.retrieve_parent_documents(search_results)
    
    print(f"Retrieved {len(parent_documents)} parent documents:")
    for doc in parent_documents:
        print(f"  - {doc['title']} ({doc.get('specialty', 'unknown')} - {doc.get('evidence_level', 'unknown')})")
    
    # Get context summary
    print("\n2. Getting context summary...")
    summary = retriever.get_context_summary(parent_documents)
    
    print("Context Summary:")
    print(f"  - Documents: {summary['document_count']}")
    print(f"  - Total tokens: {summary['total_tokens']}")
    print(f"  - Specialties: {', '.join(summary['specialties'])}")
    print(f"  - Evidence levels: {', '.join(summary['evidence_levels'])}")
    if summary['date_range']:
        print(f"  - Date range: {summary['date_range']['earliest']} to {summary['date_range']['latest']}")
    
    # Assemble context with different token limits
    print("\n3. Assembling context with different token limits...")
    
    # Full context
    full_context = retriever.assemble_context(parent_documents, max_tokens=8000)
    full_tokens = retriever._estimate_tokens(full_context)
    print(f"Full context: {full_tokens} tokens")
    
    # Limited context
    limited_context = retriever.assemble_context(parent_documents, max_tokens=2000)
    limited_tokens = retriever._estimate_tokens(limited_context)
    print(f"Limited context: {limited_tokens} tokens")
    
    # Very limited context
    small_context = retriever.assemble_context(parent_documents, max_tokens=500)
    small_tokens = retriever._estimate_tokens(small_context)
    print(f"Small context: {small_tokens} tokens")
    
    # Show a preview of the assembled context
    print("\n4. Context preview (first 500 characters):")
    print("-" * 50)
    print(limited_context[:500] + "..." if len(limited_context) > 500 else limited_context)
    print("-" * 50)
    
    # Demonstrate single document retrieval
    print("\n5. Retrieving single document by ID...")
    first_doc_id = parent_documents[0]['id']
    single_doc = retriever.get_document_by_id(first_doc_id)
    
    if single_doc:
        print(f"Retrieved: {single_doc['title']}")
        print(f"Word count: {single_doc.get('word_count', 'unknown')}")
        print(f"Content preview: {single_doc['content'][:200]}...")
    
    print("\n✅ ParentDocumentRetriever example completed successfully!")


if __name__ == "__main__":
    main()
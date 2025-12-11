#!/usr/bin/env python3
"""
Example usage of the Pydantic data models for the Nephrology Knowledge RAG system.

This script demonstrates how to create, validate, and serialize the various
data models used throughout the RAG pipeline.
"""

from datetime import date, datetime, timezone
from uuid import uuid4
import json

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import (
    Document, Chunk, SearchFilters, SearchResult, 
    Citation, RAGResponse
)


def main():
    """Demonstrate usage of all data models."""
    
    print("=== Nephrology Knowledge RAG - Data Models Example ===\n")
    
    # 1. Create a Document
    print("1. Creating a Document:")
    doc = Document(
        title="Chronic Kidney Disease: A Global Challenge",
        content="Chronic kidney disease (CKD) affects millions worldwide...",
        publication_date=date(2023, 6, 15),
        specialty="nephrology",
        evidence_level="systematic_review",
        authors=["Dr. Sarah Johnson", "Dr. Michael Chen"],
        journal="Nephrology International",
        doi="10.1000/neph.2023.001",
        word_count=2500,
        metadata={"impact_factor": 4.2, "open_access": True}
    )
    print(f"Document ID: {doc.id}")
    print(f"Title: {doc.title}")
    print(f"Specialty: {doc.specialty}")
    print(f"Evidence Level: {doc.evidence_level}")
    print()
    
    # 2. Create Chunks from the Document
    print("2. Creating Chunks:")
    chunks = []
    chunk_contents = [
        "Chronic kidney disease (CKD) is defined as abnormalities of kidney structure or function...",
        "The prevalence of CKD has been increasing globally, affecting approximately 10-15% of adults...",
        "Early detection and management of CKD can slow progression and reduce cardiovascular risk..."
    ]
    
    for i, content in enumerate(chunk_contents):
        # Simulate embedding (normally would come from OpenAI API)
        embedding = [0.1 + (i * 0.01)] * 1536  # Dummy embedding
        
        chunk = Chunk(
            document_id=doc.id,
            content=content,
            chunk_index=i,
            token_count=int(len(content.split()) * 1.3),  # Rough token estimate
            embedding=embedding
        )
        chunks.append(chunk)
        print(f"Chunk {i}: {len(content)} chars, {chunk.token_count} tokens")
    print()
    
    # 3. Create Search Filters
    print("3. Creating Search Filters:")
    filters = SearchFilters(
        specialty="nephrology",
        evidence_level="systematic_review",
        date_from=date(2020, 1, 1),
        date_to=date(2023, 12, 31),
        max_results=10
    )
    print(f"Specialty filter: {filters.specialty}")
    print(f"Evidence level filter: {filters.evidence_level}")
    print(f"Date range: {filters.date_from} to {filters.date_to}")
    print(f"Max results: {filters.max_results}")
    print()
    
    # 4. Create Search Results
    print("4. Creating Search Results:")
    search_results = []
    for i, chunk in enumerate(chunks):
        result = SearchResult(
            chunk_id=chunk.id,
            document_id=doc.id,
            content=chunk.content,
            chunk_index=chunk.chunk_index,
            similarity_score=0.85 - (i * 0.05),  # Decreasing similarity
            bm25_score=2.5 - (i * 0.2),  # Decreasing BM25 score
            combined_score=0.92 - (i * 0.03),  # Decreasing combined score
            document_title=doc.title,
            publication_date=doc.publication_date,
            specialty=doc.specialty,
            evidence_level=doc.evidence_level,
            authors=doc.authors,
            journal=doc.journal
        )
        search_results.append(result)
        print(f"Result {i}: similarity={result.similarity_score:.3f}, "
              f"BM25={result.bm25_score:.2f}, combined={result.combined_score:.3f}")
    print()
    
    # 5. Create Citations
    print("5. Creating Citations:")
    citation = Citation(
        document_id=doc.id,
        title=doc.title,
        authors=doc.authors,
        journal=doc.journal,
        publication_date=doc.publication_date,
        doi=doc.doi,
        relevance_score=0.92
    )
    print(f"Citation: {citation.title}")
    print(f"Authors: {', '.join(citation.authors)}")
    print(f"Journal: {citation.journal}")
    print(f"DOI: {citation.doi}")
    print()
    
    # 6. Create RAG Response
    print("6. Creating RAG Response:")
    rag_response = RAGResponse(
        query="What is chronic kidney disease and how prevalent is it?",
        answer="Chronic kidney disease (CKD) is defined as abnormalities of kidney structure or function, present for more than 3 months. The prevalence of CKD has been increasing globally, affecting approximately 10-15% of adults worldwide. Early detection and management are crucial for slowing progression and reducing cardiovascular risk.",
        citations=[citation],
        retrieved_chunks=search_results,
        retrieval_time_ms=150.5,
        generation_time_ms=320.8,
        total_time_ms=471.3,
        applied_filters=filters,
        context_token_count=1250,
        trace_url="https://smith.langchain.com/trace/abc123"
    )
    print(f"Query: {rag_response.query}")
    print(f"Answer length: {len(rag_response.answer)} characters")
    print(f"Citations: {len(rag_response.citations)}")
    print(f"Retrieved chunks: {len(rag_response.retrieved_chunks)}")
    print(f"Total time: {rag_response.total_time_ms:.1f}ms")
    print(f"Context tokens: {rag_response.context_token_count}")
    print()
    
    # 7. Demonstrate Serialization
    print("7. JSON Serialization:")
    
    # Serialize document to JSON
    doc_json = doc.model_dump_json(indent=2)
    print("Document JSON (first 200 chars):")
    print(doc_json[:200] + "...")
    print()
    
    # Serialize RAG response to JSON
    response_dict = rag_response.model_dump()
    print("RAG Response keys:")
    print(list(response_dict.keys()))
    print()
    
    # 8. Demonstrate Validation
    print("8. Validation Examples:")
    
    try:
        # This should work
        valid_doc = Document(title="Valid Doc", content="Content", specialty="nephrology")
        print("✓ Valid document created successfully")
    except Exception as e:
        print(f"✗ Validation error: {e}")
    
    try:
        # This should fail due to invalid specialty
        invalid_doc = Document(title="Invalid Doc", content="Content", specialty="invalid_specialty")
        print("✗ Invalid document should have failed validation")
    except Exception as e:
        print(f"✓ Validation correctly caught error: {e}")
    
    try:
        # This should fail due to invalid embedding dimension
        invalid_chunk = Chunk(
            document_id=uuid4(),
            content="Test content",
            chunk_index=0,
            token_count=10,
            embedding=[0.1] * 512  # Wrong dimension
        )
        print("✗ Invalid chunk should have failed validation")
    except Exception as e:
        print(f"✓ Validation correctly caught error: {e}")
    
    print("\n=== Example completed successfully! ===")


if __name__ == "__main__":
    main()
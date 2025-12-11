#!/usr/bin/env python3
"""
Test script to ingest a single document and verify embedding storage.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.pgvector_store import PGVectorStore
from src.ingestion_pipeline import DocumentIngestionPipeline, ChunkingStrategy


def test_single_ingestion():
    """Test ingesting a single document."""
    
    # Load environment variables
    load_dotenv()
    
    database_url = os.getenv("DATABASE_URL")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    
    if not database_url or not openai_api_key:
        print("DATABASE_URL and OPENAI_API_KEY environment variables are required")
        return
    
    try:
        # Initialize components
        vector_store = PGVectorStore(database_url)
        pipeline = DocumentIngestionPipeline(
            vector_store=vector_store,
            openai_api_key=openai_api_key,
            chunk_size=300,
            overlap_size=50,
            batch_size=1
        )
        
        # Create a test document
        test_doc_data = {
            "title": "Test Embedding Document",
            "content": "This is a test document to verify that embeddings are stored correctly in the PostgreSQL database with PGVector extension. The document contains medical information about chronic kidney disease and its management.",
            "publication_date": "2023-12-08",
            "specialty": "nephrology",
            "evidence_level": "case_report",
            "authors": ["Test Author"],
            "journal": "Test Journal",
            "word_count": 35
        }
        
        # Validate and convert document
        document = pipeline.validate_and_convert_document(test_doc_data)
        print(f"Created document: {document.title}")
        
        # Process into chunks
        chunks = pipeline.document_processor.process_document(document)
        print(f"Created {len(chunks)} chunks")
        
        # Ingest the document
        success = pipeline.ingest_document_with_chunks(document, chunks)
        
        if success:
            print("Document ingested successfully!")
            
            # Verify embedding storage
            with vector_store.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT 
                            id,
                            content,
                            embedding,
                            pg_typeof(embedding) as embedding_type
                        FROM chunks
                        WHERE content LIKE '%test document%'
                        ORDER BY created_at DESC
                        LIMIT 1
                    """)
                    
                    result = cur.fetchone()
                    
                    if result:
                        print(f"\nEmbedding verification:")
                        print(f"Chunk ID: {result['id']}")
                        print(f"Content: {result['content'][:100]}...")
                        print(f"Embedding type: {result['embedding_type']}")
                        print(f"Embedding length: {len(result['embedding'])}")
                        print(f"Embedding data type: {type(result['embedding'])}")
                        print(f"First 5 embedding values: {result['embedding'][:5]}")
                        
                        if len(result['embedding']) == 1536:
                            print("✓ Embedding dimension is correct!")
                        else:
                            print(f"✗ Embedding dimension is incorrect: {len(result['embedding'])} (expected 1536)")
                    else:
                        print("No test chunk found")
        else:
            print("Document ingestion failed!")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_single_ingestion()
#!/usr/bin/env python3
"""
Demonstration script for the document ingestion pipeline.

This script shows the complete ingestion workflow:
1. Loading documents from JSON files
2. Processing documents into chunks
3. Generating embeddings using OpenAI API
4. Storing documents and chunks in PostgreSQL with PGVector
5. Verifying search vector population
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.pgvector_store import PGVectorStore
from src.ingestion_pipeline import DocumentIngestionPipeline, ChunkingStrategy


def demo_ingestion():
    """Demonstrate the complete ingestion pipeline."""
    
    print("=" * 60)
    print("NEPHROLOGY KNOWLEDGE RAG - INGESTION PIPELINE DEMO")
    print("=" * 60)
    
    # Load environment variables
    load_dotenv()
    
    database_url = os.getenv("DATABASE_URL")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    
    if not database_url:
        print("❌ DATABASE_URL environment variable is required")
        return
    
    if not openai_api_key:
        print("❌ OPENAI_API_KEY environment variable is required")
        return
    
    try:
        print("\n1. CONNECTING TO DATABASE")
        print("-" * 30)
        
        # Initialize PGVector store
        vector_store = PGVectorStore(database_url)
        
        # Check database health
        if vector_store.health_check():
            print("✓ Database connection successful")
            print("✓ Tables exist and PGVector extension is enabled")
        else:
            print("❌ Database health check failed")
            return
        
        print("\n2. INITIALIZING INGESTION PIPELINE")
        print("-" * 40)
        
        # Initialize ingestion pipeline
        pipeline = DocumentIngestionPipeline(
            vector_store=vector_store,
            openai_api_key=openai_api_key,
            chunk_size=300,
            overlap_size=50,
            batch_size=3,
            max_retries=3,
            retry_delay=1.0
        )
        
        print("✓ Pipeline initialized with:")
        print(f"  - Chunk size: 300 tokens")
        print(f"  - Overlap: 50 tokens")
        print(f"  - Batch size: 3 chunks")
        print(f"  - Strategy: Fixed-size chunking")
        
        print("\n3. CHECKING CURRENT DATABASE STATE")
        print("-" * 40)
        
        with vector_store.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) as count FROM documents")
                doc_count_before = cur.fetchone()['count']
                
                cur.execute("SELECT COUNT(*) as count FROM chunks")
                chunk_count_before = cur.fetchone()['count']
        
        print(f"Documents in database: {doc_count_before}")
        print(f"Chunks in database: {chunk_count_before}")
        
        print("\n4. LOADING SAMPLE DOCUMENTS")
        print("-" * 35)
        
        # Load a few sample documents
        data_dir = "data"
        documents = pipeline.load_documents_from_directory(data_dir)
        
        # Take only first 3 documents for demo
        sample_docs = documents[:3]
        
        print(f"✓ Loaded {len(sample_docs)} sample documents:")
        for i, doc in enumerate(sample_docs, 1):
            print(f"  {i}. {doc['title']}")
            print(f"     Specialty: {doc.get('specialty', 'N/A')}")
            print(f"     Evidence: {doc.get('evidence_level', 'N/A')}")
            print(f"     Words: {doc.get('word_count', 'N/A')}")
        
        print("\n5. PROCESSING DOCUMENTS INTO CHUNKS")
        print("-" * 45)
        
        # Validate and convert documents
        validated_docs = []
        for doc_data in sample_docs:
            try:
                document = pipeline.validate_and_convert_document(doc_data)
                validated_docs.append(document)
            except Exception as e:
                print(f"❌ Failed to validate document: {e}")
        
        # Process documents into chunks
        processed_docs = pipeline.process_document_batch(
            validated_docs, 
            ChunkingStrategy.FIXED_SIZE
        )
        
        total_chunks = sum(len(chunks) for _, chunks in processed_docs)
        print(f"✓ Processed {len(processed_docs)} documents into {total_chunks} chunks")
        
        for document, chunks in processed_docs:
            print(f"  - {document.title}: {len(chunks)} chunks")
        
        print("\n6. GENERATING EMBEDDINGS AND STORING DATA")
        print("-" * 50)
        
        successful_ingestions = 0
        
        for i, (document, chunks) in enumerate(processed_docs, 1):
            print(f"\nProcessing document {i}/{len(processed_docs)}: {document.title}")
            
            if pipeline.ingest_document_with_chunks(document, chunks):
                successful_ingestions += 1
                print(f"✓ Successfully ingested with {len(chunks)} chunks")
            else:
                print(f"❌ Failed to ingest document")
        
        print(f"\n✓ Successfully ingested {successful_ingestions}/{len(processed_docs)} documents")
        
        print("\n7. VERIFYING SEARCH VECTOR POPULATION")
        print("-" * 45)
        
        if pipeline.verify_search_vector_population():
            print("✓ Search vectors populated correctly by database trigger")
        else:
            print("❌ Search vector population verification failed")
        
        print("\n8. FINAL DATABASE STATE")
        print("-" * 30)
        
        with vector_store.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) as count FROM documents")
                doc_count_after = cur.fetchone()['count']
                
                cur.execute("SELECT COUNT(*) as count FROM chunks")
                chunk_count_after = cur.fetchone()['count']
                
                cur.execute("SELECT COUNT(*) as count FROM chunks WHERE embedding IS NOT NULL")
                embedding_count = cur.fetchone()['count']
        
        print(f"Documents: {doc_count_before} → {doc_count_after} (+{doc_count_after - doc_count_before})")
        print(f"Chunks: {chunk_count_before} → {chunk_count_after} (+{chunk_count_after - chunk_count_before})")
        print(f"Embeddings: {embedding_count}")
        
        print("\n9. TESTING SEARCH FUNCTIONALITY")
        print("-" * 40)
        
        with vector_store.get_connection() as conn:
            with conn.cursor() as cur:
                # Test full-text search
                cur.execute("""
                    SELECT content, ts_rank(search_vector, plainto_tsquery('english', 'kidney')) as rank
                    FROM chunks
                    WHERE search_vector @@ plainto_tsquery('english', 'kidney')
                    ORDER BY rank DESC
                    LIMIT 2
                """)
                
                search_results = cur.fetchall()
                
                if search_results:
                    print("✓ Full-text search working:")
                    for result in search_results:
                        print(f"  - {result['content'][:80]}... (rank: {result['rank']:.4f})")
                else:
                    print("❌ No full-text search results found")
        
        print("\n" + "=" * 60)
        print("INGESTION PIPELINE DEMO COMPLETED SUCCESSFULLY!")
        print("=" * 60)
        print("\nThe system is now ready for:")
        print("• Hybrid search (BM25 + vector similarity)")
        print("• Parent document retrieval")
        print("• Metadata filtering")
        print("• RAG query processing")
        
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    demo_ingestion()
#!/usr/bin/env python3
"""
Verification script for document ingestion.

This script verifies that documents and chunks were properly ingested into the
PostgreSQL database with PGVector embeddings and that search vectors are populated.
"""

import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.pgvector_store import PGVectorStore


def verify_ingestion(vector_store: PGVectorStore) -> bool:
    """
    Verify that ingestion completed successfully.
    
    Args:
        vector_store: PGVectorStore instance
        
    Returns:
        True if verification passes, False otherwise
    """
    logger = logging.getLogger(__name__)
    
    try:
        with vector_store.get_connection() as conn:
            with conn.cursor() as cur:
                # Check document count
                cur.execute("SELECT COUNT(*) as count FROM documents")
                doc_count = cur.fetchone()['count']
                logger.info(f"Documents in database: {doc_count}")
                
                # Check chunk count
                cur.execute("SELECT COUNT(*) as count FROM chunks")
                chunk_count = cur.fetchone()['count']
                logger.info(f"Chunks in database: {chunk_count}")
                
                # Check embeddings
                cur.execute("SELECT COUNT(*) as count FROM chunks WHERE embedding IS NOT NULL")
                embedding_count = cur.fetchone()['count']
                logger.info(f"Chunks with embeddings: {embedding_count}")
                
                # Check search vectors
                cur.execute("SELECT COUNT(*) as count FROM chunks WHERE search_vector IS NOT NULL")
                search_vector_count = cur.fetchone()['count']
                logger.info(f"Chunks with search vectors: {search_vector_count}")
                
                # Get sample document info
                cur.execute("""
                    SELECT title, specialty, evidence_level, word_count
                    FROM documents
                    ORDER BY created_at
                    LIMIT 5
                """)
                sample_docs = cur.fetchall()
                
                logger.info("Sample documents:")
                for doc in sample_docs:
                    logger.info(f"   - {doc['title']} ({doc['specialty']}, {doc['evidence_level']}, {doc['word_count']} words)")
                
                # Get chunk statistics
                cur.execute("""
                    SELECT 
                        AVG(token_count) as avg_tokens,
                        MIN(token_count) as min_tokens,
                        MAX(token_count) as max_tokens
                    FROM chunks
                """)
                chunk_stats = cur.fetchone()
                
                if chunk_stats['avg_tokens']:
                    logger.info(f"Chunk statistics:")
                    logger.info(f"   - Average tokens: {chunk_stats['avg_tokens']:.1f}")
                    logger.info(f"   - Min tokens: {chunk_stats['min_tokens']}")
                    logger.info(f"   - Max tokens: {chunk_stats['max_tokens']}")
                
                # Verify data integrity
                success = True
                
                if doc_count == 0:
                    logger.error("No documents found in database")
                    success = False
                
                if chunk_count == 0:
                    logger.error("No chunks found in database")
                    success = False
                
                if embedding_count != chunk_count:
                    logger.error(f"Embedding count mismatch: {embedding_count} embeddings vs {chunk_count} chunks")
                    success = False
                
                if search_vector_count != chunk_count:
                    logger.error(f"Search vector count mismatch: {search_vector_count} search vectors vs {chunk_count} chunks")
                    success = False
                
                # Test a sample embedding
                cur.execute("""
                    SELECT embedding
                    FROM chunks
                    WHERE embedding IS NOT NULL
                    LIMIT 1
                """)
                sample_embedding = cur.fetchone()
                
                if sample_embedding:
                    embedding_dim = len(sample_embedding['embedding'])
                    if embedding_dim != 1536:
                        logger.error(f"Incorrect embedding dimension: {embedding_dim} (expected 1536)")
                        success = False
                    else:
                        logger.info(f"Embedding dimension correct: {embedding_dim}")
                
                # Test search vector functionality
                cur.execute("""
                    SELECT content, search_vector
                    FROM chunks
                    WHERE search_vector @@ plainto_tsquery('english', 'kidney')
                    LIMIT 1
                """)
                search_test = cur.fetchone()
                
                if search_test:
                    logger.info("Search vector functionality working")
                else:
                    logger.warning("No results for search vector test query")
                
                return success
                
    except Exception as e:
        logger.error(f"Verification failed: {e}")
        return False


def main():
    """Main function to run verification."""
    
    # Load environment variables
    load_dotenv()
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    
    # Get database URL
    database_url = os.getenv("DATABASE_URL")
    
    if not database_url:
        logger.error("DATABASE_URL environment variable is required")
        return 1
    
    try:
        logger.info("Starting ingestion verification...")
        
        # Initialize vector store
        vector_store = PGVectorStore(database_url)
        
        # Run verification
        if verify_ingestion(vector_store):
            logger.info("Ingestion verification passed!")
            return 0
        else:
            logger.error("Ingestion verification failed!")
            return 1
            
    except Exception as e:
        logger.error(f"Verification error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
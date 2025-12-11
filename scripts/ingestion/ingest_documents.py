#!/usr/bin/env python3
"""
Document ingestion script for the Nephrology Knowledge RAG system.

This script provides a simple interface to run the document ingestion pipeline,
loading sample documents from the data/ folder and ingesting them into PostgreSQL
with PGVector embeddings.

Usage:
    python ingest_documents.py [options]

Example:
    python ingest_documents.py --data-dir data --verbose
"""

import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.ingestion_pipeline import DocumentIngestionPipeline, ChunkingStrategy
from src.pgvector_store import PGVectorStore


def main():
    """Main function to run document ingestion."""
    
    # Load environment variables from .env file
    load_dotenv()
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler('ingestion.log')
        ]
    )
    
    logger = logging.getLogger(__name__)
    
    # Check required environment variables
    database_url = os.getenv("DATABASE_URL")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    
    if not database_url:
        logger.error("DATABASE_URL environment variable is required")
        logger.error("Please set it in your .env file or environment")
        return 1
    
    if not openai_api_key:
        logger.error("OPENAI_API_KEY environment variable is required")
        logger.error("Please set it in your .env file or environment")
        return 1
    
    # Configuration
    data_dir = "data"
    chunk_size = 300
    overlap_size = 50
    batch_size = 5  # Smaller batch size to be respectful to OpenAI API
    strategy = ChunkingStrategy.FIXED_SIZE
    
    logger.info("Starting Nephrology Knowledge RAG Document Ingestion")
    logger.info(f"Data directory: {data_dir}")
    logger.info(f"Chunk size: {chunk_size} tokens")
    logger.info(f"Overlap size: {overlap_size} tokens")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Strategy: {strategy.value}")
    
    try:
        # Initialize PGVector store
        logger.info("Connecting to PostgreSQL database...")
        vector_store = PGVectorStore(database_url)
        
        # Verify database health
        if not vector_store.health_check():
            logger.error("Database health check failed")
            logger.error("Please ensure PostgreSQL is running and tables are created")
            return 1
        
        logger.info("Database connection successful")
        
        # Initialize ingestion pipeline
        logger.info("Initializing ingestion pipeline...")
        pipeline = DocumentIngestionPipeline(
            vector_store=vector_store,
            openai_api_key=openai_api_key,
            chunk_size=chunk_size,
            overlap_size=overlap_size,
            batch_size=batch_size,
            max_retries=3,
            retry_delay=1.0
        )
        
        # Run ingestion
        logger.info("Starting document ingestion...")
        results = pipeline.run_ingestion(data_dir, strategy)
        
        # Display results
        if results["success"]:
            logger.info("Ingestion completed successfully!")
            logger.info("Final Statistics:")
            logger.info(f"   Documents loaded: {results['documents_loaded']}")
            logger.info(f"   Documents valid: {results['documents_valid']}")
            logger.info(f"   Documents processed: {results['documents_processed']}")
            logger.info(f"   Documents ingested: {results['documents_ingested']}")
            logger.info(f"   Chunks created: {results['chunks_created']}")
            logger.info(f"   Chunks inserted: {results['chunks_inserted']}")
            logger.info(f"   Embeddings generated: {results['embeddings_generated']}")
            logger.info(f"   Errors: {results['errors']}")
            logger.info(f"   Duration: {results['duration_seconds']:.1f} seconds")
            logger.info(f"   Chunks per second: {results['chunks_per_second']:.2f}")
            
            if results.get("search_vector_populated"):
                logger.info("Search vectors populated correctly by database trigger")
            else:
                logger.warning("Search vector population verification failed")
            
            logger.info("Ready for hybrid search queries!")
            return 0
            
        else:
            logger.error("Ingestion failed!")
            logger.error(f"Error: {results.get('error', 'Unknown error')}")
            if 'statistics' in results:
                stats = results['statistics']
                logger.error(f"Partial statistics: {stats}")
            return 1
            
    except KeyboardInterrupt:
        logger.info("Ingestion interrupted by user")
        return 1
        
    except Exception as e:
        logger.error(f"Unexpected error during ingestion: {e}")
        logger.exception("Full traceback:")
        return 1


if __name__ == "__main__":
    exit(main())
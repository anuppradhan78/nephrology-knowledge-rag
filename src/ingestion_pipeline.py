"""
Document ingestion pipeline for the Nephrology Knowledge RAG system.

This module provides the DocumentIngestionPipeline class that handles:
- Loading sample documents from the data/ folder
- Generating embeddings for document chunks using OpenAI API
- Inserting parent documents and chunks into PostgreSQL
- Progress tracking for batch ingestion
- Verification of search vector population
"""

import json
import os
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, date
import openai
from tqdm import tqdm

try:
    from .models import Document, Chunk
    from .pgvector_store import PGVectorStore, PGVectorStoreError
    from .document_processor import DocumentProcessor, ChunkingStrategy
except ImportError:
    # Fallback for direct execution
    from models import Document, Chunk
    from pgvector_store import PGVectorStore, PGVectorStoreError
    from document_processor import DocumentProcessor, ChunkingStrategy

# Set up logging
logger = logging.getLogger(__name__)


class IngestionError(Exception):
    """Custom exception for ingestion pipeline errors."""
    pass


class DocumentIngestionPipeline:
    """
    Pipeline for ingesting documents into the RAG system.
    
    This class handles the complete ingestion workflow:
    1. Loading documents from JSON files
    2. Processing documents into chunks
    3. Generating embeddings using OpenAI API
    4. Storing documents and chunks in PostgreSQL
    5. Progress tracking and error handling
    """
    
    def __init__(
        self,
        vector_store: PGVectorStore,
        openai_api_key: str,
        chunk_size: int = 300,
        overlap_size: int = 50,
        batch_size: int = 10,
        max_retries: int = 3,
        retry_delay: float = 1.0
    ):
        """
        Initialize the ingestion pipeline.
        
        Args:
            vector_store: PGVectorStore instance for database operations
            openai_api_key: OpenAI API key for generating embeddings
            chunk_size: Target size for chunks in tokens
            overlap_size: Number of tokens to overlap between chunks
            batch_size: Number of chunks to process in each batch
            max_retries: Maximum number of retries for failed operations
            retry_delay: Delay between retries in seconds
        """
        self.vector_store = vector_store
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        
        # Initialize OpenAI client
        self.openai_client = openai.OpenAI(api_key=openai_api_key)
        
        # Initialize document processor
        self.document_processor = DocumentProcessor(
            chunk_size=chunk_size,
            overlap_size=overlap_size
        )
        
        # Statistics tracking
        self.stats = {
            "documents_processed": 0,
            "documents_inserted": 0,
            "chunks_created": 0,
            "chunks_inserted": 0,
            "embeddings_generated": 0,
            "errors": 0,
            "start_time": None,
            "end_time": None
        }
    
    def load_documents_from_directory(self, data_dir: str) -> List[Dict[str, Any]]:
        """
        Load all JSON documents from the specified directory.
        
        Args:
            data_dir: Path to directory containing JSON document files
            
        Returns:
            List of document dictionaries loaded from JSON files
            
        Raises:
            IngestionError: If directory doesn't exist or no documents found
        """
        data_path = Path(data_dir)
        
        if not data_path.exists():
            raise IngestionError(f"Data directory does not exist: {data_dir}")
        
        if not data_path.is_dir():
            raise IngestionError(f"Path is not a directory: {data_dir}")
        
        # Find all JSON files (excluding sample_documents.json which might be a collection)
        json_files = list(data_path.glob("doc_*.json"))
        
        if not json_files:
            raise IngestionError(f"No document JSON files found in {data_dir}")
        
        documents = []
        
        for json_file in sorted(json_files):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    doc_data = json.load(f)
                    documents.append(doc_data)
                    logger.info(f"Loaded document from {json_file.name}")
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse JSON file {json_file}: {e}")
                self.stats["errors"] += 1
            except Exception as e:
                logger.error(f"Failed to load document from {json_file}: {e}")
                self.stats["errors"] += 1
        
        logger.info(f"Successfully loaded {len(documents)} documents from {data_dir}")
        return documents
    
    def validate_and_convert_document(self, doc_data: Dict[str, Any]) -> Document:
        """
        Validate and convert raw document data to Document model.
        
        Args:
            doc_data: Raw document data from JSON
            
        Returns:
            Validated Document instance
            
        Raises:
            IngestionError: If document validation fails
        """
        try:
            # Make a copy to avoid modifying the original
            doc_copy = doc_data.copy()
            
            # Remove the 'id' field if it exists - let Pydantic generate a new UUID
            if 'id' in doc_copy:
                del doc_copy['id']
            
            # Convert publication_date string to date object if needed
            if isinstance(doc_copy.get('publication_date'), str):
                doc_copy['publication_date'] = datetime.fromisoformat(
                    doc_copy['publication_date']
                ).date()
            
            # Create Document instance (this will validate the data)
            document = Document(**doc_copy)
            return document
            
        except Exception as e:
            raise IngestionError(f"Document validation failed: {e}")
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for text using OpenAI API with retry logic.
        
        Args:
            text: Text to generate embedding for
            
        Returns:
            List of floats representing the embedding vector
            
        Raises:
            IngestionError: If embedding generation fails after retries
        """
        for attempt in range(self.max_retries):
            try:
                response = self.openai_client.embeddings.create(
                    model="text-embedding-ada-002",
                    input=text
                )
                
                embedding = response.data[0].embedding
                self.stats["embeddings_generated"] += 1
                return embedding
                
            except openai.RateLimitError as e:
                logger.warning(f"Rate limit hit, attempt {attempt + 1}/{self.max_retries}: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))  # Exponential backoff
                else:
                    raise IngestionError(f"Rate limit exceeded after {self.max_retries} attempts")
            
            except openai.APIError as e:
                logger.error(f"OpenAI API error, attempt {attempt + 1}/{self.max_retries}: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    raise IngestionError(f"OpenAI API error after {self.max_retries} attempts: {e}")
            
            except Exception as e:
                logger.error(f"Unexpected error generating embedding: {e}")
                raise IngestionError(f"Embedding generation failed: {e}")
    
    def process_document_batch(
        self, 
        documents: List[Document],
        strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE
    ) -> List[Tuple[Document, List[Chunk]]]:
        """
        Process a batch of documents into chunks.
        
        Args:
            documents: List of documents to process
            strategy: Chunking strategy to use
            
        Returns:
            List of tuples containing (document, chunks)
        """
        processed_docs = []
        
        for document in documents:
            try:
                # Process document into chunks
                chunks = self.document_processor.process_document(document, strategy)
                processed_docs.append((document, chunks))
                
                self.stats["documents_processed"] += 1
                self.stats["chunks_created"] += len(chunks)
                
                logger.info(f"Processed document '{document.title}' into {len(chunks)} chunks")
                
            except Exception as e:
                logger.error(f"Failed to process document '{document.title}': {e}")
                self.stats["errors"] += 1
        
        return processed_docs
    
    def ingest_document_with_chunks(
        self, 
        document: Document, 
        chunks: List[Chunk]
    ) -> bool:
        """
        Ingest a single document and its chunks into the database.
        
        Args:
            document: Document to insert
            chunks: List of chunks to insert
            
        Returns:
            True if successful, False otherwise
        """
        try:
            # Insert parent document first
            document_id = self.vector_store.insert_document({
                'title': document.title,
                'content': document.content,
                'publication_date': document.publication_date,
                'specialty': document.specialty,
                'evidence_level': document.evidence_level,
                'source_url': document.source_url,
                'authors': document.authors,
                'journal': document.journal,
                'doi': document.doi,
                'word_count': document.word_count
            })
            
            self.stats["documents_inserted"] += 1
            logger.info(f"Inserted document '{document.title}' with ID: {document_id}")
            
            # Process chunks in batches to avoid overwhelming the API
            chunk_batches = [
                chunks[i:i + self.batch_size] 
                for i in range(0, len(chunks), self.batch_size)
            ]
            
            for batch_idx, chunk_batch in enumerate(chunk_batches):
                logger.info(f"Processing chunk batch {batch_idx + 1}/{len(chunk_batches)} "
                           f"for document '{document.title}'")
                
                # Generate embeddings for batch
                for chunk in tqdm(chunk_batch, desc=f"Generating embeddings (batch {batch_idx + 1})"):
                    try:
                        # Generate embedding for chunk content
                        embedding = self.generate_embedding(chunk.content)
                        
                        # Insert chunk with embedding
                        chunk_id = self.vector_store.insert_chunk({
                            'document_id': document_id,
                            'content': chunk.content,
                            'chunk_index': chunk.chunk_index,
                            'token_count': chunk.token_count,
                            'embedding': embedding
                        })
                        
                        self.stats["chunks_inserted"] += 1
                        
                    except Exception as e:
                        logger.error(f"Failed to insert chunk {chunk.chunk_index}: {e}")
                        self.stats["errors"] += 1
                        return False
                
                # Small delay between batches to be respectful to the API
                if batch_idx < len(chunk_batches) - 1:
                    time.sleep(0.5)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to ingest document '{document.title}': {e}")
            self.stats["errors"] += 1
            return False
    
    def verify_search_vector_population(self, sample_size: int = 5) -> bool:
        """
        Verify that search_vector is automatically populated by database trigger.
        
        Args:
            sample_size: Number of chunks to sample for verification
            
        Returns:
            True if search vectors are populated, False otherwise
        """
        try:
            with self.vector_store.get_connection() as conn:
                with conn.cursor() as cur:
                    # Get a sample of chunks to verify search_vector population
                    cur.execute("""
                        SELECT id, content, search_vector
                        FROM chunks
                        WHERE search_vector IS NOT NULL
                        LIMIT %s
                    """, (sample_size,))
                    
                    results = cur.fetchall()
                    
                    if len(results) == 0:
                        logger.error("No chunks found with populated search_vector")
                        return False
                    
                    # Check that search_vector is not empty for each result
                    for result in results:
                        if not result['search_vector']:
                            logger.error(f"Empty search_vector found for chunk {result['id']}")
                            return False
                    
                    logger.info(f"Verified search_vector population for {len(results)} chunks")
                    return True
                    
        except Exception as e:
            logger.error(f"Failed to verify search_vector population: {e}")
            return False
    
    def run_ingestion(
        self, 
        data_dir: str,
        strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE
    ) -> Dict[str, Any]:
        """
        Run the complete document ingestion pipeline.
        
        Args:
            data_dir: Directory containing JSON document files
            strategy: Chunking strategy to use
            
        Returns:
            Dictionary containing ingestion statistics and results
        """
        self.stats["start_time"] = datetime.now()
        logger.info("Starting document ingestion pipeline...")
        
        try:
            # Load documents from directory
            logger.info(f"Loading documents from {data_dir}...")
            raw_documents = self.load_documents_from_directory(data_dir)
            
            # Validate and convert documents
            logger.info("Validating and converting documents...")
            documents = []
            for doc_data in raw_documents:
                try:
                    document = self.validate_and_convert_document(doc_data)
                    documents.append(document)
                except IngestionError as e:
                    logger.error(f"Skipping invalid document: {e}")
                    self.stats["errors"] += 1
            
            if not documents:
                raise IngestionError("No valid documents to process")
            
            # Process documents into chunks
            logger.info(f"Processing {len(documents)} documents into chunks...")
            processed_docs = self.process_document_batch(documents, strategy)
            
            if not processed_docs:
                raise IngestionError("No documents were successfully processed")
            
            # Ingest documents and chunks
            logger.info("Ingesting documents and chunks into database...")
            successful_ingestions = 0
            
            for document, chunks in tqdm(processed_docs, desc="Ingesting documents"):
                if self.ingest_document_with_chunks(document, chunks):
                    successful_ingestions += 1
                else:
                    logger.error(f"Failed to ingest document: {document.title}")
            
            # Verify search vector population
            logger.info("Verifying search vector population...")
            search_vector_ok = self.verify_search_vector_population()
            
            # Calculate final statistics
            self.stats["end_time"] = datetime.now()
            duration = (self.stats["end_time"] - self.stats["start_time"]).total_seconds()
            
            # Prepare results
            results = {
                "success": successful_ingestions > 0,
                "documents_loaded": len(raw_documents),
                "documents_valid": len(documents),
                "documents_processed": self.stats["documents_processed"],
                "documents_ingested": successful_ingestions,
                "chunks_created": self.stats["chunks_created"],
                "chunks_inserted": self.stats["chunks_inserted"],
                "embeddings_generated": self.stats["embeddings_generated"],
                "errors": self.stats["errors"],
                "search_vector_populated": search_vector_ok,
                "duration_seconds": duration,
                "chunks_per_second": self.stats["chunks_inserted"] / duration if duration > 0 else 0
            }
            
            # Log final results
            logger.info("Ingestion pipeline completed!")
            logger.info(f"Results: {json.dumps(results, indent=2, default=str)}")
            
            return results
            
        except Exception as e:
            self.stats["end_time"] = datetime.now()
            logger.error(f"Ingestion pipeline failed: {e}")
            
            return {
                "success": False,
                "error": str(e),
                "statistics": self.stats
            }
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get current ingestion statistics.
        
        Returns:
            Dictionary containing current statistics
        """
        return self.stats.copy()


def main():
    """
    Main function for running the ingestion pipeline as a standalone script.
    """
    import argparse
    from dotenv import load_dotenv
    
    # Load environment variables
    load_dotenv()
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Ingest documents into Nephrology RAG system")
    parser.add_argument(
        "--data-dir", 
        default="data",
        help="Directory containing JSON document files (default: data)"
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=300,
        help="Target chunk size in tokens (default: 300)"
    )
    parser.add_argument(
        "--overlap-size",
        type=int,
        default=50,
        help="Overlap size between chunks in tokens (default: 50)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Batch size for processing chunks (default: 10)"
    )
    parser.add_argument(
        "--strategy",
        choices=["fixed_size", "semantic"],
        default="fixed_size",
        help="Chunking strategy to use (default: fixed_size)"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging"
    )
    
    args = parser.parse_args()
    
    # Set up logging
    log_level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Get required environment variables
    database_url = os.getenv("DATABASE_URL")
    openai_api_key = os.getenv("OPENAI_API_KEY")
    
    if not database_url:
        logger.error("DATABASE_URL environment variable is required")
        return 1
    
    if not openai_api_key:
        logger.error("OPENAI_API_KEY environment variable is required")
        return 1
    
    try:
        # Initialize components
        vector_store = PGVectorStore(database_url)
        
        # Convert strategy string to enum
        strategy = ChunkingStrategy.SEMANTIC if args.strategy == "semantic" else ChunkingStrategy.FIXED_SIZE
        
        # Initialize ingestion pipeline
        pipeline = DocumentIngestionPipeline(
            vector_store=vector_store,
            openai_api_key=openai_api_key,
            chunk_size=args.chunk_size,
            overlap_size=args.overlap_size,
            batch_size=args.batch_size
        )
        
        # Run ingestion
        results = pipeline.run_ingestion(args.data_dir, strategy)
        
        if results["success"]:
            print("✅ Ingestion completed successfully!")
            print(f"📊 Ingested {results['documents_ingested']} documents with {results['chunks_inserted']} chunks")
            print(f"⚡ Generated {results['embeddings_generated']} embeddings in {results['duration_seconds']:.1f}s")
            if results.get("search_vector_populated"):
                print("✅ Search vectors populated correctly")
            else:
                print("⚠️  Search vector population verification failed")
            return 0
        else:
            print("❌ Ingestion failed!")
            print(f"Error: {results.get('error', 'Unknown error')}")
            return 1
            
    except Exception as e:
        logger.error(f"Failed to run ingestion pipeline: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
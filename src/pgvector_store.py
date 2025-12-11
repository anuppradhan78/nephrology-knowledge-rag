"""
PGVectorStore - PostgreSQL with PGVector for document storage and retrieval.

This module provides the core database interface for the Nephrology Knowledge RAG system,
handling document and chunk storage with vector embeddings and full-text search capabilities.
"""

import psycopg2
from psycopg2.extras import RealDictCursor
import numpy as np
from typing import List, Dict, Any, Optional
import uuid
import logging
from contextlib import contextmanager
import time

# Import pgvector for proper vector handling
try:
    from pgvector.psycopg2 import register_vector
except ImportError:
    register_vector = None

# Set up logging
logger = logging.getLogger(__name__)


class PGVectorStoreError(Exception):
    """Custom exception for PGVectorStore operations."""
    pass


class PGVectorStore:
    """PostgreSQL with PGVector for document storage and retrieval.
    
    This class provides methods for:
    - Database connection management
    - Table creation and schema setup
    - Document insertion with metadata
    - Chunk insertion with embeddings
    - Error handling and retry logic
    """
    
    def __init__(self, connection_string: str):
        """Initialize PGVectorStore with database connection string.
        
        Args:
            connection_string: PostgreSQL connection string
                Format: postgresql://user:password@host:port/database
        """
        self.connection_string = connection_string
        self.embedding_dimension = 1536  # OpenAI ada-002 embedding dimension
        
        # Test connection on initialization
        try:
            with self.get_connection() as conn:
                logger.info("Successfully connected to PostgreSQL database")
        except Exception as e:
            logger.error(f"Failed to connect to database: {e}")
            raise PGVectorStoreError(f"Database connection failed: {e}")
    
    @contextmanager
    def get_connection(self):
        """Get database connection with proper cursor factory and error handling.
        
        Returns:
            psycopg2.connection: Database connection with RealDictCursor factory
            
        Raises:
            PGVectorStoreError: If connection fails
        """
        conn = None
        try:
            conn = psycopg2.connect(
                self.connection_string,
                cursor_factory=RealDictCursor
            )
            # Set autocommit to False for transaction control
            conn.autocommit = False
            
            # Register pgvector types if available
            if register_vector:
                register_vector(conn)
            
            yield conn
        except psycopg2.OperationalError as e:
            logger.error(f"Database operational error: {e}")
            raise PGVectorStoreError(f"Database connection error: {e}")
        except psycopg2.Error as e:
            logger.error(f"Database error: {e}")
            raise PGVectorStoreError(f"Database error: {e}")
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            raise PGVectorStoreError(f"Unexpected database error: {e}")
        finally:
            if conn:
                conn.close()
    
    def create_tables(self):
        """Create database tables and indexes using the schema.
        
        This method executes the complete schema creation including:
        - PGVector extension
        - Documents and chunks tables
        - Indexes for performance
        - Triggers for automatic search vector updates
        
        Raises:
            PGVectorStoreError: If table creation fails
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    logger.info("Creating database schema...")
                    
                    # Enable PGVector extension
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    logger.info("PGVector extension enabled")
                    
                    # Create documents table
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS documents (
                            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                            title TEXT NOT NULL,
                            content TEXT NOT NULL,
                            publication_date DATE,
                            specialty TEXT,
                            evidence_level TEXT,
                            source_url TEXT,
                            authors TEXT[],
                            journal TEXT,
                            doi TEXT,
                            word_count INTEGER,
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        )
                    """)
                    logger.info("Documents table created")
                    
                    # Create chunks table
                    cur.execute(f"""
                        CREATE TABLE IF NOT EXISTS chunks (
                            id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                            document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                            content TEXT NOT NULL,
                            chunk_index INTEGER NOT NULL,
                            token_count INTEGER,
                            embedding vector({self.embedding_dimension}),
                            search_vector tsvector,
                            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                        )
                    """)
                    logger.info("Chunks table created")
                    
                    # Create indexes for documents table
                    indexes = [
                        "CREATE INDEX IF NOT EXISTS idx_documents_specialty ON documents(specialty)",
                        "CREATE INDEX IF NOT EXISTS idx_documents_publication_date ON documents(publication_date)",
                        "CREATE INDEX IF NOT EXISTS idx_documents_evidence_level ON documents(evidence_level)",
                        "CREATE INDEX IF NOT EXISTS idx_documents_created_at ON documents(created_at)"
                    ]
                    
                    for index_sql in indexes:
                        cur.execute(index_sql)
                    
                    logger.info("Document indexes created")
                    
                    # Create indexes for chunks table
                    chunk_indexes = [
                        "CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id)",
                        "CREATE INDEX IF NOT EXISTS idx_chunks_chunk_index ON chunks(chunk_index)",
                        """CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw 
                           ON chunks USING hnsw (embedding vector_cosine_ops)
                           WITH (m = 16, ef_construction = 64)""",
                        """CREATE INDEX IF NOT EXISTS idx_chunks_search_vector_gin 
                           ON chunks USING gin(search_vector)"""
                    ]
                    
                    for index_sql in chunk_indexes:
                        cur.execute(index_sql)
                    
                    logger.info("Chunk indexes created")
                    
                    # Create function to update search vector
                    cur.execute("""
                        CREATE OR REPLACE FUNCTION update_search_vector()
                        RETURNS TRIGGER AS $$
                        BEGIN
                            NEW.search_vector := to_tsvector('english', NEW.content);
                            RETURN NEW;
                        END;
                        $$ LANGUAGE plpgsql
                    """)
                    
                    # Create trigger for automatic search vector updates
                    cur.execute("DROP TRIGGER IF EXISTS chunks_search_vector_update ON chunks")
                    cur.execute("""
                        CREATE TRIGGER chunks_search_vector_update
                            BEFORE INSERT OR UPDATE ON chunks
                            FOR EACH ROW
                            EXECUTE FUNCTION update_search_vector()
                    """)
                    
                    # Create function to update updated_at timestamp
                    cur.execute("""
                        CREATE OR REPLACE FUNCTION update_updated_at_column()
                        RETURNS TRIGGER AS $$
                        BEGIN
                            NEW.updated_at = CURRENT_TIMESTAMP;
                            RETURN NEW;
                        END;
                        $$ LANGUAGE plpgsql
                    """)
                    
                    # Create trigger for updated_at on documents
                    cur.execute("DROP TRIGGER IF EXISTS documents_updated_at ON documents")
                    cur.execute("""
                        CREATE TRIGGER documents_updated_at
                            BEFORE UPDATE ON documents
                            FOR EACH ROW
                            EXECUTE FUNCTION update_updated_at_column()
                    """)
                    
                    logger.info("Triggers created")
                    
                    # Commit all changes
                    conn.commit()
                    logger.info("Database schema creation completed successfully")
                    
        except Exception as e:
            logger.error(f"Failed to create tables: {e}")
            raise PGVectorStoreError(f"Table creation failed: {e}")
    
    def insert_document(self, document: Dict[str, Any]) -> uuid.UUID:
        """Insert document with metadata and return document ID.
        
        Args:
            document: Dictionary containing document data with keys:
                - title (str): Document title
                - content (str): Document content
                - publication_date (datetime, optional): Publication date
                - specialty (str, optional): Medical specialty
                - evidence_level (str, optional): Evidence level
                - source_url (str, optional): Source URL
                - authors (List[str], optional): List of authors
                - journal (str, optional): Journal name
                - doi (str, optional): DOI
                - word_count (int, optional): Word count
        
        Returns:
            uuid.UUID: The ID of the inserted document
            
        Raises:
            PGVectorStoreError: If document insertion fails
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    # Validate required fields
                    if not document.get('title'):
                        raise ValueError("Document title is required")
                    if not document.get('content'):
                        raise ValueError("Document content is required")
                    
                    # Calculate word count if not provided
                    word_count = document.get('word_count')
                    if word_count is None:
                        word_count = len(document['content'].split())
                    
                    cur.execute("""
                        INSERT INTO documents 
                        (title, content, publication_date, specialty, evidence_level, 
                         source_url, authors, journal, doi, word_count)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING id
                    """, (
                        document['title'],
                        document['content'],
                        document.get('publication_date'),
                        document.get('specialty'),
                        document.get('evidence_level'),
                        document.get('source_url'),
                        document.get('authors', []),
                        document.get('journal'),
                        document.get('doi'),
                        word_count
                    ))
                    
                    result = cur.fetchone()
                    document_id = result['id']
                    
                    # Commit the transaction
                    conn.commit()
                    
                    logger.info(f"Document inserted successfully with ID: {document_id}")
                    return document_id
                    
        except ValueError as e:
            logger.error(f"Document validation error: {e}")
            raise PGVectorStoreError(f"Document validation failed: {e}")
        except Exception as e:
            logger.error(f"Failed to insert document: {e}")
            raise PGVectorStoreError(f"Document insertion failed: {e}")
    
    def insert_chunk(self, chunk: Dict[str, Any]) -> uuid.UUID:
        """Insert chunk with embedding and return chunk ID.
        
        Args:
            chunk: Dictionary containing chunk data with keys:
                - document_id (uuid.UUID): Parent document ID
                - content (str): Chunk content
                - chunk_index (int): Position within parent document
                - token_count (int): Number of tokens in chunk
                - embedding (List[float]): Vector embedding
        
        Returns:
            uuid.UUID: The ID of the inserted chunk
            
        Raises:
            PGVectorStoreError: If chunk insertion fails
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    # Validate required fields
                    if not chunk.get('document_id'):
                        raise ValueError("Document ID is required")
                    if not chunk.get('content'):
                        raise ValueError("Chunk content is required")
                    if chunk.get('chunk_index') is None:
                        raise ValueError("Chunk index is required")
                    
                    # Validate embedding if provided
                    embedding = chunk.get('embedding')
                    if embedding is not None:
                        if not isinstance(embedding, (list, np.ndarray)):
                            raise ValueError("Embedding must be a list or numpy array")
                        if len(embedding) != self.embedding_dimension:
                            raise ValueError(f"Embedding dimension must be {self.embedding_dimension}")
                        
                        # Convert numpy array to list if needed
                        if isinstance(embedding, np.ndarray):
                            embedding = embedding.tolist()
                    
                    # Calculate token count if not provided (rough approximation)
                    token_count = chunk.get('token_count')
                    if token_count is None:
                        # Rough approximation: 1 token ≈ 4 characters
                        token_count = len(chunk['content']) // 4
                    
                    cur.execute("""
                        INSERT INTO chunks 
                        (document_id, content, chunk_index, token_count, embedding)
                        VALUES (%s, %s, %s, %s, %s)
                        RETURNING id
                    """, (
                        chunk['document_id'],
                        chunk['content'],
                        chunk['chunk_index'],
                        token_count,
                        embedding
                    ))
                    
                    result = cur.fetchone()
                    chunk_id = result['id']
                    
                    # Commit the transaction
                    conn.commit()
                    
                    logger.info(f"Chunk inserted successfully with ID: {chunk_id}")
                    return chunk_id
                    
        except ValueError as e:
            logger.error(f"Chunk validation error: {e}")
            raise PGVectorStoreError(f"Chunk validation failed: {e}")
        except Exception as e:
            logger.error(f"Failed to insert chunk: {e}")
            raise PGVectorStoreError(f"Chunk insertion failed: {e}")
    
    def get_document(self, document_id: uuid.UUID) -> Optional[Dict[str, Any]]:
        """Retrieve a document by ID.
        
        Args:
            document_id: UUID of the document to retrieve
            
        Returns:
            Dictionary containing document data or None if not found
            
        Raises:
            PGVectorStoreError: If retrieval fails
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT id, title, content, publication_date, specialty, 
                               evidence_level, source_url, authors, journal, doi, 
                               word_count, created_at, updated_at
                        FROM documents 
                        WHERE id = %s
                    """, (document_id,))
                    
                    result = cur.fetchone()
                    return dict(result) if result else None
                    
        except Exception as e:
            logger.error(f"Failed to retrieve document {document_id}: {e}")
            raise PGVectorStoreError(f"Document retrieval failed: {e}")
    
    def get_chunks_by_document(self, document_id: uuid.UUID) -> List[Dict[str, Any]]:
        """Retrieve all chunks for a document.
        
        Args:
            document_id: UUID of the parent document
            
        Returns:
            List of dictionaries containing chunk data
            
        Raises:
            PGVectorStoreError: If retrieval fails
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT id, document_id, content, chunk_index, token_count, 
                               embedding, created_at
                        FROM chunks 
                        WHERE document_id = %s
                        ORDER BY chunk_index
                    """, (document_id,))
                    
                    results = cur.fetchall()
                    return [dict(result) for result in results]
                    
        except Exception as e:
            logger.error(f"Failed to retrieve chunks for document {document_id}: {e}")
            raise PGVectorStoreError(f"Chunk retrieval failed: {e}")
    
    def health_check(self) -> bool:
        """Check if the database connection and tables are working.
        
        Returns:
            bool: True if healthy, False otherwise
        """
        try:
            with self.get_connection() as conn:
                with conn.cursor() as cur:
                    # Check if tables exist
                    cur.execute("""
                        SELECT EXISTS (
                            SELECT FROM information_schema.tables 
                            WHERE table_name = 'documents'
                        )
                    """)
                    result = cur.fetchone()
                    documents_exists = result['exists'] if result else False
                    
                    cur.execute("""
                        SELECT EXISTS (
                            SELECT FROM information_schema.tables 
                            WHERE table_name = 'chunks'
                        )
                    """)
                    result = cur.fetchone()
                    chunks_exists = result['exists'] if result else False
                    
                    # Check if PGVector extension is available
                    cur.execute("""
                        SELECT EXISTS (
                            SELECT FROM pg_extension 
                            WHERE extname = 'vector'
                        )
                    """)
                    result = cur.fetchone()
                    vector_exists = result['exists'] if result else False
                    
                    return documents_exists and chunks_exists and vector_exists
                    
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return False
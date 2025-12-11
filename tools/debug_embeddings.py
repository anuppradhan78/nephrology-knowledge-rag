#!/usr/bin/env python3
"""
Debug script to check embedding storage in the database.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.pgvector_store import PGVectorStore


def debug_embeddings():
    """Debug embedding storage."""
    
    # Load environment variables
    load_dotenv()
    
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("DATABASE_URL environment variable is required")
        return
    
    try:
        vector_store = PGVectorStore(database_url)
        
        with vector_store.get_connection() as conn:
            with conn.cursor() as cur:
                # Check embedding storage
                cur.execute("""
                    SELECT 
                        id,
                        content,
                        embedding,
                        pg_typeof(embedding) as embedding_type
                    FROM chunks
                    WHERE embedding IS NOT NULL
                    LIMIT 1
                """)
                
                result = cur.fetchone()
                
                if result:
                    print(f"Chunk ID: {result['id']}")
                    print(f"Content: {result['content'][:100]}...")
                    print(f"Embedding type: {result['embedding_type']}")
                    print(f"Embedding (first 10 values): {result['embedding'][:10]}")
                    print(f"Embedding length: {len(result['embedding'])}")
                    print(f"Embedding data type: {type(result['embedding'])}")
                else:
                    print("No chunks with embeddings found")
                    
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    debug_embeddings()
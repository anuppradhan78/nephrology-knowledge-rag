#!/usr/bin/env python3
"""
Test script for PGVectorStore implementation.

This script tests the basic functionality of the PGVectorStore class
including connection, table creation, and data insertion.
"""

import os
import sys
import uuid
from datetime import datetime
from dotenv import load_dotenv

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from pgvector_store import PGVectorStore, PGVectorStoreError

def test_pgvector_store():
    """Test PGVectorStore functionality."""
    
    # Load environment variables
    load_dotenv()
    
    # Get database URL from environment
    database_url = os.getenv('DATABASE_URL')
    if not database_url:
        print("ERROR: DATABASE_URL environment variable not set")
        print("Please set DATABASE_URL in your .env file")
        return False
    
    try:
        print("Testing PGVectorStore implementation...")
        print("=" * 50)
        
        # Test 1: Initialize PGVectorStore
        print("1. Testing initialization...")
        store = PGVectorStore(database_url)
        print("✓ PGVectorStore initialized successfully")
        
        # Test 2: Create tables
        print("\n2. Testing table creation...")
        store.create_tables()
        print("✓ Tables created successfully")
        
        # Test 3: Health check
        print("\n3. Testing health check...")
        is_healthy = store.health_check()
        if is_healthy:
            print("✓ Health check passed")
        else:
            print("✗ Health check failed")
            return False
        
        # Test 4: Insert document
        print("\n4. Testing document insertion...")
        sample_document = {
            'title': 'Test Nephrology Document',
            'content': 'This is a test document about chronic kidney disease management. It contains information about treatment options, dietary restrictions, and monitoring protocols for CKD patients.',
            'publication_date': datetime(2023, 1, 15).date(),
            'specialty': 'nephrology',
            'evidence_level': 'systematic_review',
            'source_url': 'https://example.com/test-doc',
            'authors': ['Dr. Test Author', 'Dr. Another Author'],
            'journal': 'Test Nephrology Journal',
            'doi': '10.1000/test.doi'
        }
        
        document_id = store.insert_document(sample_document)
        print(f"✓ Document inserted with ID: {document_id}")
        
        # Test 5: Insert chunk
        print("\n5. Testing chunk insertion...")
        sample_chunk = {
            'document_id': document_id,
            'content': 'Chronic kidney disease (CKD) is a progressive condition that requires careful management.',
            'chunk_index': 0,
            'token_count': 15,
            'embedding': [0.1] * 1536  # Mock embedding vector
        }
        
        chunk_id = store.insert_chunk(sample_chunk)
        print(f"✓ Chunk inserted with ID: {chunk_id}")
        
        # Test 6: Retrieve document
        print("\n6. Testing document retrieval...")
        retrieved_doc = store.get_document(document_id)
        if retrieved_doc and retrieved_doc['title'] == sample_document['title']:
            print("✓ Document retrieved successfully")
        else:
            print("✗ Document retrieval failed")
            return False
        
        # Test 7: Retrieve chunks
        print("\n7. Testing chunk retrieval...")
        chunks = store.get_chunks_by_document(document_id)
        if chunks and len(chunks) == 1:
            print("✓ Chunks retrieved successfully")
        else:
            print("✗ Chunk retrieval failed")
            return False
        
        print("\n" + "=" * 50)
        print("All tests passed! ✓")
        print("PGVectorStore implementation is working correctly.")
        return True
        
    except PGVectorStoreError as e:
        print(f"\n✗ PGVectorStore error: {e}")
        return False
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        return False

if __name__ == "__main__":
    success = test_pgvector_store()
    sys.exit(0 if success else 1)
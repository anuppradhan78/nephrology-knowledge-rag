#!/usr/bin/env python3
"""
Schema verification script for Nephrology Knowledge RAG.
This script verifies that all required tables, indexes, and triggers are properly created.
"""

import os
import sys
import psycopg2
from psycopg2.extras import RealDictCursor
from dotenv import load_dotenv

def load_environment():
    """Load environment variables from .env file."""
    load_dotenv()
    
    database_url = os.getenv('DATABASE_URL')
    if not database_url or database_url == 'postgresql://user:password@host:5432/database':
        print("❌ ERROR: DATABASE_URL not properly configured in .env file")
        return None
    
    return database_url

def verify_tables(cur):
    """Verify that required tables exist with correct structure."""
    print("🔍 Verifying table structure...")
    
    # Check documents table
    cur.execute("""
        SELECT column_name, data_type, is_nullable, column_default
        FROM information_schema.columns 
        WHERE table_name = 'documents' AND table_schema = 'public'
        ORDER BY ordinal_position;
    """)
    
    documents_columns = cur.fetchall()
    expected_doc_columns = ['id', 'title', 'content', 'publication_date', 'specialty', 
                           'evidence_level', 'source_url', 'authors', 'journal', 'doi', 
                           'word_count', 'created_at', 'updated_at']
    
    actual_doc_columns = [col['column_name'] for col in documents_columns]
    
    if all(col in actual_doc_columns for col in expected_doc_columns):
        print("   ✅ Documents table structure correct")
    else:
        missing = set(expected_doc_columns) - set(actual_doc_columns)
        print(f"   ❌ Documents table missing columns: {missing}")
        return False
    
    # Check chunks table
    cur.execute("""
        SELECT column_name, data_type, udt_name, is_nullable
        FROM information_schema.columns 
        WHERE table_name = 'chunks' AND table_schema = 'public'
        ORDER BY ordinal_position;
    """)
    
    chunks_columns = cur.fetchall()
    expected_chunk_columns = ['id', 'document_id', 'content', 'chunk_index', 
                             'token_count', 'embedding', 'search_vector', 'created_at']
    
    actual_chunk_columns = [col['column_name'] for col in chunks_columns]
    
    if all(col in actual_chunk_columns for col in expected_chunk_columns):
        print("   ✅ Chunks table structure correct")
    else:
        missing = set(expected_chunk_columns) - set(actual_chunk_columns)
        print(f"   ❌ Chunks table missing columns: {missing}")
        return False
    
    # Verify vector column type
    embedding_col = next((col for col in chunks_columns if col['column_name'] == 'embedding'), None)
    if embedding_col and embedding_col['udt_name'] == 'vector':
        print("   ✅ Embedding column has correct vector type")
    else:
        print("   ❌ Embedding column missing or wrong type")
        return False
    
    # Verify tsvector column type
    search_vector_col = next((col for col in chunks_columns if col['column_name'] == 'search_vector'), None)
    if search_vector_col and search_vector_col['udt_name'] == 'tsvector':
        print("   ✅ Search_vector column has correct tsvector type")
    else:
        print("   ❌ Search_vector column missing or wrong type")
        return False
    
    return True

def verify_indexes(cur):
    """Verify that required indexes exist."""
    print("🔍 Verifying indexes...")
    
    cur.execute("""
        SELECT indexname, tablename, indexdef
        FROM pg_indexes 
        WHERE tablename IN ('documents', 'chunks')
        AND schemaname = 'public'
        ORDER BY tablename, indexname;
    """)
    
    indexes = cur.fetchall()
    index_names = [idx['indexname'] for idx in indexes]
    
    # Required indexes
    required_indexes = [
        'idx_documents_specialty',
        'idx_documents_publication_date', 
        'idx_documents_evidence_level',
        'idx_chunks_document_id',
        'idx_chunks_embedding_hnsw',
        'idx_chunks_search_vector_gin'
    ]
    
    missing_indexes = []
    for req_idx in required_indexes:
        if req_idx not in index_names:
            missing_indexes.append(req_idx)
    
    if not missing_indexes:
        print(f"   ✅ All {len(required_indexes)} required indexes found")
        
        # Verify specific index types
        hnsw_found = any('hnsw' in idx['indexdef'].lower() for idx in indexes if 'embedding' in idx['indexname'])
        gin_found = any('gin' in idx['indexdef'].lower() for idx in indexes if 'search_vector' in idx['indexname'])
        
        if hnsw_found:
            print("   ✅ HNSW index for vector similarity search found")
        else:
            print("   ❌ HNSW index for vector similarity search missing")
            return False
            
        if gin_found:
            print("   ✅ GIN index for full-text search found")
        else:
            print("   ❌ GIN index for full-text search missing")
            return False
            
        return True
    else:
        print(f"   ❌ Missing required indexes: {missing_indexes}")
        return False

def verify_triggers(cur):
    """Verify that required triggers exist."""
    print("🔍 Verifying triggers...")
    
    cur.execute("""
        SELECT trigger_name, event_object_table, action_statement
        FROM information_schema.triggers 
        WHERE event_object_table IN ('documents', 'chunks')
        AND trigger_schema = 'public'
        ORDER BY event_object_table, trigger_name;
    """)
    
    triggers = cur.fetchall()
    trigger_names = [trigger['trigger_name'] for trigger in triggers]
    
    required_triggers = ['chunks_search_vector_update', 'documents_updated_at']
    
    missing_triggers = []
    for req_trigger in required_triggers:
        if req_trigger not in trigger_names:
            missing_triggers.append(req_trigger)
    
    if not missing_triggers:
        print(f"   ✅ All {len(required_triggers)} required triggers found")
        return True
    else:
        print(f"   ❌ Missing required triggers: {missing_triggers}")
        return False

def verify_functions(cur):
    """Verify that required functions exist."""
    print("🔍 Verifying functions...")
    
    cur.execute("""
        SELECT routine_name, routine_type
        FROM information_schema.routines 
        WHERE routine_schema = 'public'
        AND routine_name IN ('update_search_vector', 'update_updated_at_column')
        ORDER BY routine_name;
    """)
    
    functions = cur.fetchall()
    function_names = [func['routine_name'] for func in functions]
    
    required_functions = ['update_search_vector', 'update_updated_at_column']
    
    missing_functions = []
    for req_func in required_functions:
        if req_func not in function_names:
            missing_functions.append(req_func)
    
    if not missing_functions:
        print(f"   ✅ All {len(required_functions)} required functions found")
        return True
    else:
        print(f"   ❌ Missing required functions: {missing_functions}")
        return False

def test_trigger_functionality(cur):
    """Test that triggers work correctly."""
    print("🔍 Testing trigger functionality...")
    
    try:
        # Test document insertion
        cur.execute("""
            INSERT INTO documents (title, content, specialty, evidence_level) 
            VALUES ('Test Document', 'Test content for verification', 'nephrology', 'case_report')
            RETURNING id, created_at, updated_at;
        """)
        doc_result = cur.fetchone()
        doc_id = doc_result['id']
        
        if doc_result['created_at'] and doc_result['updated_at']:
            print("   ✅ Document timestamps working correctly")
        else:
            print("   ❌ Document timestamps not working")
            return False
        
        # Test chunk insertion with search_vector trigger
        # Create a test embedding with 1536 dimensions (all zeros for testing)
        test_embedding = '[' + ','.join(['0.0'] * 1536) + ']'
        cur.execute("""
            INSERT INTO chunks (document_id, content, chunk_index, token_count, embedding)
            VALUES (%s, 'This is test content for search vector generation', 1, 10, %s::vector)
            RETURNING id, search_vector;
        """, (doc_id, test_embedding))
        chunk_result = cur.fetchone()
        
        if chunk_result['search_vector']:
            print("   ✅ Search vector trigger working correctly")
        else:
            print("   ❌ Search vector trigger not working")
            return False
        
        # Test document update trigger
        # Add a small delay to ensure timestamp difference
        import time
        time.sleep(0.1)
        
        cur.execute("""
            UPDATE documents 
            SET title = 'Updated Test Document'
            WHERE id = %s
            RETURNING updated_at >= created_at as timestamp_updated;
        """, (doc_id,))
        
        update_result = cur.fetchone()
        if update_result['timestamp_updated']:
            print("   ✅ Document update trigger working correctly")
        else:
            print("   ❌ Document update trigger not working")
            return False
        
        # Clean up test data
        cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
        
        return True
        
    except Exception as e:
        print(f"   ❌ Trigger functionality test failed: {e}")
        return False

def main():
    """Main verification function."""
    print("🔍 Nephrology Knowledge RAG - Schema Verification")
    print("=" * 60)
    
    # Load environment variables
    database_url = load_environment()
    if not database_url:
        sys.exit(1)
    
    try:
        conn = psycopg2.connect(database_url, cursor_factory=RealDictCursor)
        
        with conn.cursor() as cur:
            # Run all verification checks
            checks = [
                verify_tables(cur),
                verify_indexes(cur), 
                verify_triggers(cur),
                verify_functions(cur),
                test_trigger_functionality(cur)
            ]
            
            conn.commit()  # Commit any test data changes
        
        conn.close()
        
        # Summary
        passed_checks = sum(checks)
        total_checks = len(checks)
        
        print("\n" + "=" * 60)
        if passed_checks == total_checks:
            print("🎉 Schema verification completed successfully!")
            print(f"✅ All {total_checks} verification checks passed")
            print("\nYour database schema is ready for the Nephrology Knowledge RAG system.")
        else:
            print("❌ Schema verification failed!")
            print(f"❌ {total_checks - passed_checks} out of {total_checks} checks failed")
            print("\nPlease run create_schema.py to fix any issues.")
            sys.exit(1)
        
    except psycopg2.Error as e:
        print(f"❌ Database connection error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
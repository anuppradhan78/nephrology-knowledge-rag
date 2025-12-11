#!/usr/bin/env python3
"""
Database schema creation script for Nephrology Knowledge RAG.
This script creates the required tables, indexes, and triggers for the RAG system.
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
        print("Please run setup_database.py first to configure your database connection.")
        return None
    
    return database_url

def create_schema(database_url):
    """Create the complete database schema."""
    try:
        print("🔄 Creating database schema for Nephrology Knowledge RAG...")
        
        # Read the schema file
        schema_file = os.path.join(os.path.dirname(__file__), 'schema.sql')
        if not os.path.exists(schema_file):
            print(f"❌ Schema file not found: {schema_file}")
            return False
        
        with open(schema_file, 'r') as f:
            schema_sql = f.read()
        
        conn = psycopg2.connect(database_url, cursor_factory=RealDictCursor)
        
        with conn.cursor() as cur:
            print("   📋 Executing schema creation script...")
            
            # Execute the schema creation script
            cur.execute(schema_sql)
            conn.commit()
            
            print("   ✅ Schema script executed successfully")
            
            # Verify tables were created
            print("   🔍 Verifying table creation...")
            cur.execute("""
                SELECT table_name, 
                       (SELECT COUNT(*) FROM information_schema.columns 
                        WHERE table_name = t.table_name AND table_schema = 'public') as column_count
                FROM information_schema.tables t
                WHERE table_schema = 'public' 
                AND table_name IN ('documents', 'chunks')
                ORDER BY table_name;
            """)
            
            tables = cur.fetchall()
            if len(tables) == 2:
                print("   ✅ Tables created successfully:")
                for table in tables:
                    print(f"      - {table['table_name']} ({table['column_count']} columns)")
            else:
                print(f"   ❌ Expected 2 tables, found {len(tables)}")
                return False
            
            # Verify indexes were created
            print("   🔍 Verifying index creation...")
            cur.execute("""
                SELECT indexname, tablename
                FROM pg_indexes 
                WHERE tablename IN ('documents', 'chunks')
                AND indexname LIKE 'idx_%'
                ORDER BY tablename, indexname;
            """)
            
            indexes = cur.fetchall()
            print(f"   ✅ Created {len(indexes)} indexes:")
            for idx in indexes:
                print(f"      - {idx['indexname']} on {idx['tablename']}")
            
            # Verify triggers were created
            print("   🔍 Verifying trigger creation...")
            cur.execute("""
                SELECT trigger_name, event_object_table
                FROM information_schema.triggers 
                WHERE event_object_table IN ('documents', 'chunks')
                ORDER BY event_object_table, trigger_name;
            """)
            
            triggers = cur.fetchall()
            print(f"   ✅ Created {len(triggers)} triggers:")
            for trigger in triggers:
                print(f"      - {trigger['trigger_name']} on {trigger['event_object_table']}")
            
            # Verify PGVector extension and vector column
            print("   🔍 Verifying PGVector integration...")
            cur.execute("""
                SELECT column_name, data_type, udt_name
                FROM information_schema.columns 
                WHERE table_name = 'chunks' 
                AND column_name = 'embedding';
            """)
            
            vector_column = cur.fetchone()
            if vector_column and vector_column['udt_name'] == 'vector':
                print("   ✅ PGVector integration verified (embedding column with vector type)")
            else:
                print("   ❌ PGVector integration failed - embedding column not found or wrong type")
                return False
            
            # Test the search_vector trigger
            print("   🔍 Testing search_vector trigger...")
            cur.execute("""
                INSERT INTO documents (title, content, specialty) 
                VALUES ('Test Document', 'This is a test document for nephrology research.', 'nephrology')
                RETURNING id;
            """)
            doc_id = cur.fetchone()['id']
            
            # Create a test embedding with 1536 dimensions (all zeros for testing)
            test_embedding = '[' + ','.join(['0.0'] * 1536) + ']'
            cur.execute("""
                INSERT INTO chunks (document_id, content, chunk_index, token_count, embedding)
                VALUES (%s, 'Test chunk content for search functionality.', 1, 10, %s::vector)
                RETURNING id, search_vector IS NOT NULL as has_search_vector;
            """, (doc_id, test_embedding))
            chunk_result = cur.fetchone()
            
            if chunk_result['has_search_vector']:
                print("   ✅ Search vector trigger working correctly")
            else:
                print("   ❌ Search vector trigger not working")
                return False
            
            # Clean up test data
            cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
            conn.commit()
            
        conn.close()
        return True
        
    except psycopg2.Error as e:
        print(f"❌ Database error: {e}")
        return False
    except FileNotFoundError as e:
        print(f"❌ Schema file not found: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def main():
    """Main function to create the database schema."""
    print("🗄️  Nephrology Knowledge RAG - Database Schema Creation")
    print("=" * 60)
    
    # Load environment variables
    database_url = load_environment()
    if not database_url:
        sys.exit(1)
    
    # Create the schema
    if not create_schema(database_url):
        print("\n❌ Schema creation failed!")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("🎉 Database schema created successfully!")
    print("\nSchema includes:")
    print("📋 Tables:")
    print("   - documents: Store original nephrology literature with metadata")
    print("   - chunks: Store text segments with embeddings for search")
    print("🔍 Indexes:")
    print("   - Metadata indexes: specialty, publication_date, evidence_level")
    print("   - HNSW index: Fast vector similarity search")
    print("   - GIN index: Full-text search capabilities")
    print("⚡ Triggers:")
    print("   - Auto-update search_vector for full-text search")
    print("   - Auto-update updated_at timestamps")
    print("\nNext step: Implement the PGVectorStore class (Task 4)")

if __name__ == "__main__":
    main()
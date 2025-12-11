#!/usr/bin/env python3
"""
Database setup script for PostgreSQL with PGVector extension.
This script will:
1. Test database connection
2. Enable PGVector extension
3. Verify the setup is working correctly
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
        print("\n" + "="*60)
        print("🔧 SETUP REQUIRED: PostgreSQL Database Configuration")
        print("="*60)
        print("\nYou need to set up a PostgreSQL database with PGVector extension.")
        print("Please choose one of the following options:\n")
        
        print("📋 OPTION 1: Neon (Recommended - Free tier available)")
        print("   1. Go to https://neon.tech")
        print("   2. Create a free account and new project")
        print("   3. Copy your connection string from the dashboard")
        print("   4. Update DATABASE_URL in your .env file\n")
        
        print("📋 OPTION 2: Supabase (Free tier available)")
        print("   1. Go to https://supabase.com")
        print("   2. Create a free account and new project")
        print("   3. Go to Settings > Database")
        print("   4. Copy the connection string")
        print("   5. Update DATABASE_URL in your .env file\n")
        
        print("📋 OPTION 3: Local PostgreSQL (Development only)")
        print("   1. Install PostgreSQL locally")
        print("   2. Install PGVector extension")
        print("   3. Use: postgresql://postgres:password@localhost:5432/postgres\n")
        
        print("📖 For detailed instructions, see: DATABASE_SETUP_GUIDE.md")
        print("\n" + "="*60)
        print("After setting up your database, update your .env file:")
        print("DATABASE_URL=postgresql://your_username:your_password@your_host:5432/your_database")
        print("="*60)
        return None
    
    return database_url

def test_database_connection(database_url):
    """Test basic database connection."""
    try:
        print("🔄 Testing database connection...")
        conn = psycopg2.connect(database_url, cursor_factory=RealDictCursor)
        
        with conn.cursor() as cur:
            cur.execute("SELECT version();")
            version = cur.fetchone()
            print(f"✅ Database connection successful!")
            print(f"   PostgreSQL version: {version['version']}")
        
        conn.close()
        return True
        
    except psycopg2.OperationalError as e:
        print(f"❌ Database connection failed: {e}")
        print("\nTroubleshooting tips:")
        print("1. Verify your DATABASE_URL is correct")
        print("2. Check if your database server is running")
        print("3. Ensure your IP is whitelisted (for cloud databases)")
        print("4. Verify username/password are correct")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def enable_pgvector_extension(database_url):
    """Enable PGVector extension on the database."""
    try:
        print("🔄 Enabling PGVector extension...")
        conn = psycopg2.connect(database_url, cursor_factory=RealDictCursor)
        
        with conn.cursor() as cur:
            # Check if extension already exists
            cur.execute("""
                SELECT EXISTS(
                    SELECT 1 FROM pg_extension WHERE extname = 'vector'
                );
            """)
            extension_exists = cur.fetchone()['exists']
            
            if extension_exists:
                print("✅ PGVector extension already enabled")
            else:
                # Enable the extension
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                conn.commit()
                print("✅ PGVector extension enabled successfully")
        
        conn.close()
        return True
        
    except psycopg2.Error as e:
        print(f"❌ Failed to enable PGVector extension: {e}")
        print("\nTroubleshooting tips:")
        print("1. Ensure your database supports the vector extension")
        print("2. For Neon: PGVector should be available by default")
        print("3. For Supabase: Enable the vector extension in the dashboard")
        print("4. Check if you have sufficient privileges")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def test_pgvector_functionality(database_url):
    """Test basic PGVector functionality."""
    try:
        print("🔄 Testing PGVector functionality...")
        conn = psycopg2.connect(database_url, cursor_factory=RealDictCursor)
        
        with conn.cursor() as cur:
            # Create a temporary table to test vector operations
            cur.execute("""
                CREATE TEMP TABLE test_vectors (
                    id SERIAL PRIMARY KEY,
                    embedding vector(3)
                );
            """)
            
            # Insert test vectors
            cur.execute("""
                INSERT INTO test_vectors (embedding) VALUES 
                ('[1,2,3]'::vector),
                ('[4,5,6]'::vector);
            """)
            
            # Test vector similarity search
            cur.execute("""
                SELECT id, embedding, embedding <-> '[1,2,3]'::vector as distance
                FROM test_vectors
                ORDER BY embedding <-> '[1,2,3]'::vector;
            """)
            
            results = cur.fetchall()
            print("✅ PGVector functionality test successful!")
            print(f"   Found {len(results)} test vectors with distance calculations")
        
        conn.close()
        return True
        
    except psycopg2.Error as e:
        print(f"❌ PGVector functionality test failed: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def create_database_schema(database_url):
    """Create the database schema for the Nephrology Knowledge RAG system."""
    try:
        print("🔄 Creating database schema...")
        
        # Read the schema file
        schema_file = os.path.join(os.path.dirname(__file__), 'schema.sql')
        if not os.path.exists(schema_file):
            print(f"❌ Schema file not found: {schema_file}")
            return False
        
        with open(schema_file, 'r') as f:
            schema_sql = f.read()
        
        conn = psycopg2.connect(database_url, cursor_factory=RealDictCursor)
        
        with conn.cursor() as cur:
            # Execute the schema creation script
            cur.execute(schema_sql)
            conn.commit()
            
            # Verify tables were created
            cur.execute("""
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public' 
                AND table_name IN ('documents', 'chunks')
                ORDER BY table_name;
            """)
            
            tables = cur.fetchall()
            table_names = [table['table_name'] for table in tables]
            
            if 'documents' in table_names and 'chunks' in table_names:
                print("✅ Database schema created successfully!")
                print(f"   Created tables: {', '.join(table_names)}")
                
                # Verify indexes were created
                cur.execute("""
                    SELECT indexname 
                    FROM pg_indexes 
                    WHERE tablename IN ('documents', 'chunks')
                    AND indexname LIKE 'idx_%'
                    ORDER BY indexname;
                """)
                
                indexes = cur.fetchall()
                index_names = [idx['indexname'] for idx in indexes]
                print(f"   Created indexes: {len(index_names)} indexes")
                
                # Verify triggers were created
                cur.execute("""
                    SELECT trigger_name 
                    FROM information_schema.triggers 
                    WHERE event_object_table IN ('documents', 'chunks')
                    ORDER BY trigger_name;
                """)
                
                triggers = cur.fetchall()
                trigger_names = [trigger['trigger_name'] for trigger in triggers]
                print(f"   Created triggers: {', '.join(trigger_names)}")
                
            else:
                print("❌ Schema creation incomplete - missing required tables")
                return False
        
        conn.close()
        return True
        
    except psycopg2.Error as e:
        print(f"❌ Failed to create database schema: {e}")
        return False
    except FileNotFoundError as e:
        print(f"❌ Schema file not found: {e}")
        return False
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return False

def main():
    """Main setup function."""
    print("🚀 Setting up PostgreSQL with PGVector for Nephrology Knowledge RAG")
    print("=" * 60)
    
    # Load environment variables
    database_url = load_environment()
    if not database_url:
        sys.exit(1)
    
    # Test database connection
    if not test_database_connection(database_url):
        sys.exit(1)
    
    # Enable PGVector extension
    if not enable_pgvector_extension(database_url):
        sys.exit(1)
    
    # Test PGVector functionality
    if not test_pgvector_functionality(database_url):
        sys.exit(1)
    
    # Create database schema
    if not create_database_schema(database_url):
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("🎉 Database setup completed successfully!")
    print("\nNext steps:")
    print("1. Your PostgreSQL database with PGVector is ready")
    print("2. Database schema (tables, indexes, triggers) has been created")
    print("3. You can now proceed with implementing the PGVectorStore class (Task 4)")
    print("4. The connection string is properly configured in your .env file")

if __name__ == "__main__":
    main()
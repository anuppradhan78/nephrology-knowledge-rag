#!/usr/bin/env python3
"""
Verify PGVector extension is available and enabled.
"""

import os
import psycopg2
from dotenv import load_dotenv

def verify_pgvector():
    """Verify PGVector extension is enabled."""
    load_dotenv()
    
    database_url = os.getenv('DATABASE_URL')
    if not database_url:
        print("❌ DATABASE_URL not found in environment variables")
        return False
    
    try:
        print(f"🔄 Connecting to database...")
        conn = psycopg2.connect(database_url)
        
        with conn.cursor() as cur:
            # Check if pgvector extension is available
            cur.execute("""
                SELECT name, default_version, installed_version 
                FROM pg_available_extensions 
                WHERE name = 'vector';
            """)
            result = cur.fetchone()
            
            if result:
                name, default_version, installed_version = result
                print(f"✅ PGVector extension found: {name}")
                print(f"   Default version: {default_version}")
                print(f"   Installed version: {installed_version or 'Not installed'}")
                
                if installed_version:
                    print("✅ PGVector extension is already enabled!")
                else:
                    print("⚠️  PGVector extension is available but not enabled")
                    print("   You may need to run: CREATE EXTENSION vector;")
            else:
                print("❌ PGVector extension not found")
                print("   Make sure your database provider supports PGVector")
                
        conn.close()
        return True
        
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return False

if __name__ == "__main__":
    verify_pgvector()
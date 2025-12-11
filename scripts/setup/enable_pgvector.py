#!/usr/bin/env python3
"""
Enable PGVector extension on the database.
"""

import os
import psycopg2
from dotenv import load_dotenv

def enable_pgvector():
    """Enable PGVector extension."""
    load_dotenv()
    
    database_url = os.getenv('DATABASE_URL')
    if not database_url:
        print("❌ DATABASE_URL not found in environment variables")
        return False
    
    try:
        print(f"🔄 Connecting to database...")
        conn = psycopg2.connect(database_url)
        
        with conn.cursor() as cur:
            # Enable PGVector extension
            print("🔄 Enabling PGVector extension...")
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.commit()
            
            # Verify it's now enabled
            cur.execute("""
                SELECT name, default_version, installed_version 
                FROM pg_available_extensions 
                WHERE name = 'vector';
            """)
            result = cur.fetchone()
            
            if result:
                name, default_version, installed_version = result
                print(f"✅ PGVector extension status: {name}")
                print(f"   Default version: {default_version}")
                print(f"   Installed version: {installed_version}")
                
                if installed_version:
                    print("✅ PGVector extension successfully enabled!")
                else:
                    print("❌ Failed to enable PGVector extension")
                    
        conn.close()
        return True
        
    except Exception as e:
        print(f"❌ Failed to enable extension: {e}")
        return False

if __name__ == "__main__":
    enable_pgvector()
#!/usr/bin/env python3
"""
Simple database connection test script.
Use this to quickly verify your database connection is working.
"""

import os
import psycopg2
from dotenv import load_dotenv

def test_connection():
    """Test database connection with minimal setup."""
    load_dotenv()
    
    database_url = os.getenv('DATABASE_URL')
    if not database_url:
        print("❌ DATABASE_URL not found in environment variables")
        return False
    
    if database_url == 'postgresql://user:password@host:5432/database':
        print("❌ DATABASE_URL is still using placeholder values")
        print("Please update your .env file with actual database credentials")
        return False
    
    try:
        print(f"🔄 Connecting to database...")
        conn = psycopg2.connect(database_url)
        
        with conn.cursor() as cur:
            cur.execute("SELECT 1;")
            result = cur.fetchone()
            
        conn.close()
        print("✅ Database connection successful!")
        return True
        
    except Exception as e:
        print(f"❌ Connection failed: {e}")
        return False

if __name__ == "__main__":
    test_connection()
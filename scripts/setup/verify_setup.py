"""
Verification script to check project setup and dependencies.
Run this script to verify that all dependencies are correctly installed.
"""

import sys

def verify_imports():
    """Verify all required packages can be imported."""
    print("Verifying project setup...\n")
    
    required_packages = [
        ("psycopg2", "PostgreSQL adapter"),
        ("pgvector", "PGVector extension"),
        ("openai", "OpenAI API client"),
        ("tiktoken", "Token counting"),
        ("pydantic", "Data validation"),
        ("numpy", "Numerical operations"),
        ("pytest", "Testing framework"),
        ("langsmith", "LangSmith tracing"),
        ("llama_index", "LlamaIndex RAG framework"),
    ]
    
    failed = []
    
    for package, description in required_packages:
        try:
            __import__(package)
            print(f"✓ {package:20s} - {description}")
        except ImportError as e:
            print(f"✗ {package:20s} - FAILED: {e}")
            failed.append(package)
    
    print("\n" + "="*60)
    
    if failed:
        print(f"\n❌ Setup incomplete. Failed to import: {', '.join(failed)}")
        print("Run: pip install -r requirements.txt")
        return False
    else:
        print("\n✅ All dependencies verified successfully!")
        print("\nProject structure:")
        print("  - src/     : Source code")
        print("  - tests/   : Test files")
        print("  - data/    : Sample documents")
        print("\nNext steps:")
        print("  1. Copy .env.example to .env")
        print("  2. Add your API keys to .env")
        print("  3. Set up PostgreSQL with PGVector (Task 2)")
        return True

if __name__ == "__main__":
    success = verify_imports()
    sys.exit(0 if success else 1)

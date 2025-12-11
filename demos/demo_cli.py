#!/usr/bin/env python3
"""
Interactive CLI Demonstration for Nephrology Knowledge RAG System.

This script provides an interactive command-line interface to demonstrate
the complete RAG pipeline with sample queries, different metadata filters,
and detailed output display including retrieved chunks, parent documents,
generated answers with citations, and timing metrics.

Usage:
    python demo_cli.py
    
Features:
- Interactive query input
- Pre-defined sample queries
- Metadata filtering options
- Detailed result display
- LangSmith trace links
- Performance metrics
- Search-only mode
- Context preview mode
"""

import os
import sys
import logging
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime, date

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    from src.pgvector_store import PGVectorStore
    from src.hybrid_search import HybridSearchEngine
    from src.parent_document_retriever import ParentDocumentRetriever
    from src.llm_generator import LLMGenerator
    from src.rag_orchestrator import NephrologyRAG
    from src.models import SearchFilters, RAGResponse, SearchResult
    from src.langsmith_tracer import get_tracer
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure you're running from the project root directory")
    sys.exit(1)

# Set up logging
logging.basicConfig(
    level=logging.WARNING,  # Reduce noise in CLI
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class NephrologyRAGCLI:
    """Interactive CLI for the Nephrology Knowledge RAG system."""
    
    def __init__(self):
        """Initialize the CLI application."""
        self.rag_system = None
        self.sample_queries = self._get_sample_queries()
        self.running = True
        
    def _get_sample_queries(self) -> List[Dict[str, Any]]:
        """Get predefined sample queries for demonstration."""
        return [
            {
                "id": 1,
                "query": "What are the treatment options for stage 4 CKD?",
                "filters": SearchFilters(specialty="nephrology", max_results=3),
                "description": "CKD treatment options (nephrology specialty)"
            },
            {
                "id": 2,
                "query": "How do you manage hyperkalemia in dialysis patients?",
                "filters": SearchFilters(specialty="dialysis", evidence_level="systematic_review", max_results=5),
                "description": "Hyperkalemia management (dialysis + systematic reviews)"
            },
            {
                "id": 3,
                "query": "What are the cardiovascular risks in chronic kidney disease?",
                "filters": SearchFilters(max_results=4),
                "description": "Cardiovascular risks in CKD (no specialty filter)"
            },
            {
                "id": 4,
                "query": "When should a patient be referred for kidney transplant evaluation?",
                "filters": SearchFilters(specialty="transplant", evidence_level="RCT", max_results=3),
                "description": "Transplant evaluation criteria (transplant + RCT evidence)"
            },
            {
                "id": 5,
                "query": "What are the dietary restrictions for CKD patients?",
                "filters": SearchFilters(specialty="nephrology", date_from=date(2020, 1, 1), max_results=4),
                "description": "CKD dietary restrictions (recent publications since 2020)"
            },
            {
                "id": 6,
                "query": "How do you prevent infections in peritoneal dialysis?",
                "filters": SearchFilters(specialty="dialysis", max_results=3),
                "description": "PD infection prevention (dialysis specialty)"
            },
            {
                "id": 7,
                "query": "What are the complications of hemodialysis access?",
                "filters": SearchFilters(specialty="dialysis", evidence_level="cohort_study", max_results=4),
                "description": "Hemodialysis access complications (cohort studies)"
            },
            {
                "id": 8,
                "query": "How do you manage mineral bone disease in CKD?",
                "filters": SearchFilters(specialty="nephrology", max_results=5),
                "description": "CKD mineral bone disease management"
            }
        ]
    
    def load_environment(self):
        """Load environment variables from .env file."""
        try:
            from dotenv import load_dotenv
            load_dotenv()
            print("✓ Environment variables loaded from .env file")
        except ImportError:
            print("⚠ python-dotenv not available, using system environment variables")
    
    def validate_environment(self) -> bool:
        """Validate required environment variables."""
        required_vars = [
            ("DATABASE_URL", "PostgreSQL connection string"),
            ("OPENAI_API_KEY", "OpenAI API key for embeddings and generation"),
            ("LANGSMITH_API_KEY", "LangSmith API key for tracing (optional)")
        ]
        
        missing_vars = []
        for var, description in required_vars:
            if not os.getenv(var):
                missing_vars.append((var, description))
        
        if missing_vars:
            print("\n❌ Missing required environment variables:")
            for var, description in missing_vars:
                print(f"   {var}: {description}")
            print("\nPlease set these variables in your .env file or environment.")
            return False
        
        print("✓ All required environment variables are set")
        return True
    
    def initialize_rag_system(self) -> bool:
        """Initialize the RAG system components."""
        try:
            print("\n🔧 Initializing RAG system components...")
            
            # Initialize database connection
            database_url = os.getenv("DATABASE_URL")
            print("   • Connecting to PostgreSQL database...")
            vector_store = PGVectorStore(database_url)
            
            # Test database health
            if not vector_store.health_check():
                print("   ❌ Database health check failed")
                return False
            print("   ✓ Database connection established")
            
            # Initialize search engine
            print("   • Initializing hybrid search engine...")
            search_engine = HybridSearchEngine(vector_store)
            print("   ✓ Hybrid search engine ready")
            
            # Initialize document retriever
            print("   • Initializing parent document retriever...")
            document_retriever = ParentDocumentRetriever(vector_store)
            print("   ✓ Parent document retriever ready")
            
            # Initialize LLM generator
            print("   • Initializing LLM generator...")
            llm_generator = LLMGenerator(model="gpt-4o-mini", temperature=0.1)
            print("   ✓ LLM generator ready")
            
            # Initialize RAG orchestrator
            print("   • Creating RAG orchestrator...")
            self.rag_system = NephrologyRAG(
                search_engine=search_engine,
                document_retriever=document_retriever,
                llm_generator=llm_generator
            )
            print("   ✓ RAG orchestrator ready")
            
            # Validate setup
            validation_results = self.rag_system.validate_setup()
            if not all(validation_results.values()):
                print(f"   ⚠ Some components failed validation: {validation_results}")
                print("   Continuing anyway...")
            else:
                print("   ✓ All components validated successfully")
            
            # Check tracing status
            tracer = get_tracer()
            if tracer.is_enabled():
                print(f"   ✓ LangSmith tracing enabled (project: {tracer.project_name})")
            else:
                print("   ⚠ LangSmith tracing disabled (set LANGSMITH_TRACING_V2=true to enable)")
            
            print("\n🎉 RAG system initialization complete!")
            return True
            
        except Exception as e:
            print(f"\n❌ RAG system initialization failed: {e}")
            return False
    
    def display_main_menu(self):
        """Display the main menu options."""
        print("\n" + "="*70)
        print("🧠 NEPHROLOGY KNOWLEDGE RAG - INTERACTIVE DEMO")
        print("="*70)
        print("\nChoose an option:")
        print("  1. Run sample queries")
        print("  2. Enter custom query")
        print("  3. Search-only mode (no generation)")
        print("  4. Context preview mode")
        print("  5. System information")
        print("  6. Help")
        print("  0. Exit")
        print("\n" + "-"*70)
    
    def display_sample_queries(self):
        """Display available sample queries."""
        print("\n📋 SAMPLE QUERIES:")
        print("-" * 50)
        for query in self.sample_queries:
            print(f"  {query['id']}. {query['description']}")
            print(f"     Query: {query['query']}")
            print(f"     Filters: {self._format_filters(query['filters'])}")
            print()
    
    def _format_filters(self, filters: SearchFilters) -> str:
        """Format SearchFilters for display."""
        parts = []
        if filters.specialty:
            parts.append(f"specialty={filters.specialty}")
        if filters.evidence_level:
            parts.append(f"evidence={filters.evidence_level}")
        if filters.date_from:
            parts.append(f"from={filters.date_from}")
        if filters.date_to:
            parts.append(f"to={filters.date_to}")
        parts.append(f"max_results={filters.max_results}")
        return ", ".join(parts) if parts else "none"
    
    def run_sample_queries(self):
        """Run predefined sample queries."""
        self.display_sample_queries()
        
        while True:
            try:
                choice = input("\nEnter query number (1-8), 'all' for all queries, or 'back' to return: ").strip().lower()
                
                if choice == 'back':
                    break
                elif choice == 'all':
                    self._execute_all_sample_queries()
                    break
                else:
                    query_id = int(choice)
                    if 1 <= query_id <= len(self.sample_queries):
                        query_data = self.sample_queries[query_id - 1]
                        self._execute_query(query_data['query'], query_data['filters'], query_data['description'])
                        break
                    else:
                        print(f"Invalid choice. Please enter 1-{len(self.sample_queries)}")
            except ValueError:
                print("Invalid input. Please enter a number, 'all', or 'back'")
    
    def _execute_all_sample_queries(self):
        """Execute all sample queries in sequence."""
        print(f"\n🚀 Executing all {len(self.sample_queries)} sample queries...")
        
        for i, query_data in enumerate(self.sample_queries, 1):
            print(f"\n{'='*70}")
            print(f"QUERY {i}/{len(self.sample_queries)}: {query_data['description']}")
            print(f"{'='*70}")
            
            self._execute_query(query_data['query'], query_data['filters'], query_data['description'])
            
            if i < len(self.sample_queries):
                input("\nPress Enter to continue to next query...")
    
    def run_custom_query(self):
        """Run a custom user query with optional filters."""
        print("\n📝 CUSTOM QUERY MODE")
        print("-" * 30)
        
        # Get query
        query = input("Enter your query: ").strip()
        if not query:
            print("Empty query. Returning to main menu.")
            return
        
        # Get filters
        filters = self._get_custom_filters()
        
        # Execute query
        self._execute_query(query, filters, "Custom Query")
    
    def _get_custom_filters(self) -> SearchFilters:
        """Get custom filters from user input."""
        print("\n🔍 FILTER OPTIONS (press Enter to skip):")
        
        # Specialty filter
        specialty = input("Specialty (nephrology/dialysis/CKD/transplant): ").strip().lower()
        if specialty and specialty not in ['nephrology', 'dialysis', 'ckd', 'transplant']:
            print(f"Invalid specialty '{specialty}', ignoring")
            specialty = None
        
        # Evidence level filter
        evidence_level = input("Evidence level (systematic_review/RCT/cohort_study/case_report): ").strip().lower()
        if evidence_level and evidence_level not in ['systematic_review', 'rct', 'cohort_study', 'case_report']:
            print(f"Invalid evidence level '{evidence_level}', ignoring")
            evidence_level = None
        
        # Date filters
        date_from = None
        date_to = None
        date_from_str = input("Date from (YYYY-MM-DD): ").strip()
        if date_from_str:
            try:
                date_from = datetime.strptime(date_from_str, "%Y-%m-%d").date()
            except ValueError:
                print(f"Invalid date format '{date_from_str}', ignoring")
        
        date_to_str = input("Date to (YYYY-MM-DD): ").strip()
        if date_to_str:
            try:
                date_to = datetime.strptime(date_to_str, "%Y-%m-%d").date()
            except ValueError:
                print(f"Invalid date format '{date_to_str}', ignoring")
        
        # Max results
        max_results = 5
        max_results_str = input("Max results (default 5): ").strip()
        if max_results_str:
            try:
                max_results = int(max_results_str)
                if max_results <= 0 or max_results > 20:
                    print("Max results must be between 1 and 20, using default 5")
                    max_results = 5
            except ValueError:
                print("Invalid number, using default 5")
        
        return SearchFilters(
            specialty=specialty or None,
            evidence_level=evidence_level or None,
            date_from=date_from,
            date_to=date_to,
            max_results=max_results
        )
    
    def _execute_query(self, query: str, filters: SearchFilters, description: str):
        """Execute a RAG query and display results."""
        print(f"\n🔍 Executing: {description}")
        print(f"Query: {query}")
        print(f"Filters: {self._format_filters(filters)}")
        print("\n" + "-" * 50)
        
        try:
            # Execute RAG pipeline
            start_time = time.time()
            response = self.rag_system.query(query=query, filters=filters)
            execution_time = (time.time() - start_time) * 1000
            
            # Display timing metrics
            print(f"\n⏱️  TIMING METRICS:")
            print(f"   Retrieval time: {response.retrieval_time_ms:.2f}ms")
            print(f"   Generation time: {response.generation_time_ms:.2f}ms")
            print(f"   Total pipeline time: {response.total_time_ms:.2f}ms")
            print(f"   End-to-end time: {execution_time:.2f}ms")
            print(f"   Context tokens: {response.context_token_count}")
            
            # Display LangSmith trace if available
            if response.trace_url:
                print(f"\n🔗 LangSmith Trace: {response.trace_url}")
            
            # Display retrieved chunks
            self._display_retrieved_chunks(response.retrieved_chunks)
            
            # Display parent documents
            if response.retrieved_chunks:
                parent_docs = self.rag_system.document_retriever.retrieve_parent_documents(response.retrieved_chunks)
                self._display_parent_documents(parent_docs)
            
            # Display generated answer
            self._display_generated_answer(response.answer)
            
            # Display citations
            self._display_citations(response.citations)
            
            # Display applied filters
            print(f"\n🔧 APPLIED FILTERS:")
            print(f"   {self._format_filters(response.applied_filters)}")
            
        except Exception as e:
            print(f"\n❌ Query execution failed: {e}")
    
    def _display_retrieved_chunks(self, chunks: List[SearchResult]):
        """Display retrieved chunks with scores."""
        print(f"\n📄 RETRIEVED CHUNKS ({len(chunks)} found):")
        print("-" * 40)
        
        for i, chunk in enumerate(chunks, 1):
            print(f"\n{i}. Document: {chunk.document_title}")
            print(f"   Chunk Index: {chunk.chunk_index}")
            
            # Display scores
            scores = []
            if chunk.similarity_score is not None:
                scores.append(f"Similarity: {chunk.similarity_score:.3f}")
            if chunk.bm25_score is not None:
                scores.append(f"BM25: {chunk.bm25_score:.3f}")
            if chunk.combined_score is not None:
                scores.append(f"Combined: {chunk.combined_score:.3f}")
            
            if scores:
                print(f"   Scores: {', '.join(scores)}")
            
            # Display metadata
            metadata = []
            if chunk.specialty:
                metadata.append(f"Specialty: {chunk.specialty}")
            if chunk.evidence_level:
                metadata.append(f"Evidence: {chunk.evidence_level}")
            if chunk.publication_date:
                metadata.append(f"Date: {chunk.publication_date}")
            
            if metadata:
                print(f"   Metadata: {', '.join(metadata)}")
            
            # Display content preview
            content_preview = chunk.content[:200] + "..." if len(chunk.content) > 200 else chunk.content
            print(f"   Content: {content_preview}")
    
    def _display_parent_documents(self, parent_docs: List[Dict[str, Any]]):
        """Display parent documents information."""
        print(f"\n📚 PARENT DOCUMENTS ({len(parent_docs)} found):")
        print("-" * 40)
        
        for i, doc in enumerate(parent_docs, 1):
            print(f"\n{i}. Title: {doc['title']}")
            
            # Display authors
            if doc.get('authors'):
                authors_str = ', '.join(doc['authors'][:3])
                if len(doc['authors']) > 3:
                    authors_str += ' et al.'
                print(f"   Authors: {authors_str}")
            
            # Display journal and date
            if doc.get('journal'):
                print(f"   Journal: {doc['journal']}")
            if doc.get('publication_date'):
                print(f"   Date: {doc['publication_date']}")
            
            # Display metadata
            metadata = []
            if doc.get('specialty'):
                metadata.append(f"Specialty: {doc['specialty']}")
            if doc.get('evidence_level'):
                metadata.append(f"Evidence: {doc['evidence_level']}")
            if doc.get('word_count'):
                metadata.append(f"Words: {doc['word_count']}")
            
            if metadata:
                print(f"   Metadata: {', '.join(metadata)}")
            
            # Display content preview
            content_preview = doc['content'][:300] + "..." if len(doc['content']) > 300 else doc['content']
            print(f"   Content: {content_preview}")
    
    def _display_generated_answer(self, answer: str):
        """Display the generated answer."""
        print(f"\n🤖 GENERATED ANSWER:")
        print("-" * 30)
        print(f"{answer}")
    
    def _display_citations(self, citations: List):
        """Display citations."""
        if not citations:
            print(f"\n📖 CITATIONS: None")
            return
        
        print(f"\n📖 CITATIONS ({len(citations)} found):")
        print("-" * 30)
        
        for i, citation in enumerate(citations, 1):
            print(f"\n{i}. {citation.title}")
            
            if citation.authors:
                authors_str = ', '.join(citation.authors[:3])
                if len(citation.authors) > 3:
                    authors_str += ' et al.'
                print(f"   Authors: {authors_str}")
            
            if citation.journal:
                print(f"   Journal: {citation.journal}")
            
            if citation.publication_date:
                print(f"   Date: {citation.publication_date}")
            
            if citation.doi:
                print(f"   DOI: {citation.doi}")
            
            if citation.source_url:
                print(f"   URL: {citation.source_url}")
    
    def run_search_only(self):
        """Run search-only mode without generation."""
        print("\n🔍 SEARCH-ONLY MODE")
        print("-" * 30)
        
        # Get query
        query = input("Enter your search query: ").strip()
        if not query:
            print("Empty query. Returning to main menu.")
            return
        
        # Get filters
        filters = self._get_custom_filters()
        
        try:
            print(f"\n🔍 Searching for: {query}")
            print(f"Filters: {self._format_filters(filters)}")
            print("\n" + "-" * 50)
            
            # Execute search-only
            start_time = time.time()
            search_results = self.rag_system.search_only(query=query, filters=filters)
            search_time = (time.time() - start_time) * 1000
            
            print(f"\n⏱️  Search completed in {search_time:.2f}ms")
            
            # Display results
            self._display_retrieved_chunks(search_results)
            
        except Exception as e:
            print(f"\n❌ Search failed: {e}")
    
    def run_context_preview(self):
        """Run context preview mode."""
        print("\n👁️  CONTEXT PREVIEW MODE")
        print("-" * 30)
        
        # Get query
        query = input("Enter your query: ").strip()
        if not query:
            print("Empty query. Returning to main menu.")
            return
        
        # Get filters
        filters = self._get_custom_filters()
        
        try:
            print(f"\n👁️  Previewing context for: {query}")
            print(f"Filters: {self._format_filters(filters)}")
            print("\n" + "-" * 50)
            
            # Get context preview
            start_time = time.time()
            preview = self.rag_system.get_context_preview(query=query, filters=filters)
            preview_time = (time.time() - start_time) * 1000
            
            print(f"\n⏱️  Context preview generated in {preview_time:.2f}ms")
            
            # Display preview information
            print(f"\n📊 CONTEXT SUMMARY:")
            print(f"   Search results found: {preview['search_results_count']}")
            print(f"   Parent documents: {preview['parent_documents_count']}")
            print(f"   Context length: {preview['context_length']} characters")
            print(f"   Context tokens: {preview['context_token_count']}")
            
            # Display document titles
            if preview['document_titles']:
                print(f"\n📚 DOCUMENT TITLES:")
                for i, title in enumerate(preview['document_titles'], 1):
                    print(f"   {i}. {title}")
            
            # Display context preview
            print(f"\n📄 CONTEXT PREVIEW:")
            print("-" * 40)
            print(preview['context_preview'])
            
        except Exception as e:
            print(f"\n❌ Context preview failed: {e}")
    
    def display_system_info(self):
        """Display system information."""
        print("\n🖥️  SYSTEM INFORMATION")
        print("-" * 30)
        
        try:
            system_info = self.rag_system.get_system_info()
            
            print(f"Components:")
            for component, class_name in system_info['components'].items():
                print(f"   {component}: {class_name}")
            
            print(f"\nLLM Model: {system_info['llm_model']}")
            print(f"Tracing Enabled: {system_info['tracing_enabled']}")
            print(f"Tracing Project: {system_info['tracing_project']}")
            print(f"Timestamp: {system_info['timestamp']}")
            
            # Display validation results
            validation_results = self.rag_system.validate_setup()
            print(f"\nComponent Validation:")
            for component, status in validation_results.items():
                status_icon = "✓" if status else "❌"
                print(f"   {component}: {status_icon}")
            
        except Exception as e:
            print(f"❌ Failed to get system information: {e}")
    
    def display_help(self):
        """Display help information."""
        print("\n❓ HELP")
        print("-" * 20)
        print("""
This CLI demonstrates the Nephrology Knowledge RAG system with the following features:

🔍 QUERY MODES:
   • Sample Queries: Pre-defined medical queries with different filter combinations
   • Custom Query: Enter your own query with optional metadata filters
   • Search-Only: Retrieve relevant chunks without generating answers
   • Context Preview: See what context would be assembled for a query

🔧 FILTERS:
   • Specialty: nephrology, dialysis, CKD, transplant
   • Evidence Level: systematic_review, RCT, cohort_study, case_report
   • Date Range: Filter by publication date
   • Max Results: Limit number of retrieved chunks (1-20)

📊 OUTPUT INCLUDES:
   • Retrieved chunks with similarity scores
   • Parent documents with metadata
   • Generated answers with citations
   • Timing metrics for each pipeline step
   • LangSmith trace links (if enabled)

🔗 LANGSMITH TRACING:
   Set LANGSMITH_TRACING_V2=true in your environment to enable detailed
   pipeline tracing in the LangSmith dashboard.

💡 TIPS:
   • Use specific medical terminology for better results
   • Try different filter combinations to see how they affect retrieval
   • Check the LangSmith traces to understand the pipeline behavior
   • Use search-only mode to debug retrieval without generation costs
        """)
    
    def run(self):
        """Run the main CLI loop."""
        print("🚀 Starting Nephrology Knowledge RAG CLI...")
        
        # Load and validate environment
        self.load_environment()
        if not self.validate_environment():
            return 1
        
        # Initialize RAG system
        if not self.initialize_rag_system():
            return 1
        
        # Main CLI loop
        while self.running:
            try:
                self.display_main_menu()
                choice = input("Enter your choice (0-6): ").strip()
                
                if choice == '0':
                    print("\n👋 Goodbye!")
                    self.running = False
                elif choice == '1':
                    self.run_sample_queries()
                elif choice == '2':
                    self.run_custom_query()
                elif choice == '3':
                    self.run_search_only()
                elif choice == '4':
                    self.run_context_preview()
                elif choice == '5':
                    self.display_system_info()
                elif choice == '6':
                    self.display_help()
                else:
                    print("Invalid choice. Please enter 0-6.")
                
            except KeyboardInterrupt:
                print("\n\n👋 Interrupted by user. Goodbye!")
                self.running = False
            except Exception as e:
                print(f"\n❌ Unexpected error: {e}")
                print("Continuing...")
        
        return 0


def main():
    """Main entry point."""
    cli = NephrologyRAGCLI()
    return cli.run()


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
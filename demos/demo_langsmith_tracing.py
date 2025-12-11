#!/usr/bin/env python3
"""
Demonstration of LangSmith Tracing Integration for Nephrology Knowledge RAG.

This script demonstrates the complete RAG pipeline with LangSmith tracing enabled,
showing how to monitor retrieval and generation steps in the LangSmith dashboard.
"""

import os
import sys
import logging
from pathlib import Path

# Add src directory to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.pgvector_store import PGVectorStore
from src.hybrid_search import HybridSearchEngine
from src.parent_document_retriever import ParentDocumentRetriever
from src.llm_generator import LLMGenerator
from src.rag_orchestrator import NephrologyRAG
from src.models import SearchFilters
from src.langsmith_tracer import get_tracer

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_environment():
    """Load environment variables from .env file."""
    try:
        from dotenv import load_dotenv
        load_dotenv()
        logger.info("Environment variables loaded from .env file")
    except ImportError:
        logger.warning("python-dotenv not available, using system environment variables")


def validate_environment():
    """Validate required environment variables."""
    required_vars = [
        "DATABASE_URL",
        "OPENAI_API_KEY",
        "LANGSMITH_API_KEY"
    ]
    
    missing_vars = []
    for var in required_vars:
        if not os.getenv(var):
            missing_vars.append(var)
    
    if missing_vars:
        logger.error(f"Missing required environment variables: {missing_vars}")
        return False
    
    logger.info("All required environment variables are set")
    return True


def initialize_components():
    """Initialize all RAG components."""
    try:
        # Initialize database connection
        database_url = os.getenv("DATABASE_URL")
        vector_store = PGVectorStore(database_url)
        logger.info("PGVectorStore initialized")
        
        # Initialize search engine
        search_engine = HybridSearchEngine(vector_store)
        logger.info("HybridSearchEngine initialized")
        
        # Initialize document retriever
        document_retriever = ParentDocumentRetriever(vector_store)
        logger.info("ParentDocumentRetriever initialized")
        
        # Initialize LLM generator
        llm_generator = LLMGenerator(model="gpt-4o-mini", temperature=0.1)
        logger.info("LLMGenerator initialized")
        
        # Initialize RAG orchestrator
        rag_system = NephrologyRAG(
            search_engine=search_engine,
            document_retriever=document_retriever,
            llm_generator=llm_generator
        )
        logger.info("NephrologyRAG orchestrator initialized")
        
        return rag_system
        
    except Exception as e:
        logger.error(f"Component initialization failed: {e}")
        raise


def demonstrate_tracing():
    """Demonstrate LangSmith tracing with sample queries."""
    
    # Sample queries for demonstration
    sample_queries = [
        {
            "query": "What are the treatment options for stage 4 CKD?",
            "filters": SearchFilters(specialty="nephrology", max_results=3),
            "description": "Nephrology-focused query about CKD treatment"
        },
        {
            "query": "How do you manage hyperkalemia in dialysis patients?",
            "filters": SearchFilters(specialty="dialysis", evidence_level="systematic_review", max_results=5),
            "description": "Dialysis query with evidence level filtering"
        },
        {
            "query": "What are the cardiovascular risks in chronic kidney disease?",
            "filters": SearchFilters(max_results=4),
            "description": "General query without specialty filtering"
        }
    ]
    
    # Initialize RAG system
    logger.info("Initializing RAG system...")
    rag_system = initialize_components()
    
    # Validate setup
    validation_results = rag_system.validate_setup()
    logger.info(f"Setup validation: {validation_results}")
    
    if not all(validation_results.values()):
        logger.warning("Some components failed validation, but continuing with demo")
    
    # Get tracer instance
    tracer = get_tracer()
    
    if tracer.is_enabled():
        logger.info(f"LangSmith tracing is ENABLED for project: {tracer.project_name}")
    else:
        logger.warning("LangSmith tracing is DISABLED")
        logger.info("To enable tracing, set LANGSMITH_TRACING_V2=true in your environment")
    
    # Execute sample queries
    for i, sample in enumerate(sample_queries, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"DEMO QUERY {i}: {sample['description']}")
        logger.info(f"Query: {sample['query']}")
        logger.info(f"Filters: {sample['filters']}")
        logger.info(f"{'='*60}")
        
        try:
            # Execute RAG pipeline
            response = rag_system.query(
                query=sample["query"],
                filters=sample["filters"]
            )
            
            # Display results
            logger.info(f"\nRESULTS:")
            logger.info(f"Answer length: {len(response.answer)} characters")
            logger.info(f"Citations: {len(response.citations)}")
            logger.info(f"Retrieved chunks: {len(response.retrieved_chunks)}")
            logger.info(f"Retrieval time: {response.retrieval_time_ms:.2f}ms")
            logger.info(f"Generation time: {response.generation_time_ms:.2f}ms")
            logger.info(f"Total time: {response.total_time_ms:.2f}ms")
            logger.info(f"Context tokens: {response.context_token_count}")
            
            if response.trace_url:
                logger.info(f"LangSmith trace: {response.trace_url}")
            
            # Display answer preview
            answer_preview = response.answer[:200] + "..." if len(response.answer) > 200 else response.answer
            logger.info(f"\nAnswer preview: {answer_preview}")
            
            # Display citations
            if response.citations:
                logger.info(f"\nCitations:")
                for j, citation in enumerate(response.citations[:3], 1):  # Show first 3
                    logger.info(f"  {j}. {citation.title}")
                    if citation.authors:
                        authors_str = ', '.join(citation.authors[:2])
                        if len(citation.authors) > 2:
                            authors_str += ' et al.'
                        logger.info(f"     Authors: {authors_str}")
                    if citation.journal:
                        logger.info(f"     Journal: {citation.journal}")
            
        except Exception as e:
            logger.error(f"Query execution failed: {e}")
            continue
    
    # Demonstrate search-only functionality
    logger.info(f"\n{'='*60}")
    logger.info("DEMO: Search-Only Functionality")
    logger.info(f"{'='*60}")
    
    try:
        search_results = rag_system.search_only(
            query="kidney transplant evaluation criteria",
            filters=SearchFilters(specialty="transplant", max_results=3)
        )
        
        logger.info(f"Search-only results: {len(search_results)} chunks found")
        for i, result in enumerate(search_results, 1):
            logger.info(f"  {i}. {result.document_title}")
            logger.info(f"     Similarity: {result.similarity_score:.3f}, BM25: {result.bm25_score:.3f}")
            content_preview = result.content[:100] + "..." if len(result.content) > 100 else result.content
            logger.info(f"     Content: {content_preview}")
        
    except Exception as e:
        logger.error(f"Search-only demo failed: {e}")
    
    # Demonstrate context preview
    logger.info(f"\n{'='*60}")
    logger.info("DEMO: Context Preview")
    logger.info(f"{'='*60}")
    
    try:
        context_preview = rag_system.get_context_preview(
            query="peritoneal dialysis complications",
            filters=SearchFilters(specialty="dialysis", max_results=2)
        )
        
        logger.info(f"Context preview:")
        logger.info(f"  Search results: {context_preview['search_results_count']}")
        logger.info(f"  Parent documents: {context_preview['parent_documents_count']}")
        logger.info(f"  Context tokens: {context_preview['context_token_count']}")
        logger.info(f"  Document titles: {context_preview['document_titles']}")
        
        context_snippet = context_preview['context_preview'][:300] + "..." if len(context_preview['context_preview']) > 300 else context_preview['context_preview']
        logger.info(f"  Context snippet: {context_snippet}")
        
    except Exception as e:
        logger.error(f"Context preview demo failed: {e}")
    
    # Display system information
    logger.info(f"\n{'='*60}")
    logger.info("SYSTEM INFORMATION")
    logger.info(f"{'='*60}")
    
    system_info = rag_system.get_system_info()
    for key, value in system_info.items():
        logger.info(f"{key}: {value}")
    
    logger.info(f"\n{'='*60}")
    logger.info("DEMO COMPLETED")
    logger.info(f"{'='*60}")
    
    if tracer.is_enabled():
        logger.info("Check the LangSmith dashboard for detailed traces of all operations:")
        logger.info("https://smith.langchain.com/")
    else:
        logger.info("To see detailed traces, enable LangSmith tracing by setting:")
        logger.info("LANGSMITH_TRACING_V2=true")


def main():
    """Main demonstration function."""
    logger.info("Starting LangSmith Tracing Demonstration")
    
    # Load environment
    load_environment()
    
    # Validate environment
    if not validate_environment():
        logger.error("Environment validation failed. Please check your .env file.")
        return 1
    
    try:
        # Run demonstration
        demonstrate_tracing()
        logger.info("Demonstration completed successfully")
        return 0
        
    except KeyboardInterrupt:
        logger.info("Demonstration interrupted by user")
        return 0
        
    except Exception as e:
        logger.error(f"Demonstration failed: {e}")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
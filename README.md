# Phase 3A: Nephrology Knowledge RAG

A proof-of-concept retrieval-augmented generation application demonstrating advanced RAG patterns using PostgreSQL with PGVector, hybrid search, parent-document retrieval, and metadata filtering.

## 🎯 Overview

This system demonstrates key RAG patterns for building production-ready knowledge systems:

- **PGVector on PostgreSQL**: Vector storage using existing database infrastructure
- **Hybrid Search**: Combines BM25 keyword search with vector similarity search
- **Parent Document Retrieval**: Search on small chunks, retrieve larger context
- **Metadata Filtering**: Pre-filter documents by specialty, evidence level, and date
- **LangSmith Tracing**: Complete observability for debugging and optimization

## 🏗️ Architecture

```mermaid
graph TB
    A[User Query] --> B[Query Processing]
    B --> C[Metadata Filtering]
    C --> D[Hybrid Search Engine]
    
    D --> E[BM25 Search]
    D --> F[Vector Search]
    E --> G[Reciprocal Rank Fusion]
    F --> G
    
    G --> H[Parent Document Retrieval]
    H --> I[Context Assembly]
    I --> J[LLM Generation]
    J --> K[RAG Response]
    
    L[(PostgreSQL + PGVector)] --> E
    L --> F
    L --> H
    
    M[LangSmith Tracing] -.-> D
    M -.-> H
    M -.-> J
    
    style D fill:#e1f5fe
    style L fill:#f3e5f5
    style M fill:#fff3e0
```

### Core Components

1. **PGVectorStore**: PostgreSQL database interface with PGVector support
2. **HybridSearchEngine**: Combines BM25 and vector similarity search with RRF
3. **ParentDocumentRetriever**: Retrieves full documents from search chunks
4. **LLMGenerator**: OpenAI integration for embeddings and answer generation
5. **RAGOrchestrator**: Main pipeline coordinator with tracing

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone and navigate to project
cd phase3-nephrology-knowledge-rag

# Activate virtual environment
# Windows:
.\venv\Scripts\Activate.ps1
# Linux/Mac:
source venv/bin/activate

# Install dependencies (already done)
pip install -r requirements.txt
```

### 2. Database Setup

Choose one of these PostgreSQL providers:

#### Option A: Neon (Recommended)
1. Create account at [neon.tech](https://neon.tech)
2. Create new project
3. Copy connection string from dashboard
4. PGVector is enabled by default

#### Option B: Supabase
1. Create account at [supabase.com](https://supabase.com)
2. Create new project
3. Enable PGVector: `CREATE EXTENSION IF NOT EXISTS vector;`
4. Copy connection string from Settings > Database

#### Option C: Local PostgreSQL
```bash
# Using Docker (easiest)
docker run -d --name postgres-pgvector \
  -p 5432:5432 \
  -e POSTGRES_PASSWORD=password \
  pgvector/pgvector:pg16
```

📖 **Detailed Setup**: See [docs/setup/DATABASE_SETUP_GUIDE.md](docs/setup/DATABASE_SETUP_GUIDE.md)

### 3. Environment Variables

Create `.env` file from template:

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```bash
# Database connection (required)
DATABASE_URL=postgresql://username:password@host:port/database

# OpenAI API (required)
OPENAI_API_KEY=sk-your-openai-api-key

# LangSmith tracing (optional but recommended)
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_TRACING_V2=true
LANGSMITH_PROJECT=nephrology-rag
```

### 4. Initialize Database

```bash
# Create database schema
python scripts/setup/setup_database.py

# Verify setup
python scripts/setup/verify_setup.py
```

### 5. Ingest Sample Data

```bash
# Load 15 sample nephrology documents
python scripts/ingestion/ingest_documents.py

# Verify ingestion
python scripts/ingestion/verify_ingestion.py
```

### 6. Run Demonstrations

#### Interactive CLI Demo
```bash
python demos/demo_cli.py
```

#### Jupyter Notebook Demo
```bash
jupyter notebook demos/demo_notebook.ipynb
```

#### RAG Orchestrator Demo
```bash
python demos/demo_rag_orchestrator.py
```

## 📊 Sample Data

The system includes 15 curated nephrology documents:

### By Specialty
- **Nephrology** (7 docs): CKD, diabetic nephropathy, AKI, hyperkalemia, PKD, mineral disorders, glomerulonephritis
- **Dialysis** (4 docs): Hemodialysis access, peritoneal dialysis, cardiovascular disease, infections
- **Transplant** (4 docs): Transplant protocols, living donors, immunosuppression, xenotransplantation

### By Evidence Level
- **Systematic Reviews**: 6 documents
- **RCTs**: 4 documents  
- **Cohort Studies**: 5 documents

📖 **Data Details**: See [data/README.md](data/README.md)

## 🔍 Usage Examples

### Basic Query
```python
from src.rag_orchestrator import NephrologyRAG
from src.models import SearchFilters

# Initialize system
rag_system = NephrologyRAG(search_engine, document_retriever, llm_generator)

# Simple query
response = rag_system.query("What are the treatment options for stage 4 CKD?")
print(response.answer)
print(f"Sources: {len(response.citations)}")
```

### Filtered Query
```python
# Query with metadata filters
filters = SearchFilters(
    specialty="nephrology",
    evidence_level="systematic_review",
    max_results=5
)

response = rag_system.query(
    "How do you manage hyperkalemia in CKD patients?",
    filters=filters
)

print(f"Retrieved {len(response.retrieved_chunks)} chunks")
print(f"Generated in {response.total_time_ms:.0f}ms")
```

### Search-Only Mode
```python
# Retrieve relevant chunks without generation
search_results = rag_system.search_only(
    "kidney transplant complications",
    filters=SearchFilters(specialty="transplant")
)

for result in search_results:
    print(f"Score: {result.combined_score:.3f} - {result.document_title}")
```

## 🔧 Hybrid Search Algorithm

The system uses **Reciprocal Rank Fusion (RRF)** to combine BM25 and vector search:

### BM25 Search (Keyword-based)
```sql
SELECT content, ts_rank(search_vector, plainto_tsquery('english', query)) as bm25_score
FROM chunks 
WHERE search_vector @@ plainto_tsquery('english', query)
ORDER BY bm25_score DESC;
```

### Vector Search (Semantic)
```sql
SELECT content, 1 - (embedding <=> query_embedding) as similarity_score
FROM chunks
ORDER BY embedding <=> query_embedding;
```

### RRF Score Fusion
```python
def reciprocal_rank_fusion(bm25_results, vector_results, k=60):
    combined_scores = {}
    
    # BM25 scores: 1/(k + rank)
    for rank, result in enumerate(bm25_results):
        combined_scores[result.id] = 1 / (k + rank + 1)
    
    # Vector scores: 1/(k + rank) 
    for rank, result in enumerate(vector_results):
        combined_scores[result.id] += 1 / (k + rank + 1)
    
    return sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
```

**Benefits of RRF**:
- Documents appearing in both result sets rank higher
- Balances keyword relevance with semantic similarity
- Robust to individual search method failures
- No parameter tuning required

## 📈 LangSmith Tracing

The system includes comprehensive tracing for observability:

### Automatic Tracing
All operations are automatically traced when `LANGSMITH_TRACING_V2=true`:

- **Search Operations**: Query processing, filter application, score distributions
- **Retrieval Operations**: Document fetching, context assembly, token counts
- **Generation Operations**: Prompt construction, LLM calls, citation extraction
- **Pipeline Operations**: End-to-end timing, component breakdown

### Viewing Traces
```python
response = rag_system.query("your query here")
if response.trace_url:
    print(f"View detailed trace: {response.trace_url}")
```

📖 **Tracing Guide**: See [docs/tracing/LANGSMITH_TRACING_README.md](docs/tracing/LANGSMITH_TRACING_README.md)

## 🗄️ Database Schema

### Documents Table
Stores original nephrology literature with metadata:

| Column | Type | Description |
|--------|------|-------------|
| id | UUID | Primary key |
| title | TEXT | Document title |
| content | TEXT | Full document content |
| specialty | TEXT | nephrology, dialysis, transplant |
| evidence_level | TEXT | systematic_review, RCT, cohort_study |
| publication_date | DATE | Publication date |
| authors | TEXT[] | Author list |
| journal | TEXT | Journal name |

### Chunks Table
Stores searchable text segments with embeddings:

| Column | Type | Description |
|--------|------|-------------|
| id | UUID | Primary key |
| document_id | UUID | Foreign key to documents |
| content | TEXT | Chunk text (200-400 tokens) |
| embedding | vector(1536) | OpenAI ada-002 embedding |
| search_vector | tsvector | Full-text search vector |
| chunk_index | INTEGER | Position in parent document |

### Key Indexes
- **Vector Search**: HNSW index on `embedding` column
- **Full-text Search**: GIN index on `search_vector` column  
- **Metadata Filtering**: B-tree indexes on specialty, evidence_level, publication_date

📖 **Schema Details**: See [docs/setup/SCHEMA_DOCUMENTATION.md](docs/setup/SCHEMA_DOCUMENTATION.md)

## 🧪 Testing

### Run All Tests
```bash
pytest tests/ -v
```

### Component Tests
```bash
# Test database connection
python scripts/database/test_connection.py

# Test PGVector operations
python tools/test_pgvector_store.py

# Test single document ingestion
python scripts/ingestion/test_single_ingestion.py

# Validate sample dataset
python scripts/ingestion/validate_dataset.py
```

### Verification Scripts
```bash
# Verify complete setup
python scripts/setup/verify_setup.py

# Verify data ingestion
python scripts/ingestion/verify_ingestion.py

# Verify PGVector extension
python scripts/database/verify_pgvector.py

# Verify database schema
python scripts/database/verify_schema.py
```

## 📁 Project Structure

```
phase3-nephrology-knowledge-rag/
├── 📁 src/                          # Core implementation
│   ├── models.py                    # Pydantic data models
│   ├── pgvector_store.py           # PostgreSQL + PGVector interface
│   ├── hybrid_search.py            # BM25 + vector search with RRF
│   ├── parent_document_retriever.py # Document retrieval and context assembly
│   ├── llm_generator.py            # OpenAI integration
│   ├── rag_orchestrator.py         # Main pipeline coordinator
│   └── langsmith_tracer.py         # Tracing and observability
├── 📁 data/                         # Sample nephrology documents
│   ├── README.md                    # Dataset documentation
│   ├── sample_documents.json       # Complete dataset
│   └── doc_*.json                  # Individual documents
├── 📁 tests/                        # Test suite
│   └── test_models.py              # Model validation tests
├── 📁 docs/                         # Additional documentation
│   └── DATA_MODELS.md              # Data model specifications
├── 📁 examples/                     # Usage examples
│   ├── document_processor_example.py
│   ├── models_example.py
│   └── parent_document_retriever_example.py
├── 📁 demos/                        # Demonstration scripts
│   ├── demo_cli.py                 # Interactive CLI demonstration
│   ├── demo_notebook.ipynb         # Jupyter notebook demonstration
│   ├── demo_rag_orchestrator.py    # RAG pipeline demonstration
│   └── demo_langsmith_tracing.py   # Tracing demonstration
├── 📁 scripts/                     # Utility scripts
│   ├── 📁 setup/                   # Database setup scripts
│   │   ├── setup_database.py       # Database initialization
│   │   └── verify_setup.py         # Setup verification
│   ├── 📁 ingestion/               # Data ingestion scripts
│   │   ├── ingest_documents.py     # Document ingestion script
│   │   └── verify_ingestion.py     # Ingestion verification
│   └── 📁 database/                # Database utility scripts
│       ├── test_connection.py      # Database connection test
│       └── verify_schema.py        # Schema verification
├── 📁 tools/                       # Testing and debugging tools
│   └── test_pgvector_store.py      # PGVector functionality test
├── 📄 schema.sql                   # Database schema definition
├── 📄 requirements.txt             # Python dependencies
├── 📄 .env.example                 # Environment template
├── 📄 DATABASE_SETUP_GUIDE.md      # Database setup instructions
├── 📄 LANGSMITH_TRACING_README.md  # Tracing setup and usage
├── 📄 SCHEMA_DOCUMENTATION.md      # Database schema details
└── 📄 README.md                    # This file
```

## ⚡ Performance

### Typical Response Times
- **Retrieval**: 50-150ms (hybrid search + parent document retrieval)
- **Generation**: 800-2000ms (OpenAI API call)
- **Total Pipeline**: 1-3 seconds end-to-end

### Optimization Tips
1. **Reduce Context**: Lower `max_context_tokens` for faster generation
2. **Limit Results**: Use smaller `max_results` in filters
3. **Connection Pooling**: Use connection pooling for production
4. **Caching**: Cache embeddings and frequent queries
5. **Faster Models**: Use `gpt-3.5-turbo` instead of `gpt-4` for speed

## 🔧 Configuration

### Search Configuration
```python
# Adjust RRF parameters
search_engine = HybridSearchEngine(vector_store, rrf_k=60)

# Modify result limits
filters = SearchFilters(max_results=10)  # Default: 5
```

### Context Configuration
```python
# Control context size
response = rag_system.query(
    query="your query",
    max_context_tokens=2000  # Default: 4000
)
```

### Model Configuration
```python
# Use different OpenAI models
llm_generator = LLMGenerator(
    model="gpt-3.5-turbo",  # Faster, cheaper
    embedding_model="text-embedding-ada-002"
)
```

## 🚨 Troubleshooting

### Common Issues

#### Database Connection Failed
```
❌ Database connection failed: connection to server failed
```
**Solutions**:
- Verify connection string in `.env`
- Check if database server is running
- Ensure IP is whitelisted (Neon/Supabase)
- Test with: `python scripts/database/test_connection.py`

#### PGVector Extension Not Found
```
❌ PGVector extension not available
```
**Solutions**:
- Enable extension: `CREATE EXTENSION IF NOT EXISTS vector;`
- Use Neon (has PGVector by default)
- Verify with: `python scripts/database/verify_pgvector.py`

#### OpenAI API Error
```
❌ OpenAI API error: Invalid API key
```
**Solutions**:
- Verify API key in `.env` file
- Check API key has sufficient credits
- Test with: `python tools/debug_embeddings.py`

#### No Search Results
```
📄 RETRIEVED CHUNKS (0 found)
```
**Solutions**:
- Ensure documents are ingested: `python scripts/ingestion/verify_ingestion.py`
- Check if filters are too restrictive
- Verify search indexes exist

#### Import Errors
```
ImportError: No module named 'src.models'
```
**Solutions**:
- Run from project root directory
- Activate virtual environment
- Install dependencies: `pip install -r requirements.txt`

### Debug Tools
```bash
# Debug embeddings generation
python tools/debug_embeddings.py

# Test BM25 search only
python demos/demo_bm25_search.py

# Test single document ingestion
python scripts/ingestion/test_single_ingestion.py

# Validate complete dataset
python scripts/ingestion/validate_dataset.py
```

## 🎓 Learning Objectives

This POC demonstrates key RAG patterns for production systems:

### ✅ Completed Learning Goals
- **PGVector Deployment**: PostgreSQL with vector similarity search
- **Hybrid Search**: BM25 + vector search with RRF score fusion
- **Parent Document Retrieval**: Search chunks, retrieve full documents
- **Metadata Filtering**: Pre-filter by specialty, evidence, date
- **LangSmith Tracing**: Complete pipeline observability
- **Production Patterns**: Error handling, validation, testing

### 🔄 Next Steps for Production
1. **Document Ingestion Pipeline**: Automated PDF processing and batch ingestion
2. **Context Caching**: Redis caching for frequently accessed documents  
3. **Query Rewriting**: LLM-based query expansion and entity extraction
4. **REST API**: FastAPI wrapper for external integration
5. **Advanced Retrieval**: Re-ranking, multiple embedding models, evaluation
6. **Monitoring**: Comprehensive metrics, alerting, performance tracking

## 📚 Additional Resources

### Documentation
- [docs/setup/DATABASE_SETUP_GUIDE.md](docs/setup/DATABASE_SETUP_GUIDE.md) - Database setup instructions
- [docs/tracing/LANGSMITH_TRACING_README.md](docs/tracing/LANGSMITH_TRACING_README.md) - Tracing setup and usage
- [docs/setup/SCHEMA_DOCUMENTATION.md](docs/setup/SCHEMA_DOCUMENTATION.md) - Database schema details
- [docs/demos/DEMO_README.md](docs/demos/DEMO_README.md) - Demonstration guide
- [data/README.md](data/README.md) - Sample dataset documentation

### External Links
- [PGVector Documentation](https://github.com/pgvector/pgvector)
- [Neon PostgreSQL](https://neon.tech)
- [Supabase](https://supabase.com)
- [LangSmith](https://smith.langchain.com)
- [OpenAI API](https://platform.openai.com/docs)

## 🤝 Contributing

This is a proof-of-concept system for learning RAG patterns. For production use:

1. Implement proper error handling and retry logic
2. Add comprehensive test coverage
3. Set up monitoring and alerting
4. Implement security best practices
5. Add performance optimization
6. Create deployment automation

## 📄 License

This project is for educational purposes. Please ensure compliance with:
- OpenAI API Terms of Service
- PostgreSQL License
- LangSmith Terms of Service
- Medical data handling regulations (if using real medical data)

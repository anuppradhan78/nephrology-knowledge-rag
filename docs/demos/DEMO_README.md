# Nephrology Knowledge RAG - Demonstration Guide

This guide explains how to use the demonstration tools for the Nephrology Knowledge RAG system. Two demonstration options are provided: an interactive CLI and a Jupyter notebook.

## Prerequisites

Before running the demonstrations, ensure you have:

1. **Environment Setup**: All required environment variables configured
2. **Database Setup**: PostgreSQL with PGVector extension and sample data ingested
3. **Dependencies**: All Python packages installed

### Required Environment Variables

Create a `.env` file in the project root with:

```bash
# Database connection
DATABASE_URL=postgresql://username:password@host:port/database

# OpenAI API (required)
OPENAI_API_KEY=sk-your-openai-api-key

# LangSmith tracing (optional but recommended)
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_TRACING_V2=true
LANGSMITH_PROJECT=nephrology-rag-demo
```

### Verify Setup

Before running demonstrations, verify your setup:

```bash
# Test database connection
python scripts/setup/verify_setup.py

# Check if sample data is ingested
python scripts/ingestion/verify_ingestion.py
```

## Option 1: Interactive CLI Demo

The CLI provides an interactive command-line interface with multiple demonstration modes.

### Running the CLI

```bash
python demos/demo_cli.py
```

### CLI Features

The CLI offers the following options:

#### 1. Sample Queries
Pre-defined medical queries demonstrating different aspects:
- **CKD Treatment**: Nephrology specialty filtering
- **Hyperkalemia Management**: Dialysis + systematic review filtering
- **Cardiovascular Risks**: No specialty filter (broad search)
- **Transplant Evaluation**: Transplant + RCT evidence filtering
- **Dietary Restrictions**: Recent publications (date filtering)
- **PD Infections**: Dialysis specialty focus
- **HD Access Complications**: Cohort study evidence
- **Mineral Bone Disease**: Comprehensive nephrology search

#### 2. Custom Queries
Enter your own queries with customizable filters:
- **Specialty**: nephrology, dialysis, CKD, transplant
- **Evidence Level**: systematic_review, RCT, cohort_study, case_report
- **Date Range**: Filter by publication date (YYYY-MM-DD format)
- **Max Results**: Limit retrieved chunks (1-20)

#### 3. Search-Only Mode
Retrieve relevant chunks without generating answers:
- Useful for debugging retrieval quality
- Shows similarity scores and metadata
- Faster execution (no LLM generation)

#### 4. Context Preview Mode
Preview the context that would be assembled:
- See which documents would be retrieved
- Check context token count
- Verify filter effectiveness

#### 5. System Information
Display system status and configuration:
- Component validation results
- LangSmith tracing status
- Performance metrics

### CLI Output Includes

For each query, the CLI displays:

- **⏱️ Timing Metrics**: Retrieval, generation, and total times
- **📄 Retrieved Chunks**: Content with similarity scores
- **📚 Parent Documents**: Full document metadata and previews
- **🤖 Generated Answer**: LLM response with medical information
- **📖 Citations**: Source attribution with journal details
- **🔗 LangSmith Trace**: Link to detailed pipeline trace
- **🔧 Applied Filters**: Confirmation of filter settings

### Example CLI Session

```
🧠 NEPHROLOGY KNOWLEDGE RAG - INTERACTIVE DEMO
======================================================================

Choose an option:
  1. Run sample queries
  2. Enter custom query
  3. Search-only mode (no generation)
  4. Context preview mode
  5. System information
  6. Help
  0. Exit

Enter your choice (0-6): 1

📋 SAMPLE QUERIES:
--------------------------------------------------
  1. CKD treatment options (nephrology specialty)
     Query: What are the treatment options for stage 4 CKD?
     Filters: specialty=nephrology, max_results=3

  2. Hyperkalemia management (dialysis + systematic reviews)
     Query: How do you manage hyperkalemia in dialysis patients?
     Filters: specialty=dialysis, evidence=systematic_review, max_results=5

Enter query number (1-8), 'all' for all queries, or 'back' to return: 1

🔍 Executing: CKD treatment options (nephrology specialty)
Query: What are the treatment options for stage 4 CKD?
Filters: specialty=nephrology, max_results=3
--------------------------------------------------

⏱️  TIMING METRICS:
   Retrieval time: 245.67ms
   Generation time: 1234.56ms
   Total pipeline time: 1480.23ms
   End-to-end time: 1485.12ms
   Context tokens: 2847

🔗 LangSmith Trace: https://smith.langchain.com/public/...

📄 RETRIEVED CHUNKS (3 found):
----------------------------------------
1. Document: Chronic Kidney Disease Management Guidelines
   Chunk Index: 2
   Scores: Similarity: 0.892, BM25: 0.156, Combined: 0.048
   Metadata: Specialty: nephrology, Evidence: systematic_review, Date: 2023-05-15
   Content: Stage 4 CKD (eGFR 15-29 mL/min/1.73m²) requires comprehensive management...

[Additional chunks and full output continue...]
```

## Option 2: Jupyter Notebook Demo

The notebook provides a structured, step-by-step demonstration with detailed explanations.

### Running the Notebook

```bash
# Start Jupyter
jupyter notebook

# Open demos/demo_notebook.ipynb
```

### Notebook Structure

The notebook is organized into sections:

#### 1. Setup and Initialization
- Environment validation
- Component initialization
- System health checks

#### 2. Sample Queries Definition
- Pre-defined query examples
- Filter combination explanations
- Expected output descriptions

#### 3. Utility Functions
- Result display functions
- Performance metric calculations
- Formatting helpers

#### 4. Demonstration Sections
- **Demo 1**: Basic query execution
- **Demo 2**: Evidence level filtering
- **Demo 3**: Search-only mode
- **Demo 4**: Context preview mode
- **Demo 5**: Custom query with date filtering
- **Demo 6**: Filter combination comparison

#### 5. Performance Analysis
- Timing metric summaries
- System information display
- Performance comparison across queries

### Notebook Advantages

- **Educational**: Step-by-step explanations
- **Interactive**: Modify queries and filters inline
- **Visual**: Rich output formatting
- **Reproducible**: Save results and analysis
- **Extensible**: Add custom analysis cells

### Example Notebook Output

```python
# Cell output example
✓ All imports successful
✓ Environment variables loaded from .env file
✓ All required environment variables are set

🔧 Initializing RAG system components...
   • Connecting to PostgreSQL database...
   ✓ Database connection established and healthy
   • Initializing hybrid search engine...
   ✓ Hybrid search engine ready
   • Initializing parent document retriever...
   ✓ Parent document retriever ready
   • Initializing LLM generator...
   ✓ LLM generator ready
   • Creating RAG orchestrator...
   ✓ RAG orchestrator ready

🔍 Component validation: {'search_engine': True, 'document_retriever': True, 'llm_generator': True, 'tracing': True}
✓ LangSmith tracing enabled (project: nephrology-rag-demo)

🎉 RAG system initialization complete!
```

## Sample Queries Included

Both demonstrations include these sample queries:

### 1. CKD Treatment Options
- **Query**: "What are the treatment options for stage 4 CKD?"
- **Filters**: Nephrology specialty, 3 results
- **Purpose**: Demonstrate specialty filtering

### 2. Hyperkalemia Management
- **Query**: "How do you manage hyperkalemia in dialysis patients?"
- **Filters**: Dialysis specialty + systematic reviews, 5 results
- **Purpose**: Show evidence level filtering

### 3. Cardiovascular Risks
- **Query**: "What are the cardiovascular risks in chronic kidney disease?"
- **Filters**: No specialty filter, 4 results
- **Purpose**: Demonstrate broad search

### 4. Transplant Evaluation
- **Query**: "When should a patient be referred for kidney transplant evaluation?"
- **Filters**: Transplant specialty + RCT evidence, 3 results
- **Purpose**: Combined specialty and evidence filtering

### 5. Dietary Restrictions
- **Query**: "What are the dietary restrictions for CKD patients?"
- **Filters**: Nephrology specialty + recent publications (2020+), 4 results
- **Purpose**: Date range filtering

### 6. PD Infection Prevention
- **Query**: "How do you prevent infections in peritoneal dialysis?"
- **Filters**: Dialysis specialty, 3 results
- **Purpose**: Specific procedure focus

### 7. HD Access Complications
- **Query**: "What are the complications of hemodialysis access?"
- **Filters**: Dialysis specialty + cohort studies, 4 results
- **Purpose**: Evidence type variation

### 8. Mineral Bone Disease
- **Query**: "How do you manage mineral bone disease in CKD?"
- **Filters**: Nephrology specialty, 5 results
- **Purpose**: Comprehensive search

## Understanding the Output

### Timing Metrics
- **Retrieval Time**: Hybrid search + parent document retrieval
- **Generation Time**: LLM answer generation
- **Total Time**: Complete pipeline execution
- **Context Tokens**: Assembled context size

### Retrieved Chunks
- **Similarity Score**: Vector similarity (0-1, higher is better)
- **BM25 Score**: Keyword relevance (higher is better)
- **Combined Score**: RRF fusion score (higher is better)
- **Metadata**: Document specialty, evidence level, publication date

### Parent Documents
- **Title**: Full document title
- **Authors**: Author list (truncated if long)
- **Journal**: Publication venue
- **Metadata**: Specialty, evidence level, word count
- **Content Preview**: First 300 characters

### Generated Answers
- **Medical Information**: Evidence-based responses
- **Source Attribution**: References to retrieved documents
- **Professional Language**: Appropriate medical terminology
- **Limitations**: Acknowledgment of scope and recommendations

### Citations
- **Document Details**: Title, authors, journal
- **Publication Info**: Date, DOI, source URL
- **Relevance**: Based on retrieval scores

## LangSmith Tracing

When enabled, LangSmith provides detailed pipeline tracing:

### Trace Information
- **Query Processing**: Input validation and embedding generation
- **Hybrid Search**: BM25 and vector search execution
- **Score Fusion**: RRF algorithm application
- **Document Retrieval**: Parent document fetching
- **Context Assembly**: Token-aware context building
- **LLM Generation**: Prompt construction and response generation

### Accessing Traces
1. **CLI**: Look for "🔗 LangSmith Trace" links in output
2. **Notebook**: Check response objects for `trace_url` field
3. **Dashboard**: Visit https://smith.langchain.com/

### Trace Analysis
- **Performance**: Identify bottlenecks in pipeline steps
- **Quality**: Analyze retrieval relevance and answer quality
- **Debugging**: Understand why certain documents were retrieved
- **Optimization**: Find opportunities for improvement

## Troubleshooting

### Common Issues

#### Environment Variables Not Set
```
❌ Missing required environment variables:
   DATABASE_URL: PostgreSQL connection string
   OPENAI_API_KEY: OpenAI API key for embeddings and generation
```
**Solution**: Create or update your `.env` file with required variables.

#### Database Connection Failed
```
❌ Database connection failed: connection to server at "localhost" (127.0.0.1), port 5432 failed
```
**Solution**: Verify PostgreSQL is running and connection string is correct.

#### No Documents Found
```
📄 RETRIEVED CHUNKS (0 found):
```
**Solution**: Ensure sample documents are ingested using `python scripts/ingestion/ingest_documents.py`.

#### OpenAI API Error
```
❌ Query execution failed: OpenAI API error: Invalid API key
```
**Solution**: Verify your OpenAI API key is valid and has sufficient credits.

#### Import Errors
```
ImportError: No module named 'src.pgvector_store'
```
**Solution**: Ensure you're running from the project root directory.

### Performance Issues

#### Slow Retrieval
- Check database indexes are created
- Verify PGVector extension is properly installed
- Consider reducing `max_results` in filters

#### Slow Generation
- Try using a faster model (e.g., `gpt-3.5-turbo`)
- Reduce context token count
- Check OpenAI API status

#### Memory Issues
- Reduce batch sizes in document processing
- Limit context token count
- Close database connections properly

## Advanced Usage

### Custom Filter Combinations

```python
# Complex filtering example
filters = SearchFilters(
    specialty="nephrology",
    evidence_level="systematic_review",
    date_from=date(2020, 1, 1),
    date_to=date(2023, 12, 31),
    max_results=10
)
```

### Performance Optimization

```python
# Optimize for speed
filters = SearchFilters(max_results=3)  # Fewer results
response = rag_system.query(query, filters, max_context_tokens=2000)  # Less context
```

### Debugging Retrieval

```python
# Use search-only mode to debug
search_results = rag_system.search_only(query, filters)
for result in search_results:
    print(f"Score: {result.combined_score:.3f} - {result.document_title}")
```

### Context Analysis

```python
# Preview context before generation
preview = rag_system.get_context_preview(query, filters)
print(f"Would use {preview['context_token_count']} tokens")
print(f"From {preview['parent_documents_count']} documents")
```

## Next Steps

After running the demonstrations:

1. **Analyze Results**: Review retrieval quality and answer accuracy
2. **Experiment**: Try different queries and filter combinations
3. **Optimize**: Adjust parameters based on performance metrics
4. **Extend**: Add custom queries relevant to your use case
5. **Deploy**: Consider production enhancements from the design document

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Review LangSmith traces for detailed pipeline analysis
3. Examine log output for error details
4. Verify environment setup and database status

The demonstrations provide a comprehensive overview of the Nephrology Knowledge RAG system capabilities and serve as a foundation for further development and customization.
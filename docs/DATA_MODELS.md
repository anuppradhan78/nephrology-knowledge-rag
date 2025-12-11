# Data Models Documentation

This document describes the Pydantic data models used throughout the Nephrology Knowledge RAG system.

## Overview

The system uses six main data models that represent different aspects of the RAG pipeline:

1. **Document** - Represents medical literature documents
2. **Chunk** - Represents text segments derived from documents
3. **SearchFilters** - Represents search constraints and parameters
4. **SearchResult** - Represents individual search results with scores
5. **Citation** - Represents source citations for generated answers
6. **RAGResponse** - Represents complete system responses

## Model Descriptions

### Document

Represents a complete medical document in the knowledge base.

**Key Fields:**
- `title`: Document title
- `content`: Full document text
- `specialty`: Medical specialty (nephrology, dialysis, CKD, transplant)
- `evidence_level`: Evidence quality (systematic_review, RCT, cohort_study, case_report, expert_opinion)
- `publication_date`: When the document was published
- `authors`: List of document authors
- `metadata`: Additional structured metadata

**Validation:**
- Specialty must be from allowed set
- Evidence level must be from allowed set
- Word count must be non-negative

### Chunk

Represents a small text segment used for embedding and retrieval.

**Key Fields:**
- `document_id`: Reference to parent document
- `content`: Chunk text content
- `chunk_index`: Position within parent document
- `token_count`: Number of tokens in chunk
- `embedding`: Vector embedding (1536 dimensions for OpenAI ada-002)

**Validation:**
- Chunk index must be non-negative
- Token count must be positive
- Embedding must have exactly 1536 dimensions if provided

### SearchFilters

Represents constraints applied during search.

**Key Fields:**
- `specialty`: Filter by medical specialty
- `evidence_level`: Filter by evidence quality
- `date_from`/`date_to`: Filter by publication date range
- `max_results`: Maximum number of results to return

**Validation:**
- Max results must be between 1 and 50
- Date range must be valid (date_to >= date_from)
- Specialty and evidence level must be from allowed sets

### SearchResult

Represents a single search result with relevance scores.

**Key Fields:**
- `chunk_id`: Identifier of retrieved chunk
- `document_id`: Identifier of parent document
- `content`: Chunk content
- `similarity_score`: Vector similarity score (0-1)
- `bm25_score`: BM25 relevance score
- `combined_score`: Fused relevance score
- Document metadata (title, authors, journal, etc.)

**Validation:**
- Similarity score must be between 0 and 1
- BM25 and combined scores must be non-negative

### Citation

Represents a source citation for generated answers.

**Key Fields:**
- `document_id`: Reference to source document
- `title`: Document title
- `authors`: Document authors
- `journal`: Publication journal
- `doi`: Digital Object Identifier
- `relevance_score`: How relevant this citation is to the answer

### RAGResponse

Represents a complete response from the RAG system.

**Key Fields:**
- `query`: Original user query
- `answer`: Generated answer
- `citations`: List of source citations
- `retrieved_chunks`: List of retrieved search results
- `retrieval_time_ms`: Time spent on retrieval
- `generation_time_ms`: Time spent on answer generation
- `total_time_ms`: Total processing time
- `applied_filters`: Filters that were applied
- `context_token_count`: Number of tokens in assembled context
- `trace_url`: LangSmith trace URL for debugging

**Validation:**
- All timing values must be non-negative
- Total time must be at least the sum of component times
- Context token count must be non-negative

## Usage Examples

### Creating a Document

```python
from src.models import Document
from datetime import date

doc = Document(
    title="CKD Management Guidelines",
    content="Comprehensive guidelines for chronic kidney disease...",
    publication_date=date(2023, 6, 15),
    specialty="nephrology",
    evidence_level="systematic_review",
    authors=["Dr. Smith", "Dr. Johnson"],
    word_count=2500
)
```

### Creating Search Filters

```python
from src.models import SearchFilters
from datetime import date

filters = SearchFilters(
    specialty="nephrology",
    evidence_level="RCT",
    date_from=date(2020, 1, 1),
    date_to=date(2023, 12, 31),
    max_results=10
)
```

### Creating a RAG Response

```python
from src.models import RAGResponse, Citation

response = RAGResponse(
    query="What is chronic kidney disease?",
    answer="Chronic kidney disease is...",
    citations=[citation],
    retrieved_chunks=search_results,
    retrieval_time_ms=150.0,
    generation_time_ms=300.0,
    total_time_ms=450.0
)
```

## Serialization

All models support JSON serialization using Pydantic v2 methods:

```python
# Serialize to dictionary
doc_dict = document.model_dump()

# Serialize to JSON string
doc_json = document.model_dump_json()

# Create from dictionary
doc = Document(**doc_dict)
```

## Validation

Models automatically validate data on creation and provide detailed error messages:

```python
try:
    doc = Document(title="Test", content="Content", specialty="invalid")
except ValidationError as e:
    print(e)  # Shows validation error details
```

## Integration with Database

The models are designed to work seamlessly with the PostgreSQL schema:

- `Document` maps to the `documents` table
- `Chunk` maps to the `chunks` table
- UUIDs are used for all primary keys
- Timestamps use timezone-aware datetime objects
- Validation ensures data integrity before database insertion

## Future Enhancements

The models are designed to be extensible for future requirements:

- Additional metadata fields can be added to the `metadata` dict
- New evidence levels and specialties can be added to validation sets
- Additional scoring methods can be added to `SearchResult`
- New response types can inherit from base models
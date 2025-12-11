# Database Schema Documentation

## Overview

The Nephrology Knowledge RAG system uses PostgreSQL with the PGVector extension to store documents, text chunks, and embeddings for hybrid search capabilities.

## Tables

### documents
Stores the original nephrology literature with metadata for filtering.

| Column | Type | Description |
|--------|------|-------------|
| id | UUID | Primary key, auto-generated |
| title | TEXT | Document title |
| content | TEXT | Full document content |
| publication_date | DATE | When the document was published |
| specialty | TEXT | Medical specialty (nephrology, dialysis, CKD, transplant) |
| evidence_level | TEXT | Evidence quality (systematic_review, RCT, cohort_study, case_report) |
| source_url | TEXT | Original source URL |
| authors | TEXT[] | Array of author names |
| journal | TEXT | Journal name |
| doi | TEXT | Digital Object Identifier |
| word_count | INTEGER | Number of words in the document |
| created_at | TIMESTAMP | When record was created |
| updated_at | TIMESTAMP | When record was last updated |

### chunks
Stores small text segments with embeddings for efficient search and retrieval.

| Column | Type | Description |
|--------|------|-------------|
| id | UUID | Primary key, auto-generated |
| document_id | UUID | Foreign key to documents table |
| content | TEXT | Chunk text content |
| chunk_index | INTEGER | Position within parent document |
| token_count | INTEGER | Number of tokens in the chunk |
| embedding | vector(1536) | OpenAI ada-002 embedding |
| search_vector | tsvector | Full-text search vector (auto-generated) |
| created_at | TIMESTAMP | When record was created |

## Indexes

### Performance Indexes
- `idx_documents_specialty`: Fast filtering by medical specialty
- `idx_documents_publication_date`: Fast filtering by publication date
- `idx_documents_evidence_level`: Fast filtering by evidence quality
- `idx_chunks_document_id`: Fast joins between chunks and documents
- `idx_chunks_chunk_index`: Fast ordering of chunks within documents

### Search Indexes
- `idx_chunks_embedding_hnsw`: HNSW index for fast vector similarity search
- `idx_chunks_search_vector_gin`: GIN index for full-text search (BM25)

## Triggers and Functions

### update_search_vector()
Automatically converts chunk content to tsvector for full-text search when chunks are inserted or updated.

### update_updated_at_column()
Automatically updates the `updated_at` timestamp when documents are modified.

### Triggers
- `chunks_search_vector_update`: Calls `update_search_vector()` on chunk insert/update
- `documents_updated_at`: Calls `update_updated_at_column()` on document update

## Views

### chunks_with_metadata
Convenient view that joins chunks with their parent document metadata for easy querying.

## Usage Examples

### Insert a Document
```sql
INSERT INTO documents (title, content, specialty, evidence_level, publication_date)
VALUES (
    'Chronic Kidney Disease Management Guidelines',
    'Full document content here...',
    'nephrology',
    'systematic_review',
    '2023-01-15'
);
```

### Insert a Chunk with Embedding
```sql
INSERT INTO chunks (document_id, content, chunk_index, token_count, embedding)
VALUES (
    'document-uuid-here',
    'This is a chunk of text from the document.',
    1,
    15,
    '[0.1, 0.2, 0.3, ...]'::vector  -- 1536-dimensional vector
);
```

### Vector Similarity Search
```sql
SELECT c.content, d.title, 
       1 - (c.embedding <=> '[query_embedding]'::vector) as similarity
FROM chunks c
JOIN documents d ON c.document_id = d.id
WHERE d.specialty = 'nephrology'
ORDER BY c.embedding <=> '[query_embedding]'::vector
LIMIT 5;
```

### Full-Text Search (BM25)
```sql
SELECT c.content, d.title,
       ts_rank(c.search_vector, plainto_tsquery('english', 'kidney disease')) as rank
FROM chunks c
JOIN documents d ON c.document_id = d.id
WHERE c.search_vector @@ plainto_tsquery('english', 'kidney disease')
ORDER BY rank DESC
LIMIT 5;
```

### Hybrid Search (Combining Vector + BM25)
Use the application-level hybrid search engine to combine both approaches with Reciprocal Rank Fusion.

## Schema Management

### Create Schema
```bash
python scripts/setup/create_schema.py
```

### Verify Schema
```bash
python scripts/database/verify_schema.py
```

### Reset Schema (if needed)
```sql
DROP TABLE IF EXISTS chunks CASCADE;
DROP TABLE IF EXISTS documents CASCADE;
DROP FUNCTION IF EXISTS update_search_vector() CASCADE;
DROP FUNCTION IF EXISTS update_updated_at_column() CASCADE;
```

Then run `scripts/setup/create_schema.py` again.

## Performance Considerations

1. **Vector Index**: HNSW index provides approximate nearest neighbor search with good performance/accuracy tradeoff
2. **Metadata Filtering**: Apply filters before vector search to reduce search space
3. **Chunk Size**: 200-400 tokens per chunk balances search granularity with context
4. **Connection Pooling**: Use connection pooling for production deployments
5. **Batch Operations**: Use batch inserts for large document ingestion

## Security Notes

- Use parameterized queries to prevent SQL injection
- Implement proper authentication and authorization
- Consider row-level security for multi-tenant deployments
- Regularly backup the database, especially the embeddings data
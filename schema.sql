-- Nephrology Knowledge RAG Database Schema
-- This schema creates tables for storing documents, chunks, and embeddings
-- with support for hybrid search (BM25 + vector similarity)

-- Enable PGVector extension for vector operations
CREATE EXTENSION IF NOT EXISTS vector;

-- Documents table (parent documents)
-- Stores the original nephrology literature with metadata
CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    publication_date DATE,
    specialty TEXT, -- 'nephrology', 'dialysis', 'CKD', 'transplant'
    evidence_level TEXT, -- 'systematic_review', 'RCT', 'cohort_study', 'case_report'
    source_url TEXT,
    authors TEXT[],
    journal TEXT,
    doi TEXT,
    word_count INTEGER,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Chunks table (for search)
-- Stores small text segments with embeddings for retrieval
CREATE TABLE IF NOT EXISTS chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    content TEXT NOT NULL,
    chunk_index INTEGER NOT NULL, -- Position within parent document
    token_count INTEGER,
    embedding vector(1536), -- OpenAI ada-002 dimension
    search_vector tsvector, -- For full-text search (BM25)
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for documents table
-- These indexes support metadata filtering before vector search
CREATE INDEX IF NOT EXISTS idx_documents_specialty ON documents(specialty);
CREATE INDEX IF NOT EXISTS idx_documents_publication_date ON documents(publication_date);
CREATE INDEX IF NOT EXISTS idx_documents_evidence_level ON documents(evidence_level);
CREATE INDEX IF NOT EXISTS idx_documents_created_at ON documents(created_at);

-- Indexes for chunks table
-- These indexes support efficient retrieval and search operations
CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_chunk_index ON chunks(chunk_index);

-- HNSW index for vector similarity search
-- This enables fast approximate nearest neighbor search on embeddings
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw 
ON chunks USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- GIN index for full-text search (BM25)
-- This enables fast keyword-based search using PostgreSQL's full-text capabilities
CREATE INDEX IF NOT EXISTS idx_chunks_search_vector_gin 
ON chunks USING gin(search_vector);

-- Function to automatically update search_vector on insert/update
-- This function converts the chunk content to tsvector for full-text search
CREATE OR REPLACE FUNCTION update_search_vector()
RETURNS TRIGGER AS $$
BEGIN
    -- Convert content to tsvector using English language configuration
    NEW.search_vector := to_tsvector('english', NEW.content);
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Trigger to automatically update search_vector
-- This ensures search_vector is always up-to-date when chunks are inserted or updated
DROP TRIGGER IF EXISTS chunks_search_vector_update ON chunks;
CREATE TRIGGER chunks_search_vector_update
    BEFORE INSERT OR UPDATE ON chunks
    FOR EACH ROW
    EXECUTE FUNCTION update_search_vector();

-- Function to update the updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Trigger to automatically update updated_at on documents
DROP TRIGGER IF EXISTS documents_updated_at ON documents;
CREATE TRIGGER documents_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW
    EXECUTE FUNCTION update_updated_at_column();

-- Create a view for easy querying of chunks with document metadata
CREATE OR REPLACE VIEW chunks_with_metadata AS
SELECT 
    c.id as chunk_id,
    c.document_id,
    c.content as chunk_content,
    c.chunk_index,
    c.token_count,
    c.embedding,
    c.search_vector,
    c.created_at as chunk_created_at,
    d.title as document_title,
    d.content as document_content,
    d.publication_date,
    d.specialty,
    d.evidence_level,
    d.source_url,
    d.authors,
    d.journal,
    d.doi,
    d.word_count,
    d.created_at as document_created_at,
    d.updated_at as document_updated_at
FROM chunks c
JOIN documents d ON c.document_id = d.id;

-- Grant necessary permissions (adjust as needed for your setup)
-- These are basic permissions for the application user
-- GRANT SELECT, INSERT, UPDATE, DELETE ON documents TO your_app_user;
-- GRANT SELECT, INSERT, UPDATE, DELETE ON chunks TO your_app_user;
-- GRANT SELECT ON chunks_with_metadata TO your_app_user;
-- GRANT USAGE ON SCHEMA public TO your_app_user;
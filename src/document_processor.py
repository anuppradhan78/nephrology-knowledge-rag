"""
Document chunking processor for the Nephrology Knowledge RAG system.

This module provides the DocumentProcessor class that handles chunking of medical
documents into smaller segments suitable for embedding and retrieval, while
maintaining parent-child relationships.
"""

import re
import tiktoken
from typing import List, Dict, Any, Optional, Tuple
from uuid import UUID
from enum import Enum

try:
    from .models import Document, Chunk
except ImportError:
    # Fallback for direct execution
    from models import Document, Chunk


class ChunkingStrategy(Enum):
    """Enumeration of available chunking strategies."""
    FIXED_SIZE = "fixed_size"
    SEMANTIC = "semantic"


class DocumentProcessor:
    """
    Processes documents by chunking them into smaller segments for RAG retrieval.
    
    This class handles both fixed-size chunking with overlap and semantic chunking
    that respects paragraph boundaries. It uses tiktoken for accurate token counting
    and maintains parent-child relationships between documents and chunks.
    """
    
    def __init__(
        self,
        chunk_size: int = 300,
        overlap_size: int = 50,
        encoding_name: str = "cl100k_base",
        min_chunk_size: int = 50
    ):
        """
        Initialize the DocumentProcessor.
        
        Args:
            chunk_size: Target size for chunks in tokens (200-400 recommended)
            overlap_size: Number of tokens to overlap between chunks
            encoding_name: Tiktoken encoding to use (cl100k_base for GPT-3.5/4)
            min_chunk_size: Minimum chunk size to avoid very small chunks
        """
        if not (200 <= chunk_size <= 400):
            raise ValueError("chunk_size should be between 200-400 tokens for optimal retrieval")
        
        if overlap_size >= chunk_size:
            raise ValueError("overlap_size must be smaller than chunk_size")
        
        if min_chunk_size <= 0:
            raise ValueError("min_chunk_size must be positive")
            
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.min_chunk_size = min_chunk_size
        
        # Initialize tiktoken encoder
        try:
            self.encoder = tiktoken.get_encoding(encoding_name)
        except Exception as e:
            raise ValueError(f"Failed to initialize tiktoken encoder '{encoding_name}': {e}")
    
    def count_tokens(self, text: str) -> int:
        """
        Count the number of tokens in a text string.
        
        Args:
            text: Input text to count tokens for
            
        Returns:
            Number of tokens in the text
        """
        if not text:
            return 0
        return len(self.encoder.encode(text))
    
    def process_document(
        self,
        document: Document,
        strategy: ChunkingStrategy = ChunkingStrategy.FIXED_SIZE
    ) -> List[Chunk]:
        """
        Process a document into chunks using the specified strategy.
        
        Args:
            document: Document to process
            strategy: Chunking strategy to use
            
        Returns:
            List of chunks created from the document
        """
        if not document.content:
            return []
        
        if strategy == ChunkingStrategy.FIXED_SIZE:
            return self._chunk_fixed_size(document)
        elif strategy == ChunkingStrategy.SEMANTIC:
            return self._chunk_semantic(document)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")
    
    def _chunk_fixed_size(self, document: Document) -> List[Chunk]:
        """
        Chunk document using fixed-size strategy with overlap.
        
        Args:
            document: Document to chunk
            
        Returns:
            List of fixed-size chunks
        """
        # Tokenize the entire document
        tokens = self.encoder.encode(document.content)
        
        if len(tokens) <= self.chunk_size:
            # Document is smaller than chunk size, return as single chunk
            return [
                Chunk(
                    document_id=document.id,
                    content=document.content,
                    chunk_index=0,
                    token_count=len(tokens)
                )
            ]
        
        chunks = []
        chunk_index = 0
        start_pos = 0
        
        while start_pos < len(tokens):
            # Calculate end position for this chunk
            end_pos = min(start_pos + self.chunk_size, len(tokens))
            
            # Extract tokens for this chunk
            chunk_tokens = tokens[start_pos:end_pos]
            
            # Skip if chunk is too small (except for the last chunk)
            if len(chunk_tokens) < self.min_chunk_size and end_pos < len(tokens):
                start_pos += self.chunk_size - self.overlap_size
                continue
            
            # Decode tokens back to text
            chunk_content = self.encoder.decode(chunk_tokens)
            
            # Create chunk
            chunk = Chunk(
                document_id=document.id,
                content=chunk_content,
                chunk_index=chunk_index,
                token_count=len(chunk_tokens)
            )
            chunks.append(chunk)
            
            chunk_index += 1
            
            # Move start position for next chunk with overlap
            if end_pos >= len(tokens):
                break
            start_pos = end_pos - self.overlap_size
        
        return chunks
    
    def _chunk_semantic(self, document: Document) -> List[Chunk]:
        """
        Chunk document using semantic strategy that respects paragraph boundaries.
        
        Args:
            document: Document to chunk
            
        Returns:
            List of semantic chunks
        """
        # Split document into paragraphs
        paragraphs = self._split_into_paragraphs(document.content)
        
        if not paragraphs:
            return []
        
        chunks = []
        chunk_index = 0
        current_chunk_paragraphs = []
        current_chunk_tokens = 0
        
        for paragraph in paragraphs:
            paragraph_tokens = self.count_tokens(paragraph)
            
            # If single paragraph exceeds chunk size, split it using fixed-size method
            if paragraph_tokens > self.chunk_size:
                # First, add any accumulated paragraphs as a chunk
                if current_chunk_paragraphs:
                    chunk_content = "\n\n".join(current_chunk_paragraphs)
                    chunk = Chunk(
                        document_id=document.id,
                        content=chunk_content,
                        chunk_index=chunk_index,
                        token_count=current_chunk_tokens
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_chunk_paragraphs = []
                    current_chunk_tokens = 0
                
                # Split the large paragraph using fixed-size method
                large_para_chunks = self._split_large_paragraph(
                    paragraph, document.id, chunk_index
                )
                chunks.extend(large_para_chunks)
                chunk_index += len(large_para_chunks)
                continue
            
            # Check if adding this paragraph would exceed chunk size
            if current_chunk_tokens + paragraph_tokens > self.chunk_size and current_chunk_paragraphs:
                # Create chunk from accumulated paragraphs
                chunk_content = "\n\n".join(current_chunk_paragraphs)
                chunk = Chunk(
                    document_id=document.id,
                    content=chunk_content,
                    chunk_index=chunk_index,
                    token_count=current_chunk_tokens
                )
                chunks.append(chunk)
                chunk_index += 1
                
                # Start new chunk with current paragraph
                current_chunk_paragraphs = [paragraph]
                current_chunk_tokens = paragraph_tokens
            else:
                # Add paragraph to current chunk
                current_chunk_paragraphs.append(paragraph)
                current_chunk_tokens += paragraph_tokens
        
        # Add final chunk if there are remaining paragraphs
        if current_chunk_paragraphs and current_chunk_tokens >= self.min_chunk_size:
            chunk_content = "\n\n".join(current_chunk_paragraphs)
            chunk = Chunk(
                document_id=document.id,
                content=chunk_content,
                chunk_index=chunk_index,
                token_count=current_chunk_tokens
            )
            chunks.append(chunk)
        
        return chunks
    
    def _split_into_paragraphs(self, text: str) -> List[str]:
        """
        Split text into paragraphs, handling various paragraph separators.
        
        Args:
            text: Input text to split
            
        Returns:
            List of paragraph strings
        """
        # Split on double newlines, but also handle other common paragraph separators
        paragraphs = re.split(r'\n\s*\n', text.strip())
        
        # Filter out empty paragraphs and strip whitespace
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        return paragraphs
    
    def _split_large_paragraph(
        self, 
        paragraph: str, 
        document_id: UUID, 
        start_chunk_index: int
    ) -> List[Chunk]:
        """
        Split a large paragraph that exceeds chunk size using sentence boundaries.
        
        Args:
            paragraph: Large paragraph to split
            document_id: ID of parent document
            start_chunk_index: Starting index for chunks
            
        Returns:
            List of chunks from the large paragraph
        """
        # Try to split by sentences first
        sentences = self._split_into_sentences(paragraph)
        
        if len(sentences) <= 1:
            # If we can't split into sentences, fall back to fixed-size chunking
            return self._fixed_size_split_text(paragraph, document_id, start_chunk_index)
        
        chunks = []
        chunk_index = start_chunk_index
        current_chunk_sentences = []
        current_chunk_tokens = 0
        
        for sentence in sentences:
            sentence_tokens = self.count_tokens(sentence)
            
            # If single sentence exceeds chunk size, split it using fixed-size method
            if sentence_tokens > self.chunk_size:
                # First, add any accumulated sentences as a chunk
                if current_chunk_sentences:
                    chunk_content = " ".join(current_chunk_sentences)
                    chunk = Chunk(
                        document_id=document_id,
                        content=chunk_content,
                        chunk_index=chunk_index,
                        token_count=current_chunk_tokens
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    current_chunk_sentences = []
                    current_chunk_tokens = 0
                
                # Split the large sentence using fixed-size method
                large_sentence_chunks = self._fixed_size_split_text(
                    sentence, document_id, chunk_index
                )
                chunks.extend(large_sentence_chunks)
                chunk_index += len(large_sentence_chunks)
                continue
            
            # Check if adding this sentence would exceed chunk size
            if current_chunk_tokens + sentence_tokens > self.chunk_size and current_chunk_sentences:
                # Create chunk from accumulated sentences
                chunk_content = " ".join(current_chunk_sentences)
                chunk = Chunk(
                    document_id=document_id,
                    content=chunk_content,
                    chunk_index=chunk_index,
                    token_count=current_chunk_tokens
                )
                chunks.append(chunk)
                chunk_index += 1
                
                # Start new chunk with current sentence
                current_chunk_sentences = [sentence]
                current_chunk_tokens = sentence_tokens
            else:
                # Add sentence to current chunk
                current_chunk_sentences.append(sentence)
                current_chunk_tokens += sentence_tokens
        
        # Add final chunk if there are remaining sentences
        if current_chunk_sentences and current_chunk_tokens >= self.min_chunk_size:
            chunk_content = " ".join(current_chunk_sentences)
            chunk = Chunk(
                document_id=document_id,
                content=chunk_content,
                chunk_index=chunk_index,
                token_count=current_chunk_tokens
            )
            chunks.append(chunk)
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences using simple regex patterns.
        
        Args:
            text: Input text to split
            
        Returns:
            List of sentence strings
        """
        # Simple sentence splitting - can be improved with more sophisticated NLP
        # Split on sentence endings, but be careful with abbreviations
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        
        # Filter out empty sentences and strip whitespace
        sentences = [s.strip() for s in sentences if s.strip()]
        
        return sentences
    
    def _fixed_size_split_text(
        self, 
        text: str, 
        document_id: UUID, 
        start_chunk_index: int
    ) -> List[Chunk]:
        """
        Split text using fixed-size method as fallback for very large content.
        
        Args:
            text: Text to split
            document_id: ID of parent document
            start_chunk_index: Starting index for chunks
            
        Returns:
            List of fixed-size chunks
        """
        tokens = self.encoder.encode(text)
        chunks = []
        chunk_index = start_chunk_index
        start_pos = 0
        
        while start_pos < len(tokens):
            end_pos = min(start_pos + self.chunk_size, len(tokens))
            chunk_tokens = tokens[start_pos:end_pos]
            
            if len(chunk_tokens) >= self.min_chunk_size or end_pos >= len(tokens):
                chunk_content = self.encoder.decode(chunk_tokens)
                chunk = Chunk(
                    document_id=document_id,
                    content=chunk_content,
                    chunk_index=chunk_index,
                    token_count=len(chunk_tokens)
                )
                chunks.append(chunk)
                chunk_index += 1
            
            if end_pos >= len(tokens):
                break
            start_pos = end_pos - self.overlap_size
        
        return chunks
    
    def get_chunk_statistics(self, chunks: List[Chunk]) -> Dict[str, Any]:
        """
        Calculate statistics for a list of chunks.
        
        Args:
            chunks: List of chunks to analyze
            
        Returns:
            Dictionary containing chunk statistics
        """
        if not chunks:
            return {
                "total_chunks": 0,
                "total_tokens": 0,
                "avg_tokens_per_chunk": 0,
                "min_tokens": 0,
                "max_tokens": 0,
                "token_distribution": {}
            }
        
        token_counts = [chunk.token_count for chunk in chunks]
        
        return {
            "total_chunks": len(chunks),
            "total_tokens": sum(token_counts),
            "avg_tokens_per_chunk": sum(token_counts) / len(token_counts),
            "min_tokens": min(token_counts),
            "max_tokens": max(token_counts),
            "token_distribution": {
                "under_200": len([t for t in token_counts if t < 200]),
                "200_300": len([t for t in token_counts if 200 <= t < 300]),
                "300_400": len([t for t in token_counts if 300 <= t < 400]),
                "over_400": len([t for t in token_counts if t >= 400])
            }
        }
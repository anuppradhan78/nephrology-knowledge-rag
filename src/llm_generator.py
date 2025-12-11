"""
LLM Generator for the Nephrology Knowledge RAG system.

This module handles LLM generation using OpenAI's API, including prompt construction,
answer generation, and citation extraction.
"""

import os
import logging
from typing import List, Dict, Any, Optional, Tuple
import time
from datetime import datetime

try:
    import openai
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from .models import SearchResult, Citation
    from .langsmith_tracer import get_tracer, trace_generation
except ImportError:
    from models import SearchResult, Citation
    from langsmith_tracer import get_tracer, trace_generation

# Set up logging
logger = logging.getLogger(__name__)


class LLMGeneratorError(Exception):
    """Custom exception for LLMGenerator operations."""
    pass


class LLMGenerator:
    """
    LLM generator for creating grounded answers with citations.
    
    This class handles:
    - Prompt construction with retrieved context
    - OpenAI API calls for answer generation
    - Citation extraction from parent documents
    - Response formatting and validation
    """
    
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.1):
        """
        Initialize LLMGenerator with OpenAI configuration.
        
        Args:
            model: OpenAI model to use for generation
            temperature: Temperature for generation (0.0 = deterministic)
        """
        self.model = model
        self.temperature = temperature
        self.client = None
        self.tracer = get_tracer()
        
        # Initialize OpenAI client if available
        if OPENAI_AVAILABLE:
            try:
                api_key = os.getenv("OPENAI_API_KEY")
                if not api_key:
                    raise LLMGeneratorError("OPENAI_API_KEY not found in environment")
                
                self.client = OpenAI(api_key=api_key)
                logger.info(f"LLMGenerator initialized with model: {model}")
                
            except Exception as e:
                logger.error(f"Failed to initialize OpenAI client: {e}")
                raise LLMGeneratorError(f"OpenAI initialization failed: {e}")
        else:
            raise LLMGeneratorError("OpenAI library not available. Install with: pip install openai")
    
    @trace_generation
    def generate_answer(self, query: str, context: str, 
                       parent_documents: List[Dict[str, Any]]) -> Tuple[str, List[Citation]]:
        """
        Generate an answer using LLM with retrieved context.
        
        Args:
            query: User query
            context: Assembled context from parent documents
            parent_documents: List of parent document dictionaries for citations
            
        Returns:
            Tuple of (generated answer, list of citations)
            
        Raises:
            LLMGeneratorError: If generation fails
        """
        try:
            start_time = time.time()
            
            # Estimate context tokens
            context_token_count = len(context) // 4  # Rough approximation
            
            # Log generation inputs for tracing
            if self.tracer.is_enabled():
                inputs = self.tracer.log_generation_inputs(query, context, context_token_count)
                logger.debug(f"Generation inputs logged: {inputs}")
            
            # Construct prompt
            prompt = self._construct_prompt(query, context)
            
            # Generate answer using OpenAI
            logger.info(f"Generating answer for query: '{query}' with {context_token_count} context tokens")
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": self._get_system_prompt()
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=self.temperature,
                max_tokens=1000,  # Reasonable limit for answers
                top_p=0.9,
                frequency_penalty=0.0,
                presence_penalty=0.0
            )
            
            # Extract answer
            answer = response.choices[0].message.content.strip()
            
            # Extract citations from parent documents
            citations = self._extract_citations(parent_documents)
            
            generation_time = (time.time() - start_time) * 1000
            logger.info(f"Answer generated in {generation_time:.2f}ms, {len(answer)} characters")
            
            # Log generation outputs for tracing
            if self.tracer.is_enabled():
                citation_dicts = [citation.model_dump() for citation in citations]
                outputs = self.tracer.log_generation_outputs(answer, citation_dicts, generation_time)
                logger.debug(f"Generation outputs logged: {outputs}")
            
            return answer, citations
            
        except Exception as e:
            logger.error(f"Answer generation failed: {e}")
            raise LLMGeneratorError(f"Generation failed: {e}")
    
    def _get_system_prompt(self) -> str:
        """
        Get the system prompt for the LLM.
        
        Returns:
            System prompt string
        """
        return """You are a knowledgeable medical AI assistant specializing in nephrology. 
Your role is to provide accurate, evidence-based answers to medical questions using the provided context.

Guidelines:
1. Base your answers strictly on the provided context
2. If the context doesn't contain enough information, say so clearly
3. Cite specific sources when making claims
4. Use clear, professional medical language
5. Acknowledge limitations and recommend consulting healthcare providers
6. Do not provide treatment recommendations without proper context
7. Focus on educational information rather than diagnostic advice

Remember: This is for educational purposes only and should not replace professional medical consultation."""
    
    def _construct_prompt(self, query: str, context: str) -> str:
        """
        Construct the user prompt with query and context.
        
        Args:
            query: User query
            context: Retrieved context
            
        Returns:
            Formatted prompt string
        """
        return f"""Based on the following medical literature context, please answer the question below.

Context:
{context}

Question: {query}

Please provide a comprehensive answer based on the context above. If you reference specific information, please indicate which source it comes from by mentioning the document title. If the context doesn't contain sufficient information to answer the question, please state that clearly."""
    
    def _extract_citations(self, parent_documents: List[Dict[str, Any]]) -> List[Citation]:
        """
        Extract citations from parent documents.
        
        Args:
            parent_documents: List of parent document dictionaries
            
        Returns:
            List of Citation objects
        """
        citations = []
        
        for doc in parent_documents:
            try:
                citation = Citation(
                    document_id=doc["id"],
                    title=doc["title"],
                    authors=doc.get("authors", []),
                    journal=doc.get("journal"),
                    publication_date=doc.get("publication_date"),
                    doi=doc.get("doi"),
                    source_url=doc.get("source_url"),
                    relevance_score=None  # Could be calculated based on search scores
                )
                citations.append(citation)
                
            except Exception as e:
                logger.warning(f"Failed to create citation for document {doc.get('id', 'unknown')}: {e}")
                continue
        
        logger.info(f"Extracted {len(citations)} citations from {len(parent_documents)} documents")
        return citations
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for text using OpenAI's embedding model.
        
        Args:
            text: Text to embed
            
        Returns:
            List of embedding values
            
        Raises:
            LLMGeneratorError: If embedding generation fails
        """
        try:
            logger.debug(f"Generating embedding for text: {text[:100]}...")
            
            response = self.client.embeddings.create(
                model="text-embedding-ada-002",
                input=text
            )
            
            embedding = response.data[0].embedding
            logger.debug(f"Generated embedding with {len(embedding)} dimensions")
            
            return embedding
            
        except Exception as e:
            logger.error(f"Embedding generation failed: {e}")
            raise LLMGeneratorError(f"Embedding generation failed: {e}")
    
    def estimate_tokens(self, text: str) -> int:
        """
        Estimate the number of tokens in text.
        
        Args:
            text: Text to count tokens for
            
        Returns:
            Estimated number of tokens
        """
        # Rough approximation: 1 token ≈ 4 characters
        return len(text) // 4
    
    def validate_answer(self, answer: str, min_length: int = 50) -> bool:
        """
        Validate generated answer quality.
        
        Args:
            answer: Generated answer
            min_length: Minimum acceptable answer length
            
        Returns:
            True if answer is valid, False otherwise
        """
        if not answer or len(answer.strip()) < min_length:
            return False
        
        # Check for common failure patterns
        failure_patterns = [
            "I don't have enough information",
            "The context doesn't contain",
            "I cannot answer",
            "Sorry, I can't help"
        ]
        
        answer_lower = answer.lower()
        for pattern in failure_patterns:
            if pattern.lower() in answer_lower and len(answer) < 200:
                return False
        
        return True
# LangSmith Tracing Integration

This document explains how to use the LangSmith tracing integration in the Nephrology Knowledge RAG system.

## Overview

The RAG system includes comprehensive LangSmith tracing that monitors:
- **Hybrid Search**: BM25 and vector similarity search operations
- **Parent Document Retrieval**: Document fetching and context assembly
- **LLM Generation**: Answer generation and citation extraction
- **Complete Pipeline**: End-to-end RAG execution

## Setup

### 1. Install Dependencies

LangSmith is already included in `requirements.txt`:

```bash
pip install langsmith>=0.0.87
```

### 2. Environment Configuration

Add these variables to your `.env` file:

```bash
# LangSmith API Key for tracing and observability
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=nephrology-rag

# Enable tracing (set to "true" to enable)
LANGSMITH_TRACING_V2=true
```

### 3. Get LangSmith API Key

1. Sign up at [LangSmith](https://smith.langchain.com/)
2. Create a new project or use an existing one
3. Generate an API key from your account settings
4. Add the API key to your `.env` file

## Usage

### Automatic Tracing

All RAG components are automatically traced when you use the system normally:

```python
from src.rag_orchestrator import NephrologyRAG
from src.models import SearchFilters

# Initialize RAG system (components will auto-trace)
rag_system = NephrologyRAG(search_engine, document_retriever, llm_generator)

# Execute query - automatically traced
response = rag_system.query(
    query="What are the treatment options for stage 4 CKD?",
    filters=SearchFilters(specialty="nephrology")
)

# Trace URL is included in response
if response.trace_url:
    print(f"View trace: {response.trace_url}")
```

### Manual Tracing

You can also use tracing decorators manually:

```python
from src.langsmith_tracer import trace_search, trace_retrieval, trace_generation

@trace_search
def my_search_function(query):
    # Your search logic here
    return results

@trace_retrieval
def my_retrieval_function(search_results):
    # Your retrieval logic here
    return documents

@trace_generation
def my_generation_function(query, context):
    # Your generation logic here
    return answer
```

### Tracer Instance

Get the global tracer instance for advanced usage:

```python
from src.langsmith_tracer import get_tracer

tracer = get_tracer()

# Check if tracing is enabled
if tracer.is_enabled():
    print("Tracing is active")
    
# Get trace URL
trace_url = tracer.get_trace_url()
if trace_url:
    print(f"Current trace: {trace_url}")
```

## Demonstration

Run the complete tracing demonstration:

```bash
python demos/demo_langsmith_tracing.py
```

This script demonstrates:
- Complete RAG pipeline with tracing
- Search-only operations
- Context preview functionality
- System validation and information

## What Gets Traced

### Search Operations
- Query text and embedding generation
- Applied metadata filters
- BM25 and vector search results
- Score distributions and statistics
- Retrieved chunk previews

### Retrieval Operations
- Document IDs being retrieved
- Parent document metadata
- Context assembly process
- Token counts and timing

### Generation Operations
- Query and context inputs
- Generated answers
- Citation extraction
- Token estimates and timing

### Pipeline Operations
- Complete end-to-end execution
- Component timing breakdown
- Final response metadata
- Applied filters and settings

## LangSmith Dashboard

When tracing is enabled, you can view detailed traces in the LangSmith dashboard:

1. Go to [https://smith.langchain.com/](https://smith.langchain.com/)
2. Navigate to your project (e.g., "nephrology-rag")
3. View traces for each RAG execution
4. Drill down into individual components
5. Analyze performance and debug issues

### Trace Information Includes:
- **Inputs/Outputs**: All function inputs and outputs
- **Timing**: Latency for each component
- **Metadata**: Search scores, token counts, filters
- **Errors**: Detailed error information if failures occur
- **Hierarchy**: Nested view of pipeline execution

## Troubleshooting

### Tracing Not Working

1. **Check Environment Variables**:
   ```bash
   echo $LANGSMITH_API_KEY
   echo $LANGSMITH_TRACING_V2
   ```

2. **Verify API Key**: Ensure your LangSmith API key is valid

3. **Check Project Name**: Verify the project exists in LangSmith

4. **Test Connection**:
   ```python
   from src.langsmith_tracer import get_tracer
   tracer = get_tracer()
   print(f"Tracing enabled: {tracer.is_enabled()}")
   ```

### Common Issues

- **"LANGSMITH_API_KEY not found"**: Add API key to `.env` file
- **"Tracing disabled"**: Set `LANGSMITH_TRACING_V2=true`
- **No traces appearing**: Check project name and API key validity
- **Import errors**: Ensure `langsmith` package is installed

### Performance Impact

- Tracing adds minimal overhead (~5-10ms per operation)
- Can be disabled by setting `LANGSMITH_TRACING_V2=false`
- Gracefully degrades if LangSmith is unavailable

## Testing

Run the tracing integration tests:

```bash
python tests/test_tracing.py
```

This validates:
- Tracer initialization
- Decorator functionality
- Logging methods
- Component integration

## Benefits

### Development
- **Debug Issues**: See exactly what's happening in each step
- **Optimize Performance**: Identify bottlenecks in the pipeline
- **Validate Results**: Inspect search results and context assembly

### Production
- **Monitor Quality**: Track retrieval and generation quality
- **Performance Monitoring**: Monitor latency and throughput
- **Error Tracking**: Detailed error information and stack traces

### Research
- **Experiment Tracking**: Compare different configurations
- **Result Analysis**: Analyze search result quality over time
- **A/B Testing**: Compare different RAG approaches

## Next Steps

1. **Enable Tracing**: Set up your LangSmith account and API key
2. **Run Demo**: Execute `python demos/demo_langsmith_tracing.py` to see tracing in action
3. **Explore Dashboard**: Use the LangSmith dashboard to analyze traces
4. **Customize Logging**: Add custom metadata to traces for your use case
5. **Monitor Production**: Use tracing to monitor your RAG system in production
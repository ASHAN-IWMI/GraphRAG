# Troubleshooting Guide

## Common Issues and Solutions

### 1. API Key Issues

#### Problem: "Groq API key must be provided"
```python
ValueError: Groq API key must be provided or set in GROQ_API_KEY env var
```

**Solutions:**
```bash
# Option 1: Set environment variable
export GROQ_API_KEY='your-api-key-here'

# Option 2: Pass directly to constructor
graphrag = GroqGraphRAG(api_key='your-api-key-here')

# Option 3: Add to your shell profile
echo 'export GROQ_API_KEY="your-key"' >> ~/.bashrc
source ~/.bashrc
```

**Get API Key:**
- Visit: https://console.groq.com/
- Sign up for free account
- Generate API key in dashboard

---

### 2. Rate Limiting

#### Problem: "Rate limit exceeded"
```python
groq.RateLimitError: Rate limit exceeded
```

**Solutions:**

```python
import time
from functools import wraps

def retry_with_backoff(max_retries=3):
    """Decorator for exponential backoff"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if "rate limit" in str(e).lower() and attempt < max_retries - 1:
                        wait_time = 2 ** attempt
                        print(f"Rate limit hit, waiting {wait_time}s...")
                        time.sleep(wait_time)
                    else:
                        raise
        return wrapper
    return decorator

# Modify the GraphRAG class
graphrag._call_llm = retry_with_backoff()(graphrag._call_llm)
```

**Best Practices:**
- Process documents in smaller batches
- Add delays between API calls
- Use faster models (llama3-8b) for bulk processing
- Upgrade to paid tier for higher limits

---

### 3. Poor Extraction Quality

#### Problem: Entities and relationships aren't being extracted properly

**Diagnostic:**
```python
# Check what's being extracted
for chunk in graphrag.chunks[:3]:
    print(f"Chunk: {chunk.text[:100]}...")
    
# Check entity quality
for name, entity in list(graphrag.entities.items())[:10]:
    print(f"{name} ({entity.type}): {entity.description}")
```

**Solutions:**

1. **Adjust chunk size:**
```python
# Too large chunks = poor extraction
graphrag = GroqGraphRAG(chunk_size=400)  # Try smaller

# Too small chunks = lost context
graphrag = GroqGraphRAG(chunk_size=800)  # Try larger
```

2. **Change model:**
```python
# Try different models
graphrag = GroqGraphRAG(model="mixtral-8x7b-32768")  # Best quality
graphrag = GroqGraphRAG(model="llama3-70b-8192")     # Good balance
```

3. **Improve document quality:**
- Clean up OCR errors
- Remove headers/footers
- Fix formatting issues
- Split very long documents

---

### 4. Memory Issues

#### Problem: Out of memory when processing large documents

**Solutions:**

1. **Batch processing:**
```python
batch_size = 10
for i in range(0, len(documents), batch_size):
    batch = documents[i:i+batch_size]
    graphrag.index_documents(batch)
    graphrag.save_index(f'checkpoint_{i}.json')
    
    # Clear memory
    import gc
    gc.collect()
```

2. **Reduce chunk overlap:**
```python
# Less overlap = fewer chunks
graphrag = GroqGraphRAG(chunk_overlap=50)  # Default is 100
```

3. **Process incrementally:**
```python
# Index new documents separately
graphrag.load_index('existing.json')
new_chunks = graphrag.chunk_documents(new_docs)
graphrag.extract_elements(new_chunks)
graphrag.build_graph()
```

---

### 5. JSON Parsing Errors

#### Problem: "Error parsing JSON for chunk"
```python
json.JSONDecodeError: Expecting value: line 1 column 1
```

**Diagnostic:**
```python
# Check raw LLM output
result = graphrag._call_llm("Test prompt", "Test system")
print(result)
```

**Solutions:**

1. **Improve prompt clarity:**
The model might not be returning valid JSON. This is handled automatically, but if it persists:

```python
# Check that the model is returning structured output
# The implementation already handles this, but you can add validation:

import json
import re

def extract_json(text):
    """Extract JSON from text that might have markdown"""
    # Remove markdown code blocks
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    
    # Find JSON object
    match = re.search(r'\{.*\}', text, re.DOTALL)
    if match:
        return json.loads(match.group())
    return None
```

2. **Switch models:**
Some models are better at structured output:
```python
graphrag = GroqGraphRAG(model="gemma-7b-it")  # Good for structured data
```

---

### 6. Empty or Missing Results

#### Problem: No entities extracted / No communities found

**Diagnostic:**
```python
print(f"Chunks: {len(graphrag.chunks)}")
print(f"Entities: {len(graphrag.entities)}")
print(f"Relationships: {len(graphrag.relationships)}")
print(f"Graph nodes: {len(graphrag.graph.nodes())}")
```

**Solutions:**

1. **Check document content:**
```python
# Verify documents aren't empty
for doc in documents:
    print(f"{doc['id']}: {len(doc['text'])} characters")
```

2. **Lower chunk size:**
```python
# Very small documents need smaller chunks
graphrag = GroqGraphRAG(chunk_size=200)
```

3. **Check API responses:**
```python
# Add logging to see what's happening
import logging
logging.basicConfig(level=logging.DEBUG)
```

---

### 7. Slow Performance

#### Problem: Indexing takes too long

**Optimization strategies:**

1. **Use faster model:**
```python
graphrag = GroqGraphRAG(model="llama3-8b-8192")  # Fastest
```

2. **Increase chunk size:**
```python
# Fewer chunks = fewer API calls
graphrag = GroqGraphRAG(chunk_size=800)
```

3. **Parallel processing:**
```python
from concurrent.futures import ThreadPoolExecutor

def process_chunk(chunk):
    # Process single chunk
    pass

with ThreadPoolExecutor(max_workers=3) as executor:
    executor.map(process_chunk, chunks)
```

4. **Profile the code:**
```python
import time

start = time.time()
graphrag.index_documents(documents)
print(f"Indexing took: {time.time() - start:.2f}s")
```

---

### 8. Poor Query Results

#### Problem: Answers don't match expectations

**Diagnostic:**
```python
# Test both query modes
global_answer = graphrag.query_global(question)
local_answer = graphrag.query_local(question)

print("Global:", global_answer)
print("Local:", local_answer)
```

**Solutions:**

1. **Choose right query mode:**
   - Global: "What are the main themes?"
   - Local: "Tell me about entity X"

2. **Adjust top-k:**
```python
# Consider more communities/entities
answer = graphrag.query_global(question, top_k=7)
answer = graphrag.query_local(question, top_k=5)
```

3. **Check community summaries:**
```python
for comm in graphrag.communities:
    print(f"{comm.title}: {comm.summary[:200]}...")
```

4. **Improve indexing:**
Re-index with better configuration:
```python
config = get_config('high_quality')
graphrag = create_graphrag_from_config(config)
```

---

### 9. Graph Visualization Issues

#### Problem: Visualization not working or looks bad

**Solutions:**

1. **Check matplotlib backend:**
```python
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
```

2. **Adjust figure size:**
```python
visualize_graph(graphrag, figsize=(30, 24))  # Larger
```

3. **Simplify graph:**
```python
# Too many nodes? Sample the graph
import networkx as nx
sample_nodes = list(graphrag.graph.nodes())[:50]
subgraph = graphrag.graph.subgraph(sample_nodes)
```

---

### 10. Installation Issues

#### Problem: Dependencies not installing

**Solutions:**

1. **Use virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. **Update pip:**
```bash
pip install --upgrade pip setuptools wheel
```

3. **Install dependencies individually:**
```bash
pip install groq
pip install networkx
pip install numpy scikit-learn
pip install python-louvain
pip install matplotlib
```

4. **Check Python version:**
```bash
python --version  # Should be 3.8+
```

---

## Performance Benchmarks

### Typical Processing Times

```
Document Size: 1000 words
├─ Chunking: <1s
├─ Extraction: 5-15s (per chunk)
├─ Graph building: <1s
├─ Community detection: 1-3s
└─ Summarization: 10-30s (per community)

For 10 documents (10,000 words):
├─ Mixtral 8x7B: 5-10 minutes
├─ Llama3 70B: 3-7 minutes
└─ Llama3 8B: 2-4 minutes
```

### Memory Usage

```
1000 entities:   ~50 MB
10000 entities:  ~500 MB
100000 entities: ~5 GB
```

---

## Debug Checklist

When things aren't working:

- [ ] API key set correctly
- [ ] Model name is valid
- [ ] Documents are not empty
- [ ] Chunk size is appropriate
- [ ] Network connection is stable
- [ ] Sufficient memory available
- [ ] Python version is 3.8+
- [ ] All dependencies installed
- [ ] Groq API is operational (check status.groq.com)
- [ ] Rate limits not exceeded

---

## Getting Help

1. **Check logs:**
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

2. **Test with minimal example:**
```python
from graphrag_groq import GroqGraphRAG

docs = [{'id': 'test', 'text': 'Simple test document about AI.'}]
graphrag = GroqGraphRAG()
graphrag.index_documents(docs)
```

3. **Verify Groq API:**
```python
from groq import Groq
client = Groq()
response = client.chat.completions.create(
    model="mixtral-8x7b-32768",
    messages=[{"role": "user", "content": "test"}]
)
print(response.choices[0].message.content)
```

4. **Check GitHub issues:**
   - Search existing issues
   - Create new issue with:
     - Error message
     - Minimal reproduction code
     - Environment details (OS, Python version)

---

## FAQ

**Q: Which model should I use?**
A: Mixtral-8x7B for quality, Llama3-8B for speed, Llama3-70B for balance.

**Q: How many documents can I process?**
A: Limited by memory. Typically 1000-10000 documents easily.

**Q: Can I use this for production?**
A: Yes, but consider rate limits and implement proper error handling.

**Q: How accurate is the extraction?**
A: 70-90% accuracy typical. Depends on document quality and model choice.

**Q: Can I customize the prompts?**
A: Yes, modify the `_call_llm` method in `GroqGraphRAG` class.

**Q: How do I improve answer quality?**
A: Better chunking, more communities, higher quality summaries.

**Q: Is my data sent to Groq?**
A: Yes, text is sent to Groq API. Don't use for sensitive/private data without review.

**Q: Can I run this offline?**
A: No, requires internet connection for Groq API.

# Advanced GraphRAG with Groq API

A production-ready implementation of Microsoft's GraphRAG (Graph-based Retrieval-Augmented Generation) using free LLM models from Groq API.

## 🌟 Features

- **Complete GraphRAG Pipeline**: Full implementation of indexing and query stages
- **Free LLM Models**: Uses Groq's free API with models like Mixtral-8x7B, Llama3-70B, Gemma-7B
- **Knowledge Graph Construction**: Automated entity and relationship extraction
- **Community Detection**: Hierarchical clustering using Louvain algorithm
- **Dual Query Modes**: 
  - Global queries for broad topics (uses community summaries)
  - Local queries for specific entities (uses graph structure)
- **Persistent Storage**: Save and load indexed graphs
- **Production Ready**: Error handling, type hints, comprehensive logging

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     INDEXING STAGE                           │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  1. Document Chunking                                        │
│     └─> Split documents into overlapping chunks             │
│                                                               │
│  2. Element Extraction (via Groq LLM)                        │
│     ├─> Entities (people, orgs, concepts)                   │
│     ├─> Relationships (connections between entities)        │
│     └─> Claims (factual assertions)                         │
│                                                               │
│  3. Graph Construction                                        │
│     └─> Build NetworkX graph with entities as nodes         │
│                                                               │
│  4. Community Detection                                       │
│     └─> Louvain algorithm for clustering                    │
│                                                               │
│  5. Community Summarization (via Groq LLM)                   │
│     └─> Generate summaries for each community               │
│                                                               │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                      QUERY STAGE                             │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  Global Query Mode:                                          │
│  ├─> Rank communities by relevance                          │
│  ├─> Select top-k community summaries                       │
│  └─> Generate answer from summaries (via Groq LLM)          │
│                                                               │
│  Local Query Mode:                                           │
│  ├─> Find relevant entities                                 │
│  ├─> Gather entity relationships                            │
│  └─> Generate answer from specific data (via Groq LLM)      │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

## 📦 Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Set up Groq API key
export GROQ_API_KEY='your-api-key-here'
```

Get your free Groq API key at: https://console.groq.com/

## 🚀 Quick Start

```python
from graphrag_groq import GroqGraphRAG

# Initialize
graphrag = GroqGraphRAG(
    model="mixtral-8x7b-32768",  # or "llama3-70b-8192", "gemma-7b-it"
    chunk_size=600,
    chunk_overlap=100
)

# Index your documents
documents = [
    {
        'id': 'doc1',
        'text': 'Your document text here...'
    },
    # ... more documents
]

graphrag.index_documents(documents, verbose=True)

# Query with global mode (broad questions)
answer = graphrag.query_global("What are the main themes in the documents?")
print(answer)

# Query with local mode (specific questions)
answer = graphrag.query_local("Tell me about entity X")
print(answer)

# Save the index for later use
graphrag.save_index('my_graph.json')

# Load previously saved index
graphrag.load_index('my_graph.json')
```

## 🎯 Available Models on Groq

| Model | Context Window | Best For |
|-------|---------------|----------|
| mixtral-8x7b-32768 | 32K tokens | Balanced performance, great for most tasks |
| llama3-70b-8192 | 8K tokens | High quality, excellent reasoning |
| llama3-8b-8192 | 8K tokens | Fast, good for simple extraction |
| gemma-7b-it | 8K tokens | Efficient, good for structured outputs |

## 🔧 Advanced Usage

### Custom Chunk Sizes

```python
# For technical documents with dense information
graphrag = GroqGraphRAG(
    chunk_size=400,
    chunk_overlap=50
)

# For narrative text
graphrag = GroqGraphRAG(
    chunk_size=800,
    chunk_overlap=150
)
```

### Processing Large Document Collections

```python
from tqdm import tqdm

# Process documents in batches
batch_size = 10
for i in tqdm(range(0, len(documents), batch_size)):
    batch = documents[i:i+batch_size]
    graphrag.index_documents(batch, verbose=False)
```

### Accessing Graph Data

```python
# Get all entities
for name, entity in graphrag.entities.items():
    print(f"{name} ({entity.type}): {entity.description}")

# Get relationships for an entity
entity_name = "GraphRAG"
for rel in graphrag.relationships:
    if rel.source == entity_name or rel.target == entity_name:
        print(f"{rel.source} -> {rel.target}: {rel.description}")

# Analyze community structure
for community in graphrag.communities:
    print(f"\n{community.title}")
    print(f"Entities: {len(community.entities)}")
    print(f"Summary: {community.summary}")
```

### Graph Analysis

```python
import networkx as nx

# Get graph statistics
print(f"Nodes: {len(graphrag.graph.nodes())}")
print(f"Edges: {len(graphrag.graph.edges())}")
print(f"Density: {nx.density(graphrag.graph)}")

# Find most central entities
centrality = nx.degree_centrality(graphrag.graph)
top_entities = sorted(centrality.items(), key=lambda x: x[1], reverse=True)[:10]
print("Most central entities:", top_entities)

# Find shortest path between entities
path = nx.shortest_path(graphrag.graph, "Entity1", "Entity2")
print("Path:", " -> ".join(path))
```

## 📊 Performance Optimization

### 1. **Batch Processing**
Process large document collections in batches to manage memory:

```python
batch_size = 20
for i in range(0, len(documents), batch_size):
    batch = documents[i:i+batch_size]
    graphrag.index_documents(batch)
    graphrag.save_index(f'index_batch_{i}.json')
```

### 2. **Selective Indexing**
Index only changed documents:

```python
# Load existing index
graphrag.load_index('existing_index.json')

# Add new documents
new_chunks = graphrag.chunk_documents(new_documents)
graphrag.extract_elements(new_chunks)
graphrag.build_graph()
graphrag.detect_communities()
graphrag.summarize_communities()
```

### 3. **Caching**
Cache LLM responses for repeated queries:

```python
from functools import lru_cache

@lru_cache(maxsize=100)
def cached_query(question):
    return graphrag.query_global(question)
```

## 🎨 Use Cases

### 1. **Research Paper Analysis**
```python
# Index a collection of research papers
papers = [{'id': paper.id, 'text': paper.abstract + paper.body} 
          for paper in research_papers]
graphrag.index_documents(papers)

# Find related work
answer = graphrag.query_global("What are the main research directions in this field?")

# Find specific methodology
answer = graphrag.query_local("How does paper X approach problem Y?")
```

### 2. **Corporate Knowledge Base**
```python
# Index company documents
docs = [{'id': doc.name, 'text': doc.content} 
        for doc in company_documents]
graphrag.index_documents(docs)

# Answer policy questions
answer = graphrag.query_global("What is our remote work policy?")

# Find specific procedures
answer = graphrag.query_local("How do I request vacation time?")
```

### 3. **Legal Document Analysis**
```python
# Index legal documents
cases = [{'id': case.id, 'text': case.full_text} 
         for case in legal_cases]
graphrag.index_documents(cases)

# Find precedents
answer = graphrag.query_global("What are relevant cases for copyright infringement?")

# Analyze specific case
answer = graphrag.query_local("What was the ruling in Case X?")
```

## 🔍 How It Works

### Element Extraction

The system uses LLMs to extract structured information:

```
Input Text → LLM Prompt → JSON Output
{
  "entities": [
    {"name": "GraphRAG", "type": "CONCEPT", "description": "..."}
  ],
  "relationships": [
    {"source": "GraphRAG", "target": "Knowledge Graph", ...}
  ],
  "claims": [
    {"subject": "GraphRAG", "object": "Microsoft", ...}
  ]
}
```

### Community Detection

Uses Louvain algorithm to find clusters:
- Optimizes modularity score
- Identifies tightly connected entity groups
- Creates hierarchical community structure

### Query Processing

**Global Mode:**
1. Rank all communities by keyword relevance
2. Select top-k most relevant communities
3. Use community summaries as context
4. Generate comprehensive answer

**Local Mode:**
1. Identify entities mentioned in question
2. Gather immediate relationships
3. Use specific entity data as context
4. Generate precise answer

## 🐛 Troubleshooting

### Error: "Groq API key must be provided"
```bash
export GROQ_API_KEY='your-key-here'
# Or in Python:
graphrag = GroqGraphRAG(api_key='your-key-here')
```

### Error: "Rate limit exceeded"
Groq has rate limits. Use exponential backoff:
```python
import time

def call_with_retry(func, max_retries=3):
    for i in range(max_retries):
        try:
            return func()
        except Exception as e:
            if i < max_retries - 1:
                time.sleep(2 ** i)
            else:
                raise
```

### Poor extraction quality
- Try different models (Mixtral vs Llama3)
- Adjust chunk size (smaller for dense text)
- Increase temperature for more creative extraction

### Memory issues with large graphs
- Process documents in batches
- Save intermediate results
- Use selective indexing for updates

## 📚 References

- [Microsoft GraphRAG Paper](https://arxiv.org/abs/2404.16130)
- [Groq API Documentation](https://console.groq.com/docs)
- [NetworkX Documentation](https://networkx.org/)
- [Louvain Community Detection](https://en.wikipedia.org/wiki/Louvain_method)

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Better entity resolution (coreference)
- Hierarchical community detection
- Embedding-based similarity for ranking
- Incremental indexing
- Multi-hop reasoning

## 📄 License

MIT License - feel free to use in your projects!

## 🙏 Acknowledgments

- Microsoft Research for GraphRAG concept
- Groq for providing free LLM API access
- NetworkX team for graph algorithms

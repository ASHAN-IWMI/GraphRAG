# GraphRAG Architecture with Groq API

## System Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                               │
│                                                                       │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐ │
│  │  Index Documents │    │   Query Global   │    │   Query Local    │ │
│  │   (Batch Mode)   │    │   (Broad Topics) │    │  (Specific Ents) │ │
│  └─────────────────┘    └─────────────────┘    └─────────────────┘ │
└───────────────────────────────────┬─────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      GRAPHRAG CORE ENGINE                            │
│                                                                       │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                    INDEXING PIPELINE                          │  │
│  ├──────────────────────────────────────────────────────────────┤  │
│  │                                                               │  │
│  │  1. Document Chunking                                        │  │
│  │     ├─ Split into overlapping chunks (600 tokens)           │  │
│  │     ├─ Preserve context with overlap (100 tokens)           │  │
│  │     └─ Break at sentence boundaries                         │  │
│  │                                                               │  │
│  │  2. Element Extraction (via Groq LLM)                        │  │
│  │     ├─ Entities (People, Orgs, Concepts, Events)            │  │
│  │     ├─ Relationships (Source → Target + Description)        │  │
│  │     └─ Claims (Subject-Object-Claim triples)                │  │
│  │                                                               │  │
│  │  3. Knowledge Graph Construction                             │  │
│  │     ├─ Nodes = Entities                                      │  │
│  │     ├─ Edges = Relationships                                 │  │
│  │     └─ Weights = Relationship strength                       │  │
│  │                                                               │  │
│  │  4. Community Detection                                       │  │
│  │     ├─ Louvain algorithm for clustering                      │  │
│  │     ├─ Hierarchical community structure                      │  │
│  │     └─ Modularity optimization                               │  │
│  │                                                               │  │
│  │  5. Community Summarization (via Groq LLM)                   │  │
│  │     ├─ Generate title for each community                     │  │
│  │     ├─ Create comprehensive summary                          │  │
│  │     └─ Capture key themes and relationships                  │  │
│  │                                                               │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                       │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │                     QUERY PIPELINE                            │  │
│  ├──────────────────────────────────────────────────────────────┤  │
│  │                                                               │  │
│  │  GLOBAL MODE (for broad questions):                          │  │
│  │  ┌────────────────────────────────────────────────────────┐ │  │
│  │  │ 1. Rank communities by relevance to question          │ │  │
│  │  │ 2. Select top-k community summaries                   │ │  │
│  │  │ 3. Feed summaries as context to Groq LLM              │ │  │
│  │  │ 4. Generate comprehensive answer                      │ │  │
│  │  └────────────────────────────────────────────────────────┘ │  │
│  │                                                               │  │
│  │  LOCAL MODE (for specific questions):                        │  │
│  │  ┌────────────────────────────────────────────────────────┐ │  │
│  │  │ 1. Identify relevant entities from question           │ │  │
│  │  │ 2. Gather entity relationships and descriptions       │ │  │
│  │  │ 3. Feed entity data as context to Groq LLM            │ │  │
│  │  │ 4. Generate precise, grounded answer                  │ │  │
│  │  └────────────────────────────────────────────────────────┘ │  │
│  │                                                               │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                                                                       │
└───────────────────────────────┬───────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                         GROQ API LAYER                               │
│                                                                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐              │
│  │ Mixtral 8x7B │  │ Llama3 70B   │  │ Llama3 8B    │              │
│  │ 32K context  │  │ 8K context   │  │ 8K context   │              │
│  │ Best quality │  │ Balanced     │  │ Fastest      │              │
│  └──────────────┘  └──────────────┘  └──────────────┘              │
│                                                                       │
│  Features:                                                           │
│  • Free API access                                                   │
│  • Ultra-fast inference (LPU architecture)                           │
│  • OpenAI-compatible format                                          │
│  • Multiple model options                                            │
│                                                                       │
└─────────────────────────────────────────────────────────────────────┘

```

## Data Flow Diagram

```
INPUT DOCUMENTS
       │
       ▼
   ┌───────┐
   │Chunk 1│──┐
   └───────┘  │
   ┌───────┐  │
   │Chunk 2│──┤─────────► Groq LLM (Element Extraction)
   └───────┘  │                    │
   ┌───────┐  │                    │
   │Chunk N│──┘                    │
   └───────┘                       │
                                   ▼
                        ┌─────────────────────┐
                        │  Entities           │
                        │  • Name             │
                        │  • Type             │
                        │  • Description      │
                        └──────────┬──────────┘
                                   │
                        ┌──────────▼──────────┐
                        │  Relationships      │
                        │  • Source Entity    │
                        │  • Target Entity    │
                        │  • Description      │
                        └──────────┬──────────┘
                                   │
                                   ▼
                        ┌──────────────────────┐
                        │  Knowledge Graph     │
                        │  (NetworkX)          │
                        │                      │
                        │  Nodes = Entities    │
                        │  Edges = Rels        │
                        └──────────┬───────────┘
                                   │
                                   ▼
                        ┌──────────────────────┐
                        │  Community Detection │
                        │  (Louvain Algorithm) │
                        └──────────┬───────────┘
                                   │
                                   ▼
                        ┌──────────────────────┐
                        │  Communities         │
                        │  C1: [E1, E2, E3]    │
                        │  C2: [E4, E5, E6]    │
                        │  ...                 │
                        └──────────┬───────────┘
                                   │
                                   ▼
                        Groq LLM (Summarization)
                                   │
                                   ▼
                        ┌──────────────────────┐
                        │  Community Summaries │
                        │  • Title             │
                        │  • Summary Text      │
                        └──────────────────────┘
```

## Query Processing Flow

```
USER QUESTION
     │
     ▼
┌─────────────────┐
│  Question Type  │
│  Analysis       │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
    ▼         ▼
GLOBAL      LOCAL
MODE        MODE
    │         │
    │         │
    │         └──► 1. Find relevant entities
    │              2. Get relationships
    │              3. Build context
    │
    └──► 1. Rank communities
         2. Select top-k
         3. Build context
              │
              │
         ┌────┴────┐
         │         │
         ▼         ▼
    Community   Entity
    Summaries   Details
         │         │
         └────┬────┘
              │
              ▼
      ┌──────────────┐
      │  Groq LLM    │
      │  Generation  │
      └──────┬───────┘
             │
             ▼
        ANSWER
```

## Storage Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    PERSISTENT STORAGE                        │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  graphrag_index.json                                         │
│  ├─ entities: {name, type, description, chunk_ids}          │
│  ├─ relationships: {source, target, description, weight}    │
│  └─ communities: {id, entities, title, summary}             │
│                                                               │
│  EXPORTABLE FORMATS:                                         │
│  ├─ GEXF (for Gephi visualization)                          │
│  ├─ CSV (entities table)                                    │
│  ├─ JSON (full graph)                                       │
│  └─ PNG (graph visualizations)                              │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

## Component Interaction Matrix

```
┌──────────────┬─────────┬──────────┬─────────┬────────────┐
│ Component    │ Groq    │ NetworkX │ Storage │ User Input │
├──────────────┼─────────┼──────────┼─────────┼────────────┤
│ Chunker      │    -    │    -     │    ✓    │     ✓      │
│ Extractor    │    ✓    │    -     │    ✓    │     -      │
│ Graph Builder│    -    │    ✓     │    ✓    │     -      │
│ Communities  │    ✓    │    ✓     │    ✓    │     -      │
│ Global Query │    ✓    │    -     │    ✓    │     ✓      │
│ Local Query  │    ✓    │    ✓     │    ✓    │     ✓      │
└──────────────┴─────────┴──────────┴─────────┴────────────┘

Legend: ✓ = Direct interaction, - = No interaction
```

## Performance Characteristics

```
┌─────────────────────────────────────────────────────────────┐
│                    SCALABILITY PROFILE                       │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  Input Documents:     1 - 10,000+                           │
│  Entity Extraction:   O(n) where n = number of chunks       │
│  Graph Construction:  O(e) where e = number of edges        │
│  Community Detection: O(n log n) typical case               │
│  Query Processing:    O(k) where k = top-k communities      │
│                                                               │
│  OPTIMIZATION STRATEGIES:                                    │
│  ├─ Batch processing (10-20 docs per batch)                │
│  ├─ Incremental indexing (add new docs only)               │
│  ├─ Chunk size tuning (400-800 tokens)                     │
│  └─ Model selection (8B for speed, 70B for quality)        │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

## Use Case Mapping

```
┌────────────────────┬──────────────┬─────────────┬────────────┐
│ Use Case           │ Best Model   │ Chunk Size  │ Query Mode │
├────────────────────┼──────────────┼─────────────┼────────────┤
│ Research Papers    │ Mixtral 8x7B │    500      │   Both     │
│ Business Docs      │ Llama3 70B   │    800      │   Global   │
│ Technical Docs     │ Mixtral 8x7B │    400      │   Local    │
│ News Articles      │ Llama3 8B    │    600      │   Both     │
│ Legal Documents    │ Mixtral 8x7B │    700      │   Both     │
│ Customer Support   │ Llama3 70B   │    400      │   Local    │
│ Knowledge Base     │ Mixtral 8x7B │    600      │   Both     │
└────────────────────┴──────────────┴─────────────┴────────────┘
```

## Error Handling Flow

```
API Call
   │
   ▼
┌──────────────┐
│  Try Execute │
└──────┬───────┘
       │
   ┌───┴───┐
   │Success│
   └───┬───┘
       │         ┌─────────┐
       ├────────►│ Return  │
       │         │ Result  │
       │         └─────────┘
       │
   ┌───┴───┐
   │ Error │
   └───┬───┘
       │
       ├─ Rate Limit ──► Wait & Retry (exponential backoff)
       │
       ├─ Network Error ──► Retry with timeout
       │
       ├─ JSON Parse Error ──► Log & Skip
       │
       └─ Other Error ──► Log & Continue
```

## Configuration Hierarchy

```
DEFAULT CONFIG
     │
     ├─ Research Config
     │  └─ Override: chunk_size=500, model=mixtral
     │
     ├─ Business Config
     │  └─ Override: chunk_size=800, model=llama3-70b
     │
     ├─ Technical Config
     │  └─ Override: chunk_size=400, max_communities=20
     │
     └─ Custom Config
        └─ User-defined parameters
```

## Integration Points

```
┌─────────────────────────────────────────────────────────────┐
│                   EXTERNAL INTEGRATIONS                      │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  INPUT SOURCES:                                              │
│  ├─ Local files (.txt, .pdf, .docx)                        │
│  ├─ APIs (REST endpoints)                                   │
│  ├─ Databases (SQL, NoSQL)                                  │
│  └─ Web scraping                                            │
│                                                               │
│  OUTPUT DESTINATIONS:                                        │
│  ├─ JSON files (portable index)                            │
│  ├─ Visualization tools (Gephi, NetworkX)                  │
│  ├─ Analytics platforms                                     │
│  └─ Application APIs                                        │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

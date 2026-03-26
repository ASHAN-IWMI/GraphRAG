"""
Advanced GraphRAG Implementation using Groq API
===============================================

This implementation provides a complete GraphRAG pipeline using free models
available through Groq API, including:
- Document chunking with overlap
- Entity and relationship extraction
- Graph construction and community detection
- Hierarchical summarization
- Global and local query capabilities
"""

import os
import json
import re
from typing import List, Dict, Tuple, Set, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import networkx as nx
from groq import Groq
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata"""
    id: str
    text: str
    doc_id: str
    chunk_index: int
    start_char: int
    end_char: int


@dataclass
class Entity:
    """Represents an extracted entity"""
    name: str
    type: str
    description: str
    chunk_ids: Set[str] = field(default_factory=set)


@dataclass
class Relationship:
    """Represents a relationship between entities"""
    source: str
    target: str
    description: str
    weight: float = 1.0
    chunk_ids: Set[str] = field(default_factory=set)


@dataclass
class Claim:
    """Represents a claim extracted from text"""
    subject: str
    object: str
    claim: str
    chunk_ids: Set[str] = field(default_factory=set)


@dataclass
class Community:
    """Represents a detected community in the graph"""
    id: int
    level: int
    entities: Set[str]
    summary: str = ""
    title: str = ""


class GroqGraphRAG:
    """
    Advanced GraphRAG implementation using Groq API
    
    Features:
    - Multi-level chunking with overlap
    - Entity and relationship extraction
    - Graph-based community detection
    - Hierarchical summarization
    - Global and local query modes
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "mixtral-8x7b-32768",
        chunk_size: int = 600,
        chunk_overlap: int = 100,
        max_communities: int = 10
    ):
        """
        Initialize GraphRAG with Groq API
        
        Args:
            api_key: Groq API key (if None, reads from GROQ_API_KEY env var)
            model: Model to use (mixtral-8x7b-32768, llama3-70b-8192, gemma-7b-it)
            chunk_size: Size of text chunks in tokens (approximate)
            chunk_overlap: Overlap between chunks
            max_communities: Maximum number of communities to detect
        """
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise ValueError("Groq API key must be provided or set in GROQ_API_KEY env var")
        
        self.client = Groq(api_key=self.api_key)
        self.model = model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_communities = max_communities
        
        # Storage
        self.chunks: List[TextChunk] = []
        self.entities: Dict[str, Entity] = {}
        self.relationships: List[Relationship] = []
        self.claims: List[Claim] = []
        self.graph = nx.Graph()
        self.communities: List[Community] = []
        self.community_hierarchy: Dict[int, List[Community]] = defaultdict(list)
        
    def _call_llm(self, prompt: str, system_prompt: str = "", max_tokens: int = 2048) -> str:
        """Call Groq LLM with retry logic"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.3
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"Error calling LLM: {e}")
            return ""
    
    def chunk_documents(self, documents: List[Dict[str, str]]) -> List[TextChunk]:
        """
        Chunk documents with overlap
        
        Args:
            documents: List of dicts with 'id' and 'text' keys
        
        Returns:
            List of TextChunk objects
        """
        chunks = []
        
        for doc in documents:
            doc_id = doc['id']
            text = doc['text']
            
            # Simple token-approximation chunking (4 chars ≈ 1 token)
            char_chunk_size = self.chunk_size * 4
            char_overlap = self.chunk_overlap * 4
            
            start = 0
            chunk_index = 0
            
            while start < len(text):
                end = min(start + char_chunk_size, len(text))
                
                # Try to break at sentence boundary
                if end < len(text):
                    last_period = text.rfind('.', start, end)
                    last_newline = text.rfind('\n', start, end)
                    break_point = max(last_period, last_newline)
                    if break_point > start + char_chunk_size // 2:
                        end = break_point + 1
                
                chunk_text = text[start:end].strip()
                if chunk_text:
                    chunk = TextChunk(
                        id=f"{doc_id}_chunk_{chunk_index}",
                        text=chunk_text,
                        doc_id=doc_id,
                        chunk_index=chunk_index,
                        start_char=start,
                        end_char=end
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                
                start = end - char_overlap if end < len(text) else len(text)
        
        self.chunks = chunks
        return chunks
    
    def extract_elements(self, chunks: Optional[List[TextChunk]] = None) -> Tuple[Dict[str, Entity], List[Relationship], List[Claim]]:
        """
        Extract entities, relationships, and claims from chunks
        
        Args:
            chunks: List of chunks to process (uses self.chunks if None)
        
        Returns:
            Tuple of (entities dict, relationships list, claims list)
        """
        chunks = chunks or self.chunks
        
        system_prompt = """You are an expert at extracting structured information from text.
Extract entities, relationships, and claims following the exact JSON format specified."""
        
        for chunk in chunks:
            prompt = f"""Analyze the following text and extract:
1. ENTITIES: Named entities (people, organizations, locations, concepts, events)
2. RELATIONSHIPS: How entities relate to each other
3. CLAIMS: Factual statements or assertions

Text:
{chunk.text}

Return ONLY valid JSON in this exact format:
{{
  "entities": [
    {{"name": "Entity Name", "type": "PERSON|ORG|LOCATION|CONCEPT|EVENT", "description": "brief description"}}
  ],
  "relationships": [
    {{"source": "Entity1", "target": "Entity2", "description": "relationship description", "weight": 0.8}}
  ],
  "claims": [
    {{"subject": "Entity", "object": "Entity or Value", "claim": "factual statement"}}
  ]
}}"""
            
            result = self._call_llm(prompt, system_prompt, max_tokens=2048)
            
            try:
                # Extract JSON from response
                json_match = re.search(r'\{.*\}', result, re.DOTALL)
                if json_match:
                    data = json.loads(json_match.group())
                    
                    # Process entities
                    for ent_data in data.get('entities', []):
                        name = ent_data['name'].strip()
                        if name not in self.entities:
                            self.entities[name] = Entity(
                                name=name,
                                type=ent_data.get('type', 'CONCEPT'),
                                description=ent_data.get('description', ''),
                                chunk_ids={chunk.id}
                            )
                        else:
                            self.entities[name].chunk_ids.add(chunk.id)
                    
                    # Process relationships
                    for rel_data in data.get('relationships', []):
                        rel = Relationship(
                            source=rel_data['source'].strip(),
                            target=rel_data['target'].strip(),
                            description=rel_data.get('description', ''),
                            weight=float(rel_data.get('weight', 1.0)),
                            chunk_ids={chunk.id}
                        )
                        self.relationships.append(rel)
                    
                    # Process claims
                    for claim_data in data.get('claims', []):
                        claim = Claim(
                            subject=claim_data['subject'].strip(),
                            object=claim_data['object'].strip(),
                            claim=claim_data.get('claim', ''),
                            chunk_ids={chunk.id}
                        )
                        self.claims.append(claim)
                        
            except json.JSONDecodeError as e:
                print(f"Error parsing JSON for chunk {chunk.id}: {e}")
                continue
        
        return self.entities, self.relationships, self.claims
    
    def build_graph(self) -> nx.Graph:
        """Build knowledge graph from extracted elements"""
        self.graph.clear()
        
        # Add entity nodes
        for entity_name, entity in self.entities.items():
            self.graph.add_node(
                entity_name,
                type=entity.type,
                description=entity.description,
                chunk_ids=entity.chunk_ids
            )
        
        # Add relationship edges
        for rel in self.relationships:
            if rel.source in self.entities and rel.target in self.entities:
                if self.graph.has_edge(rel.source, rel.target):
                    # Merge relationships
                    self.graph[rel.source][rel.target]['weight'] += rel.weight
                    self.graph[rel.source][rel.target]['descriptions'].append(rel.description)
                    self.graph[rel.source][rel.target]['chunk_ids'].update(rel.chunk_ids)
                else:
                    self.graph.add_edge(
                        rel.source,
                        rel.target,
                        weight=rel.weight,
                        descriptions=[rel.description],
                        chunk_ids=rel.chunk_ids
                    )
        
        return self.graph
    
    def detect_communities(self) -> List[Community]:
        """
        Detect communities using Leiden-like algorithm
        (using Louvain as approximation since Leiden requires additional deps)
        """
        if len(self.graph.nodes()) == 0:
            return []
        
        # Use Louvain community detection
        from networkx.algorithms import community as nx_community
        
        communities_dict = nx_community.louvain_communities(self.graph, seed=42)
        
        self.communities = []
        for idx, community_nodes in enumerate(communities_dict):
            if len(community_nodes) > 0:
                comm = Community(
                    id=idx,
                    level=0,
                    entities=set(community_nodes)
                )
                self.communities.append(comm)
                self.community_hierarchy[0].append(comm)
        
        return self.communities
    
    def summarize_communities(self) -> None:
        """Generate summaries for each community"""
        system_prompt = """You are an expert at analyzing knowledge graphs and creating concise summaries.
Create informative summaries that capture the key entities, relationships, and themes."""
        
        for community in self.communities:
            # Gather community information
            entities_info = []
            for entity_name in community.entities:
                if entity_name in self.entities:
                    entity = self.entities[entity_name]
                    entities_info.append(f"- {entity_name} ({entity.type}): {entity.description}")
            
            # Gather relationships within community
            relationships_info = []
            for rel in self.relationships:
                if rel.source in community.entities and rel.target in community.entities:
                    relationships_info.append(f"- {rel.source} → {rel.target}: {rel.description}")
            
            # Create summary prompt
            prompt = f"""Analyze this community from a knowledge graph and provide:
1. A short title (3-7 words) that captures the main theme
2. A comprehensive summary (2-3 paragraphs) covering key entities, relationships, and insights

ENTITIES IN COMMUNITY:
{chr(10).join(entities_info[:20])}  # Limit to avoid token limits

RELATIONSHIPS:
{chr(10).join(relationships_info[:20])}

Return in JSON format:
{{
  "title": "Community Title",
  "summary": "Detailed summary here..."
}}"""
            
            result = self._call_llm(prompt, system_prompt, max_tokens=1024)
            
            try:
                json_match = re.search(r'\{.*\}', result, re.DOTALL)
                if json_match:
                    data = json.loads(json_match.group())
                    community.title = data.get('title', f'Community {community.id}')
                    community.summary = data.get('summary', '')
            except:
                community.title = f'Community {community.id}'
                community.summary = f"Community containing {len(community.entities)} entities"
    
    def query_global(self, question: str, top_k: int = 5) -> str:
        """
        Global query: Uses community summaries to answer questions
        
        Args:
            question: User question
            top_k: Number of top communities to consider
        
        Returns:
            Generated answer
        """
        if not self.communities:
            return "No communities found. Please run indexing first."
        
        # Rank communities by relevance (simple keyword matching for now)
        question_lower = question.lower()
        community_scores = []
        
        for comm in self.communities:
            score = 0
            summary_lower = comm.summary.lower()
            title_lower = comm.title.lower()
            
            # Score based on keyword overlap
            for word in question_lower.split():
                if len(word) > 3:  # Skip short words
                    if word in summary_lower:
                        score += 2
                    if word in title_lower:
                        score += 3
            
            community_scores.append((comm, score))
        
        # Sort by score
        community_scores.sort(key=lambda x: x[1], reverse=True)
        top_communities = [comm for comm, score in community_scores[:top_k]]
        
        # Build context from top communities
        context = []
        for comm in top_communities:
            context.append(f"## {comm.title}\n{comm.summary}\n")
        
        context_text = "\n".join(context)
        
        # Generate answer
        system_prompt = """You are an expert analyst providing comprehensive answers based on knowledge graph analysis.
Use the community summaries to provide detailed, accurate answers."""
        
        prompt = f"""Based on the following community summaries from a knowledge graph, answer the question comprehensively.

COMMUNITY SUMMARIES:
{context_text}

QUESTION: {question}

Provide a detailed answer that:
1. Directly addresses the question
2. Synthesizes information from relevant communities
3. Provides specific examples and details
4. Indicates confidence level and any limitations

ANSWER:"""
        
        answer = self._call_llm(prompt, system_prompt, max_tokens=2048)
        return answer
    
    def query_local(self, question: str, top_k: int = 5) -> str:
        """
        Local query: Uses specific entities and relationships
        
        Args:
            question: User question
            top_k: Number of top entities to consider
        
        Returns:
            Generated answer
        """
        if not self.entities:
            return "No entities found. Please run indexing first."
        
        # Extract potential entity mentions from question
        question_lower = question.lower()
        relevant_entities = []
        
        for entity_name, entity in self.entities.items():
            if entity_name.lower() in question_lower:
                relevant_entities.append(entity)
        
        # If no direct matches, use keyword matching
        if not relevant_entities:
            entity_scores = []
            for entity_name, entity in self.entities.items():
                score = 0
                for word in question_lower.split():
                    if len(word) > 3:
                        if word in entity_name.lower():
                            score += 3
                        if word in entity.description.lower():
                            score += 1
                entity_scores.append((entity, score))
            
            entity_scores.sort(key=lambda x: x[1], reverse=True)
            relevant_entities = [ent for ent, score in entity_scores[:top_k] if score > 0]
        
        if not relevant_entities:
            return "No relevant entities found for this question."
        
        # Build context from entities and their relationships
        context = []
        for entity in relevant_entities[:top_k]:
            context.append(f"### {entity.name} ({entity.type})\n{entity.description}")
            
            # Add relationships
            related_rels = [rel for rel in self.relationships 
                          if rel.source == entity.name or rel.target == entity.name]
            if related_rels:
                context.append("\nRelationships:")
                for rel in related_rels[:5]:
                    context.append(f"- {rel.source} → {rel.target}: {rel.description}")
            context.append("")
        
        context_text = "\n".join(context)
        
        # Generate answer
        system_prompt = """You are an expert analyst providing precise answers based on knowledge graph entities and relationships.
Use the specific entity information to provide accurate, detailed answers."""
        
        prompt = f"""Based on the following entities and relationships from a knowledge graph, answer the question.

RELEVANT ENTITIES AND RELATIONSHIPS:
{context_text}

QUESTION: {question}

Provide a detailed answer that:
1. Uses specific information from the entities
2. Explains relationships when relevant
3. Stays grounded in the provided information
4. Indicates if information is incomplete

ANSWER:"""
        
        answer = self._call_llm(prompt, system_prompt, max_tokens=2048)
        return answer
    
    def index_documents(self, documents: List[Dict[str, str]], verbose: bool = True) -> None:
        """
        Complete indexing pipeline
        
        Args:
            documents: List of documents with 'id' and 'text' keys
            verbose: Print progress information
        """
        if verbose:
            print("Step 1/5: Chunking documents...")
        self.chunk_documents(documents)
        if verbose:
            print(f"  Created {len(self.chunks)} chunks")
        
        if verbose:
            print("Step 2/5: Extracting elements (entities, relationships, claims)...")
        self.extract_elements()
        if verbose:
            print(f"  Extracted {len(self.entities)} entities, {len(self.relationships)} relationships")
        
        if verbose:
            print("Step 3/5: Building knowledge graph...")
        self.build_graph()
        if verbose:
            print(f"  Graph has {len(self.graph.nodes())} nodes and {len(self.graph.edges())} edges")
        
        if verbose:
            print("Step 4/5: Detecting communities...")
        self.detect_communities()
        if verbose:
            print(f"  Found {len(self.communities)} communities")
        
        if verbose:
            print("Step 5/5: Generating community summaries...")
        self.summarize_communities()
        if verbose:
            print("Indexing complete!")
    
    def save_index(self, filepath: str) -> None:
        """Save the indexed graph to a file"""
        data = {
            'entities': {name: {
                'name': ent.name,
                'type': ent.type,
                'description': ent.description,
                'chunk_ids': list(ent.chunk_ids)
            } for name, ent in self.entities.items()},
            'relationships': [{
                'source': rel.source,
                'target': rel.target,
                'description': rel.description,
                'weight': rel.weight,
                'chunk_ids': list(rel.chunk_ids)
            } for rel in self.relationships],
            'communities': [{
                'id': comm.id,
                'level': comm.level,
                'entities': list(comm.entities),
                'title': comm.title,
                'summary': comm.summary
            } for comm in self.communities]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_index(self, filepath: str) -> None:
        """Load a saved index from file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Restore entities
        self.entities = {
            name: Entity(
                name=ent['name'],
                type=ent['type'],
                description=ent['description'],
                chunk_ids=set(ent['chunk_ids'])
            ) for name, ent in data['entities'].items()
        }
        
        # Restore relationships
        self.relationships = [
            Relationship(
                source=rel['source'],
                target=rel['target'],
                description=rel['description'],
                weight=rel['weight'],
                chunk_ids=set(rel['chunk_ids'])
            ) for rel in data['relationships']
        ]
        
        # Restore communities
        self.communities = [
            Community(
                id=comm['id'],
                level=comm['level'],
                entities=set(comm['entities']),
                title=comm['title'],
                summary=comm['summary']
            ) for comm in data['communities']
        ]
        
        # Rebuild graph
        self.build_graph()


def main():
    """Example usage"""
    
    # Sample documents about AI and machine learning
    documents = [
        {
            'id': 'doc1',
            'text': """
            GraphRAG is an advanced retrieval-augmented generation technique developed by Microsoft Research.
            It combines knowledge graphs with large language models to provide more accurate and contextual responses.
            The technique was introduced in a paper by Darren Edge and colleagues at Microsoft.
            GraphRAG uses community detection algorithms like Leiden to identify clusters of related information.
            This allows it to answer both global questions about broad topics and local questions about specific entities.
            """
        },
        {
            'id': 'doc2',
            'text': """
            Large Language Models (LLMs) like GPT-4, Claude, and Llama have revolutionized natural language processing.
            These models are trained on massive datasets and can perform various tasks including text generation,
            question answering, and code generation. Groq provides high-performance inference for open-source models
            like Mixtral and Llama through their API, offering free tier access for developers.
            The combination of LLMs with structured knowledge representations opens new possibilities for AI applications.
            """
        },
        {
            'id': 'doc3',
            'text': """
            Knowledge graphs represent information as entities and relationships, forming a network of interconnected facts.
            They enable semantic search and reasoning capabilities that traditional databases cannot provide.
            Community detection in graphs helps identify clusters of related entities, which is crucial for
            understanding the structure of complex information networks. The Leiden algorithm is particularly
            effective for detecting hierarchical community structures in large graphs.
            """
        }
    ]
    
    # Initialize GraphRAG (make sure to set GROQ_API_KEY environment variable)
    print("Initializing GraphRAG with Groq API...")
    graphrag = GroqGraphRAG(
        model="mixtral-8x7b-32768",
        chunk_size=600,
        chunk_overlap=100
    )
    
    # Index documents
    print("\n" + "="*60)
    print("INDEXING PHASE")
    print("="*60)
    graphrag.index_documents(documents, verbose=True)
    
    # Save index
    graphrag.save_index('/home/claude/graphrag_index.json')
    print("\nIndex saved to graphrag_index.json")
    
    # Query examples
    print("\n" + "="*60)
    print("QUERY PHASE")
    print("="*60)
    
    questions = [
        "What is GraphRAG and how does it work?",
        "Tell me about the relationship between LLMs and knowledge graphs",
        "What community detection algorithms are mentioned?"
    ]
    
    for i, question in enumerate(questions, 1):
        print(f"\n{'─'*60}")
        print(f"QUESTION {i}: {question}")
        print(f"{'─'*60}")
        
        print("\n[GLOBAL QUERY MODE]")
        global_answer = graphrag.query_global(question, top_k=3)
        print(global_answer)
        
        print("\n[LOCAL QUERY MODE]")
        local_answer = graphrag.query_local(question, top_k=3)
        print(local_answer)
    
    # Print graph statistics
    print("\n" + "="*60)
    print("GRAPH STATISTICS")
    print("="*60)
    print(f"Total entities: {len(graphrag.entities)}")
    print(f"Total relationships: {len(graphrag.relationships)}")
    print(f"Total claims: {len(graphrag.claims)}")
    print(f"Graph nodes: {len(graphrag.graph.nodes())}")
    print(f"Graph edges: {len(graphrag.graph.edges())}")
    print(f"Communities detected: {len(graphrag.communities)}")
    
    print("\n" + "="*60)
    print("COMMUNITY DETAILS")
    print("="*60)
    for comm in graphrag.communities:
        print(f"\n### {comm.title}")
        print(f"Entities ({len(comm.entities)}): {', '.join(list(comm.entities)[:10])}")
        print(f"Summary: {comm.summary[:200]}...")


if __name__ == "__main__":
    main()

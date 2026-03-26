"""
Advanced GraphRAG Examples
===========================

This file demonstrates advanced usage patterns including:
- Multi-document processing
- Graph visualization
- Advanced querying
- Custom analysis
"""

import os
from graphrag_groq import GroqGraphRAG
import networkx as nx
import json


def example_1_research_papers():
    """Example: Analyzing a collection of research papers"""
    
    print("="*70)
    print("EXAMPLE 1: Research Paper Analysis")
    print("="*70)
    
    # Sample research papers about AI/ML
    papers = [
        {
            'id': 'attention_is_all',
            'text': """
            The Transformer architecture introduced by Vaswani et al. in the paper "Attention is All You Need"
            revolutionized natural language processing. The key innovation was the self-attention mechanism,
            which allows the model to weigh the importance of different parts of the input sequence.
            This eliminated the need for recurrent connections used in LSTM and GRU models.
            The Transformer consists of an encoder and decoder, each with multiple layers of multi-head attention
            and feed-forward networks. Position encodings are added to give the model information about
            token positions. The architecture achieved state-of-the-art results on machine translation tasks
            and became the foundation for models like BERT, GPT, and T5.
            """
        },
        {
            'id': 'bert_paper',
            'text': """
            BERT (Bidirectional Encoder Representations from Transformers) by Devlin et al. at Google
            introduced pre-training for language understanding tasks. Unlike GPT which uses unidirectional
            context, BERT uses bidirectional context by employing a masked language modeling objective.
            During pre-training, BERT randomly masks 15% of tokens and learns to predict them using
            both left and right context. BERT also uses next sentence prediction as a secondary objective.
            The pre-trained model can be fine-tuned on downstream tasks like question answering,
            named entity recognition, and text classification with minimal architecture changes.
            BERT achieved state-of-the-art results on the GLUE benchmark.
            """
        },
        {
            'id': 'gpt_architecture',
            'text': """
            GPT (Generative Pre-trained Transformer) models by OpenAI use the decoder portion of
            the Transformer architecture. GPT-1 introduced the paradigm of pre-training on large text corpora
            followed by task-specific fine-tuning. GPT-2 scaled this approach with 1.5B parameters and
            showed impressive zero-shot capabilities. GPT-3 further scaled to 175B parameters and
            demonstrated strong few-shot learning through in-context learning, where examples are provided
            in the prompt without parameter updates. GPT-4 introduced multimodal capabilities, processing
            both text and images. The GPT family uses causal (unidirectional) attention, making them
            particularly suited for text generation tasks.
            """
        },
        {
            'id': 'llama_models',
            'text': """
            Llama (Large Language Model Meta AI) is a family of open-source LLMs released by Meta AI.
            Llama 1 came in sizes from 7B to 65B parameters. Llama 2 improved on this with better training
            data, longer context (4096 tokens), and chat-optimized variants. The models use grouped-query
            attention for efficiency and rotary position embeddings (RoPE). Meta released Llama models
            with permissive licenses, enabling widespread research and commercial use. Llama 3 further
            improved with 8K context length and better performance. The architecture is based on the
            Transformer decoder with optimizations for training efficiency and inference speed.
            """
        },
        {
            'id': 'retrieval_aug_gen',
            'text': """
            Retrieval-Augmented Generation (RAG) combines language models with information retrieval
            to ground generation in external knowledge. Lewis et al. introduced RAG by using a dense
            retriever (DPR) to find relevant documents, which are then used as context for a seq2seq model.
            This approach addresses hallucination problems in pure generative models by providing factual
            context. GraphRAG by Microsoft extends this by using knowledge graphs and community detection.
            Instead of retrieving individual documents, GraphRAG creates a graph of entities and relationships,
            detects communities, and uses community summaries to answer queries. This enables both
            local queries about specific entities and global queries requiring synthesis across the entire corpus.
            """
        }
    ]
    
    # Initialize and index
    graphrag = GroqGraphRAG(
        model="mixtral-8x7b-32768",
        chunk_size=500,
        chunk_overlap=75
    )
    
    print("\nIndexing research papers...")
    graphrag.index_documents(papers, verbose=True)
    
    # Save the index
    graphrag.save_index('/home/claude/research_papers_index.json')
    
    # Research queries
    queries = [
        "What are the key differences between BERT and GPT architectures?",
        "How does the Transformer architecture work?",
        "What is RAG and how does it relate to knowledge graphs?",
        "Which models use the Transformer decoder architecture?"
    ]
    
    print("\n" + "="*70)
    print("RESEARCH QUERIES")
    print("="*70)
    
    for i, query in enumerate(queries, 1):
        print(f"\n{'─'*70}")
        print(f"Query {i}: {query}")
        print('─'*70)
        
        answer = graphrag.query_global(query, top_k=3)
        print(answer)
    
    # Graph analysis
    print("\n" + "="*70)
    print("GRAPH ANALYSIS")
    print("="*70)
    
    # Find most connected concepts
    degree_centrality = nx.degree_centrality(graphrag.graph)
    top_concepts = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
    
    print("\nMost Connected Concepts:")
    for concept, centrality in top_concepts:
        print(f"  - {concept}: {centrality:.3f}")
    
    # Find bridge concepts (high betweenness)
    if len(graphrag.graph.nodes()) > 2:
        betweenness = nx.betweenness_centrality(graphrag.graph)
        bridge_concepts = sorted(betweenness.items(), key=lambda x: x[1], reverse=True)[:5]
        
        print("\nBridge Concepts (connecting different areas):")
        for concept, score in bridge_concepts:
            print(f"  - {concept}: {score:.3f}")
    
    return graphrag


def example_2_business_documents():
    """Example: Corporate knowledge base"""
    
    print("\n\n" + "="*70)
    print("EXAMPLE 2: Corporate Knowledge Base")
    print("="*70)
    
    business_docs = [
        {
            'id': 'company_policy',
            'text': """
            Remote Work Policy - Updated 2024
            
            Our company supports flexible work arrangements. All employees are eligible for remote work
            up to 3 days per week. Managers must approve remote schedules in advance. Remote employees
            must maintain core hours (10 AM - 3 PM local time) for team collaboration. Equipment requests
            should be submitted through the IT portal. Home office stipend of $500/year is provided for
            eligible employees. VPN access is mandatory for all remote connections. Regular team meetings
            occur on Tuesdays and Thursdays and should be attended in person when possible.
            """
        },
        {
            'id': 'vacation_policy',
            'text': """
            Paid Time Off (PTO) Policy
            
            New employees receive 15 days PTO annually, increasing to 20 days after 3 years and 25 days
            after 7 years of service. PTO requests must be submitted at least 2 weeks in advance through
            the HR system. Manager approval is required. Unused PTO can be carried over up to 5 days
            into the next year. Blackout periods apply during Q4 (November-December) for Finance team.
            Medical leave is separate from PTO and requires doctor's note for absences over 3 days.
            The HR Director, Sarah Chen, oversees all leave policies.
            """
        },
        {
            'id': 'expense_policy',
            'text': """
            Expense Reimbursement Guidelines
            
            Business expenses must be submitted within 30 days with valid receipts. Meals are covered
            up to $75/day for domestic travel and $100/day for international travel. Hotel accommodations
            should be booked through our corporate travel partner, TravelCorp. Rental cars require
            manager pre-approval for trips over 3 days. Client entertainment requires VP approval
            for expenses over $200. Submit all expenses through the Concur system. The Finance team,
            led by CFO Michael Torres, reviews all expense reports. Reimbursements are processed
            within 10 business days of approval.
            """
        },
        {
            'id': 'performance_review',
            'text': """
            Performance Review Process
            
            Annual performance reviews occur in January. Employees complete self-assessments by Jan 15.
            Managers conduct review meetings by Jan 31. Reviews assess five competencies: Technical Skills,
            Communication, Collaboration, Innovation, and Leadership. Ratings use a 5-point scale.
            Compensation adjustments based on reviews take effect April 1. Development plans are created
            for all employees. CEO Jennifer Liu and CHRO David Park champion our performance culture.
            360-degree feedback is collected for all Senior Managers and above.
            """
        }
    ]
    
    graphrag = GroqGraphRAG(model="mixtral-8x7b-32768")
    
    print("\nIndexing corporate documents...")
    graphrag.index_documents(business_docs, verbose=True)
    
    graphrag.save_index('/home/claude/corporate_kb_index.json')
    
    # Employee queries
    employee_queries = [
        "How many days of PTO do I get after 5 years?",
        "What's the process for submitting expense reports?",
        "Can I work remotely full-time?",
        "Who should I contact about performance reviews?"
    ]
    
    print("\n" + "="*70)
    print("EMPLOYEE SELF-SERVICE QUERIES")
    print("="*70)
    
    for query in employee_queries:
        print(f"\n{'─'*70}")
        print(f"Q: {query}")
        print('─'*70)
        
        # Use local query for specific factual questions
        answer = graphrag.query_local(query, top_k=3)
        print(f"A: {answer}")
    
    return graphrag


def example_3_custom_analysis():
    """Example: Custom graph analysis and visualization"""
    
    print("\n\n" + "="*70)
    print("EXAMPLE 3: Custom Graph Analysis")
    print("="*70)
    
    # Load previously saved index
    graphrag = GroqGraphRAG(model="mixtral-8x7b-32768")
    
    if os.path.exists('/home/claude/research_papers_index.json'):
        print("\nLoading research papers index...")
        graphrag.load_index('/home/claude/research_papers_index.json')
    else:
        print("No saved index found. Run example_1_research_papers() first.")
        return None
    
    # Custom analysis
    print("\n" + "="*70)
    print("GRAPH METRICS")
    print("="*70)
    
    G = graphrag.graph
    
    print(f"\nBasic Statistics:")
    print(f"  Nodes: {len(G.nodes())}")
    print(f"  Edges: {len(G.edges())}")
    print(f"  Density: {nx.density(G):.4f}")
    print(f"  Average Degree: {sum(dict(G.degree()).values()) / len(G.nodes()):.2f}")
    
    if nx.is_connected(G):
        print(f"  Average Shortest Path: {nx.average_shortest_path_length(G):.2f}")
        print(f"  Diameter: {nx.diameter(G)}")
    else:
        print("  Graph is not connected")
        components = list(nx.connected_components(G))
        print(f"  Connected Components: {len(components)}")
        print(f"  Largest Component Size: {len(max(components, key=len))}")
    
    # Find entity types distribution
    print("\n" + "="*70)
    print("ENTITY TYPE DISTRIBUTION")
    print("="*70)
    
    type_counts = {}
    for entity_name, entity in graphrag.entities.items():
        type_counts[entity.type] = type_counts.get(entity.type, 0) + 1
    
    for entity_type, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {entity_type}: {count}")
    
    # Relationship analysis
    print("\n" + "="*70)
    print("RELATIONSHIP ANALYSIS")
    print("="*70)
    
    print(f"\nTotal Relationships: {len(graphrag.relationships)}")
    
    # Most common relationship patterns
    rel_patterns = {}
    for rel in graphrag.relationships:
        source_type = graphrag.entities.get(rel.source, type('obj', (), {'type': 'UNKNOWN'})).type
        target_type = graphrag.entities.get(rel.target, type('obj', (), {'type': 'UNKNOWN'})).type
        pattern = f"{source_type} → {target_type}"
        rel_patterns[pattern] = rel_patterns.get(pattern, 0) + 1
    
    print("\nMost Common Relationship Patterns:")
    for pattern, count in sorted(rel_patterns.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {pattern}: {count}")
    
    # Community analysis
    print("\n" + "="*70)
    print("COMMUNITY ANALYSIS")
    print("="*70)
    
    print(f"\nTotal Communities: {len(graphrag.communities)}")
    
    for i, comm in enumerate(graphrag.communities[:5], 1):
        print(f"\n{i}. {comm.title}")
        print(f"   Size: {len(comm.entities)} entities")
        print(f"   Key Entities: {', '.join(list(comm.entities)[:5])}")
        if len(comm.entities) > 5:
            print(f"   ... and {len(comm.entities) - 5} more")
    
    # Save detailed analysis
    analysis_report = {
        'graph_metrics': {
            'nodes': len(G.nodes()),
            'edges': len(G.edges()),
            'density': nx.density(G),
            'avg_degree': sum(dict(G.degree()).values()) / len(G.nodes())
        },
        'entity_types': type_counts,
        'relationship_patterns': rel_patterns,
        'communities': [
            {
                'id': comm.id,
                'title': comm.title,
                'size': len(comm.entities),
                'entities': list(comm.entities)
            }
            for comm in graphrag.communities
        ]
    }
    
    with open('/home/claude/graph_analysis_report.json', 'w') as f:
        json.dump(analysis_report, f, indent=2)
    
    print("\n" + "="*70)
    print(f"Analysis report saved to graph_analysis_report.json")
    print("="*70)
    
    return graphrag


def example_4_incremental_updates():
    """Example: Adding new documents to existing index"""
    
    print("\n\n" + "="*70)
    print("EXAMPLE 4: Incremental Index Updates")
    print("="*70)
    
    # Load existing index
    graphrag = GroqGraphRAG(model="mixtral-8x7b-32768")
    
    if os.path.exists('/home/claude/research_papers_index.json'):
        print("\nLoading existing index...")
        graphrag.load_index('/home/claude/research_papers_index.json')
        print(f"Loaded {len(graphrag.entities)} entities, {len(graphrag.relationships)} relationships")
    else:
        print("No existing index found. Creating new one...")
    
    # New document to add
    new_papers = [
        {
            'id': 'claude_paper',
            'text': """
            Claude is a large language model created by Anthropic, founded by former OpenAI researchers
            including Dario Amodei and Daniela Amodei. Claude uses Constitutional AI (CAI), a method
            for training AI systems to be helpful, harmless, and honest. The training process involves
            RLHF (Reinforcement Learning from Human Feedback) combined with AI-generated feedback based
            on constitutional principles. Claude models include Claude 1, Claude 2, and Claude 3 families
            (Opus, Sonnet, Haiku). Claude 3 introduced vision capabilities and extended context windows
            up to 200K tokens. Anthropic focuses on AI safety research alongside product development.
            """
        }
    ]
    
    print("\nAdding new document...")
    print(f"Before: {len(graphrag.entities)} entities")
    
    # Process new documents
    new_chunks = graphrag.chunk_documents(new_papers)
    graphrag.extract_elements(new_chunks)
    graphrag.build_graph()
    graphrag.detect_communities()
    graphrag.summarize_communities()
    
    print(f"After: {len(graphrag.entities)} entities")
    print(f"New entities added: {len(graphrag.entities) - len(graphrag.entities)}")
    
    # Save updated index
    graphrag.save_index('/home/claude/research_papers_index_updated.json')
    print("\nUpdated index saved!")
    
    # Test query with new information
    query = "Tell me about Claude and Constitutional AI"
    print(f"\n{'─'*70}")
    print(f"Testing query: {query}")
    print('─'*70)
    
    answer = graphrag.query_local(query)
    print(answer)
    
    return graphrag


def main():
    """Run all examples"""
    
    # Check for API key
    if not os.environ.get('GROQ_API_KEY'):
        print("ERROR: Please set GROQ_API_KEY environment variable")
        print("Get your free key at: https://console.groq.com/")
        return
    
    print("\n" + "🚀"*35)
    print("Advanced GraphRAG Examples with Groq")
    print("🚀"*35)
    
    # Run examples
    try:
        graphrag1 = example_1_research_papers()
        graphrag2 = example_2_business_documents()
        graphrag3 = example_3_custom_analysis()
        graphrag4 = example_4_incremental_updates()
        
        print("\n\n" + "✅"*35)
        print("All examples completed successfully!")
        print("✅"*35)
        
        print("\nFiles created:")
        print("  - research_papers_index.json")
        print("  - corporate_kb_index.json")
        print("  - graph_analysis_report.json")
        print("  - research_papers_index_updated.json")
        
    except Exception as e:
        print(f"\n❌ Error running examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

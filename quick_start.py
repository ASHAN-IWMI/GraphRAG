"""
GraphRAG Quick Start Guide
===========================

This script provides a quick walkthrough of all major features
"""

import os
from graphrag_groq import GroqGraphRAG
from graphrag_utils import (
    visualize_graph, 
    visualize_communities,
    generate_summary_report,
    export_entities_to_csv,
    find_shortest_path
)
from config import get_config, create_graphrag_from_config


def quick_start_demo():
    """Complete quick start demonstration"""
    
    print("="*70)
    print("GRAPHRAG WITH GROQ - QUICK START DEMO")
    print("="*70)
    print()
    
    # Check API key
    if not os.environ.get('GROQ_API_KEY'):
        print("❌ ERROR: GROQ_API_KEY not set!")
        print()
        print("Please get your free API key from: https://console.groq.com/")
        print("Then set it: export GROQ_API_KEY='your-key-here'")
        return
    
    print("✅ Groq API key found!")
    print()
    
    # Sample documents
    print("📚 Preparing sample documents...")
    documents = [
        {
            'id': 'graphrag_intro',
            'text': """
            GraphRAG is a novel approach to Retrieval-Augmented Generation developed by 
            Microsoft Research. Unlike traditional RAG which retrieves individual documents,
            GraphRAG builds a knowledge graph from the corpus. It extracts entities and 
            relationships, then uses community detection algorithms to identify clusters.
            These communities are summarized, allowing the system to answer both local 
            questions about specific entities and global questions requiring synthesis
            across the entire dataset. The approach was detailed in a paper by Darren Edge
            and colleagues at Microsoft.
            """
        },
        {
            'id': 'groq_intro',
            'text': """
            Groq provides ultra-fast inference for large language models through their
            specialized LPU (Language Processing Unit) architecture. They offer free API
            access to open-source models including Mixtral-8x7B, Llama 3 (70B and 8B),
            and Gemma 7B. Groq's infrastructure achieves significantly faster inference
            speeds compared to traditional GPU-based solutions. The company was founded
            by former Google engineers who worked on the TPU project. Groq's API is
            compatible with OpenAI's format, making it easy to integrate.
            """
        },
        {
            'id': 'community_detection',
            'text': """
            Community detection in graphs identifies groups of nodes that are more
            densely connected to each other than to the rest of the network. The Leiden
            algorithm is one of the most effective methods, improving upon the Louvain
            algorithm by addressing its resolution limit. These algorithms optimize
            modularity, a measure of community structure strength. In knowledge graphs,
            communities often represent coherent topics or themes. Community detection
            enables hierarchical organization of information, where higher-level communities
            capture broad themes while lower levels represent specific subtopics.
            """
        }
    ]
    
    print(f"✅ Loaded {len(documents)} sample documents")
    print()
    
    # Initialize GraphRAG
    print("🚀 Initializing GraphRAG with Groq API...")
    print("   Using model: mixtral-8x7b-32768")
    print()
    
    graphrag = GroqGraphRAG(
        model="mixtral-8x7b-32768",
        chunk_size=600,
        chunk_overlap=100
    )
    
    # Index documents
    print("🔧 INDEXING PIPELINE")
    print("-"*70)
    graphrag.index_documents(documents, verbose=True)
    print()
    
    # Save index
    index_path = '/home/claude/demo_index.json'
    graphrag.save_index(index_path)
    print(f"💾 Index saved to: {index_path}")
    print()
    
    # Generate visualizations
    print("🎨 GENERATING VISUALIZATIONS")
    print("-"*70)
    
    try:
        visualize_graph(graphrag, '/home/claude/demo_graph.png')
        visualize_communities(graphrag, '/home/claude/demo_communities.png')
        print("✅ Visualizations created!")
    except Exception as e:
        print(f"⚠️  Visualization failed (this is optional): {e}")
    print()
    
    # Generate reports
    print("📊 GENERATING REPORTS")
    print("-"*70)
    report = generate_summary_report(graphrag, '/home/claude/demo_report.txt')
    print("✅ Summary report created!")
    
    export_entities_to_csv(graphrag, '/home/claude/demo_entities.csv')
    print("✅ Entities exported to CSV!")
    print()
    
    # Query examples
    print("🔍 QUERY EXAMPLES")
    print("="*70)
    
    queries = [
        ("What is GraphRAG and how does it work?", "global"),
        ("Tell me about Groq and their LPU architecture", "global"),
        ("What is community detection?", "local"),
        ("How are GraphRAG and community detection related?", "global")
    ]
    
    for i, (question, mode) in enumerate(queries, 1):
        print(f"\n{'─'*70}")
        print(f"Query {i} ({mode.upper()} MODE)")
        print(f"Q: {question}")
        print('─'*70)
        
        if mode == "global":
            answer = graphrag.query_global(question, top_k=3)
        else:
            answer = graphrag.query_local(question, top_k=3)
        
        print(f"A: {answer}")
    
    print("\n" + "="*70)
    
    # Graph analysis
    print("\n📈 GRAPH ANALYSIS")
    print("="*70)
    
    print(f"\nEntities extracted: {len(graphrag.entities)}")
    print(f"Relationships found: {len(graphrag.relationships)}")
    print(f"Communities detected: {len(graphrag.communities)}")
    print()
    
    print("Entity Types:")
    type_counts = {}
    for entity in graphrag.entities.values():
        type_counts[entity.type] = type_counts.get(entity.type, 0) + 1
    
    for entity_type, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"  {entity_type}: {count}")
    print()
    
    print("Communities:")
    for comm in graphrag.communities:
        print(f"\n  {comm.title}")
        print(f"  └─ Size: {len(comm.entities)} entities")
        print(f"  └─ Summary: {comm.summary[:100]}...")
    
    print("\n" + "="*70)
    print("✅ DEMO COMPLETE!")
    print("="*70)
    
    print("\nFiles created:")
    print("  📄 demo_index.json - Saved graph index")
    print("  📊 demo_report.txt - Summary report")
    print("  📁 demo_entities.csv - Entity export")
    print("  🖼️  demo_graph.png - Graph visualization")
    print("  🖼️  demo_communities.png - Community visualization")
    
    print("\n💡 Next steps:")
    print("  1. Try with your own documents")
    print("  2. Experiment with different models")
    print("  3. Adjust chunk sizes for your use case")
    print("  4. Explore advanced_examples.py")
    print("  5. Check out the configuration presets in config.py")
    
    return graphrag


def configuration_demo():
    """Demonstrate using configuration presets"""
    
    print("\n\n" + "="*70)
    print("CONFIGURATION PRESETS DEMO")
    print("="*70)
    print()
    
    configs = ['research', 'business', 'technical', 'news', 'legal']
    
    print("Available configuration presets:")
    for config_name in configs:
        config = get_config(config_name)
        print(f"\n  {config_name.upper()}:")
        print(f"    Model: {config.model}")
        print(f"    Chunk Size: {config.chunk_size}")
        print(f"    Chunk Overlap: {config.chunk_overlap}")
        print(f"    Max Communities: {config.max_communities}")
    
    print("\n" + "="*70)
    print("To use a preset:")
    print("  from config import get_config, create_graphrag_from_config")
    print("  config = get_config('research')")
    print("  graphrag = create_graphrag_from_config(config)")


def model_comparison():
    """Compare different Groq models"""
    
    print("\n\n" + "="*70)
    print("GROQ MODEL COMPARISON")
    print("="*70)
    print()
    
    models = [
        {
            'name': 'mixtral-8x7b-32768',
            'context': '32K tokens',
            'strengths': 'Best overall quality, excellent reasoning',
            'best_for': 'Research papers, technical docs, complex queries'
        },
        {
            'name': 'llama3-70b-8192',
            'context': '8K tokens',
            'strengths': 'High quality, balanced speed/accuracy',
            'best_for': 'Business documents, general use'
        },
        {
            'name': 'llama3-8b-8192',
            'context': '8K tokens',
            'strengths': 'Fastest, good for simple tasks',
            'best_for': 'Large-scale processing, quick queries'
        },
        {
            'name': 'gemma-7b-it',
            'context': '8K tokens',
            'strengths': 'Efficient, structured outputs',
            'best_for': 'Entity extraction, structured data'
        }
    ]
    
    print(f"{'Model':<25} {'Context':<15} {'Best For'}")
    print("-"*70)
    
    for model in models:
        print(f"{model['name']:<25} {model['context']:<15} {model['best_for']}")
    
    print("\n" + "="*70)
    print("\nTo change models:")
    print("  graphrag = GroqGraphRAG(model='llama3-70b-8192')")


if __name__ == "__main__":
    # Run the complete demo
    graphrag = quick_start_demo()
    
    # Show configuration options
    configuration_demo()
    
    # Show model comparison
    model_comparison()
    
    print("\n\n" + "🎉"*35)
    print("THANK YOU FOR USING GRAPHRAG WITH GROQ!")
    print("🎉"*35)
    print("\nFor more examples, see:")
    print("  - advanced_examples.py")
    print("  - graphrag_utils.py")
    print("  - README.md")
    print("\nDocumentation: See README.md for full details")
    print("Support: Open an issue on GitHub")
    print()

"""
Legal Document Indexer
======================

Tailored script for indexing 80 legal documents using:
- Indexing: Mixtral 8x7B (via Groq)
- Querying: Gemma 3-12B-it (via Google AI Studio)
- Chunk Size: 800
- Advanced Indexing & Enhanced Retrieval
"""

import os
import glob
from graphrag_groq import GroqGraphRAG
from config import USER_LEGAL_CONFIG, create_graphrag_from_config
from graphrag_utils import batch_process_directory, visualize_communities, generate_summary_report

def main():
    # 1. Setup API Keys
    # Ensure GROQ_API_KEY and GOOGLE_API_KEY are set in environment
    groq_key = os.environ.get("GROQ_API_KEY")
    google_key = os.environ.get("GOOGLE_API_KEY")

    if not groq_key or not google_key:
        print("Error: Both GROQ_API_KEY and GOOGLE_API_KEY must be set.")
        return

    # 2. Initialize GraphRAG with user's specific legal configuration
    print("Initializing Enhanced GraphRAG...")
    config = USER_LEGAL_CONFIG
    config.api_key = groq_key
    config.google_api_key = google_key

    graphrag = create_graphrag_from_config(config)

    # 3. Load and Index Documents
    # Assuming documents are in a directory named 'legal_docs'
    docs_dir = 'legal_docs'
    if not os.path.exists(docs_dir):
        print(f"Directory '{docs_dir}' not found. Please create it and add your 80 legal documents.")
        # Create dummy docs for demonstration if directory is empty
        os.makedirs(docs_dir, exist_ok=True)
        print(f"Created '{docs_dir}' directory. Add your .txt files there.")
        return

    print(f"Starting batch processing of legal documents in {docs_dir}...")
    batch_process_directory(
        graphrag,
        docs_dir,
        batch_size=5,  # Process in small batches for stability
        save_every=20
    )

    # 4. Save Final Index
    index_path = 'legal_knowledge_graph.json'
    graphrag.save_index(index_path)
    print(f"Index saved to {index_path}")

    # 5. Generate Reports and Visualizations
    print("Generating summary report and visualizations...")
    generate_summary_report(graphrag, 'legal_summary_report.txt')
    visualize_communities(graphrag, 'legal_communities_viz.png')

    # 6. Example Query
    print("\n" + "="*60)
    print("EXAMPLE QUERY (Enhanced Retrieval)")
    print("="*60)

    query = "What are the primary legal obligations mentioned in these documents?"
    print(f"Query: {query}")

    # This will use Gemma 3-12B-it and embedding-based ranking
    answer = graphrag.query_global(query, top_k=USER_LEGAL_CONFIG.global_top_k)
    print("\nAnswer:")
    print(answer)

if __name__ == "__main__":
    main()

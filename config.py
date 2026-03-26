"""
Configuration Examples for GraphRAG
====================================

Different configurations optimized for various use cases
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class GraphRAGConfig:
    """Configuration for GraphRAG system"""
    
    # Model settings
    model: str = "mixtral-8x7b-32768"
    api_key: Optional[str] = None
    
    # Chunking settings
    chunk_size: int = 600
    chunk_overlap: int = 100
    
    # Graph settings
    max_communities: int = 10
    
    # Query settings
    global_top_k: int = 5
    local_top_k: int = 3
    
    # Performance settings
    batch_size: int = 10
    max_retries: int = 3
    timeout: int = 30


# Preset configurations for different scenarios

RESEARCH_PAPERS_CONFIG = GraphRAGConfig(
    model="mixtral-8x7b-32768",  # Best for complex reasoning
    chunk_size=500,               # Smaller chunks for dense academic text
    chunk_overlap=75,             # More overlap for context preservation
    max_communities=15,           # More granular communities
    global_top_k=5,
    local_top_k=5
)

BUSINESS_DOCUMENTS_CONFIG = GraphRAGConfig(
    model="llama3-70b-8192",     # Efficient and accurate
    chunk_size=800,               # Larger chunks for narrative text
    chunk_overlap=150,            # Good context preservation
    max_communities=10,
    global_top_k=3,
    local_top_k=3
)

TECHNICAL_DOCUMENTATION_CONFIG = GraphRAGConfig(
    model="mixtral-8x7b-32768",
    chunk_size=400,               # Small chunks for precise extraction
    chunk_overlap=50,             # Less overlap for technical content
    max_communities=20,           # Many detailed communities
    global_top_k=7,
    local_top_k=5
)

NEWS_ARTICLES_CONFIG = GraphRAGConfig(
    model="llama3-8b-8192",      # Fast processing for many articles
    chunk_size=600,
    chunk_overlap=100,
    max_communities=12,
    global_top_k=4,
    local_top_k=3
)

LEGAL_DOCUMENTS_CONFIG = GraphRAGConfig(
    model="mixtral-8x7b-32768",  # Best reasoning for legal analysis
    chunk_size=700,               # Preserve legal context
    chunk_overlap=150,            # High overlap for legal precision
    max_communities=8,            # Broader communities
    global_top_k=6,
    local_top_k=4
)

CUSTOMER_SUPPORT_CONFIG = GraphRAGConfig(
    model="llama3-70b-8192",
    chunk_size=400,               # Quick queries need small chunks
    chunk_overlap=75,
    max_communities=15,
    global_top_k=3,              # Fast responses
    local_top_k=2
)

LARGE_SCALE_CONFIG = GraphRAGConfig(
    model="llama3-8b-8192",      # Fastest model for bulk processing
    chunk_size=800,               # Larger chunks = fewer API calls
    chunk_overlap=100,
    max_communities=25,           # Handle large corpus
    global_top_k=5,
    local_top_k=3,
    batch_size=20                # Process in larger batches
)

HIGH_QUALITY_CONFIG = GraphRAGConfig(
    model="mixtral-8x7b-32768",  # Best quality model
    chunk_size=500,               # Balanced chunk size
    chunk_overlap=100,
    max_communities=15,
    global_top_k=7,              # Consider more communities
    local_top_k=5,               # More entity context
    max_retries=5                # Retry for reliability
)


def get_config(use_case: str) -> GraphRAGConfig:
    """
    Get configuration for a specific use case
    
    Args:
        use_case: One of 'research', 'business', 'technical', 'news', 
                 'legal', 'support', 'large_scale', 'high_quality'
    
    Returns:
        GraphRAGConfig object
    """
    configs = {
        'research': RESEARCH_PAPERS_CONFIG,
        'business': BUSINESS_DOCUMENTS_CONFIG,
        'technical': TECHNICAL_DOCUMENTATION_CONFIG,
        'news': NEWS_ARTICLES_CONFIG,
        'legal': LEGAL_DOCUMENTS_CONFIG,
        'support': CUSTOMER_SUPPORT_CONFIG,
        'large_scale': LARGE_SCALE_CONFIG,
        'high_quality': HIGH_QUALITY_CONFIG
    }
    
    return configs.get(use_case.lower(), GraphRAGConfig())


def create_graphrag_from_config(config: GraphRAGConfig):
    """
    Create a GroqGraphRAG instance from a configuration
    
    Args:
        config: GraphRAGConfig object
    
    Returns:
        GroqGraphRAG instance
    """
    from graphrag_groq import GroqGraphRAG
    
    return GroqGraphRAG(
        api_key=config.api_key,
        model=config.model,
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        max_communities=config.max_communities
    )


# Example usage
if __name__ == "__main__":
    # Get configuration for research papers
    config = get_config('research')
    
    print("Research Papers Configuration:")
    print(f"  Model: {config.model}")
    print(f"  Chunk Size: {config.chunk_size}")
    print(f"  Chunk Overlap: {config.chunk_overlap}")
    print(f"  Max Communities: {config.max_communities}")
    print(f"  Global Top-K: {config.global_top_k}")
    print(f"  Local Top-K: {config.local_top_k}")
    
    # Create GraphRAG instance
    graphrag = create_graphrag_from_config(config)
    print(f"\nGraphRAG instance created with model: {graphrag.model}")

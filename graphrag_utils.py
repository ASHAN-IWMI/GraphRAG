"""
Utility Functions for GraphRAG
===============================

Helper functions for visualization, batch processing, and analysis
"""

import json
import os
from typing import List, Dict, Optional, Tuple
import networkx as nx
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt


def visualize_graph(graphrag, output_path: str = '/home/claude/graph_viz.png', 
                   figsize: Tuple[int, int] = (20, 16)):
    """
    Create a visualization of the knowledge graph
    
    Args:
        graphrag: GroqGraphRAG instance
        output_path: Where to save the visualization
        figsize: Figure size (width, height)
    """
    G = graphrag.graph
    
    if len(G.nodes()) == 0:
        print("No nodes in graph to visualize")
        return
    
    plt.figure(figsize=figsize)
    
    # Use spring layout for better visualization
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Color nodes by entity type
    entity_types = {}
    for node in G.nodes():
        if node in graphrag.entities:
            entity_types[node] = graphrag.entities[node].type
        else:
            entity_types[node] = 'UNKNOWN'
    
    # Create color map
    unique_types = list(set(entity_types.values()))
    colors = plt.cm.Set3(range(len(unique_types)))
    type_to_color = dict(zip(unique_types, colors))
    node_colors = [type_to_color[entity_types[node]] for node in G.nodes()]
    
    # Draw network
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                          node_size=500, alpha=0.7)
    nx.draw_networkx_edges(G, pos, alpha=0.3, width=1)
    nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
    
    # Add legend
    legend_elements = [plt.Line2D([0], [0], marker='o', color='w', 
                                 markerfacecolor=type_to_color[t], 
                                 markersize=10, label=t) 
                      for t in unique_types]
    plt.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    plt.title("Knowledge Graph Visualization", fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Graph visualization saved to: {output_path}")


def visualize_communities(graphrag, output_path: str = '/home/claude/communities_viz.png',
                         figsize: Tuple[int, int] = (20, 16)):
    """
    Visualize graph with communities highlighted
    
    Args:
        graphrag: GroqGraphRAG instance
        output_path: Where to save the visualization
        figsize: Figure size
    """
    G = graphrag.graph
    
    if len(G.nodes()) == 0 or len(graphrag.communities) == 0:
        print("No communities to visualize")
        return
    
    plt.figure(figsize=figsize)
    
    # Create node to community mapping
    node_to_community = {}
    for comm in graphrag.communities:
        for entity in comm.entities:
            node_to_community[entity] = comm.id
    
    # Use spring layout
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
    
    # Color by community
    colors = plt.cm.tab20(range(len(graphrag.communities)))
    node_colors = [colors[node_to_community.get(node, 0)] 
                   for node in G.nodes()]
    
    # Draw
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
                          node_size=500, alpha=0.7)
    nx.draw_networkx_edges(G, pos, alpha=0.2, width=1)
    nx.draw_networkx_labels(G, pos, font_size=7)
    
    # Add community labels
    for comm in graphrag.communities[:10]:  # Limit to top 10
        if comm.entities:
            # Find center of community
            comm_nodes = [n for n in G.nodes() if n in comm.entities]
            if comm_nodes:
                x_coords = [pos[n][0] for n in comm_nodes]
                y_coords = [pos[n][1] for n in comm_nodes]
                center_x = sum(x_coords) / len(x_coords)
                center_y = sum(y_coords) / len(y_coords)
                
                plt.text(center_x, center_y, f"C{comm.id}", 
                        fontsize=12, fontweight='bold',
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.7))
    
    plt.title("Communities in Knowledge Graph", fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Community visualization saved to: {output_path}")


def export_to_gephi(graphrag, output_path: str = '/home/claude/graph.gexf'):
    """
    Export graph in GEXF format for Gephi visualization
    
    Args:
        graphrag: GroqGraphRAG instance
        output_path: Output file path
    """
    G = graphrag.graph.copy()
    
    # Add attributes for visualization
    for node in G.nodes():
        if node in graphrag.entities:
            G.nodes[node]['entity_type'] = graphrag.entities[node].type
            G.nodes[node]['description'] = graphrag.entities[node].description
    
    # Add community information
    for comm in graphrag.communities:
        for entity in comm.entities:
            if entity in G.nodes():
                G.nodes[entity]['community'] = comm.id
                G.nodes[entity]['community_title'] = comm.title
    
    nx.write_gexf(G, output_path)
    print(f"Graph exported to GEXF format: {output_path}")


def batch_process_directory(graphrag, directory: str, file_extension: str = '.txt',
                           batch_size: int = 10, save_every: int = 50):
    """
    Process all files in a directory in batches
    
    Args:
        graphrag: GroqGraphRAG instance
        directory: Directory containing documents
        file_extension: File extension to process
        batch_size: Number of files per batch
        save_every: Save index every N documents
    """
    import glob
    from tqdm import tqdm
    
    # Find all files
    pattern = os.path.join(directory, f'*{file_extension}')
    files = glob.glob(pattern)
    
    if not files:
        print(f"No {file_extension} files found in {directory}")
        return
    
    print(f"Found {len(files)} files to process")
    
    documents = []
    processed = 0
    
    for i, filepath in enumerate(tqdm(files)):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                text = f.read()
            
            doc_id = os.path.basename(filepath)
            documents.append({'id': doc_id, 'text': text})
            
            # Process in batches
            if len(documents) >= batch_size:
                graphrag.index_documents(documents, verbose=False)
                processed += len(documents)
                documents = []
                
                # Save periodically
                if processed % save_every == 0:
                    graphrag.save_index(f'/home/claude/graphrag_checkpoint_{processed}.json')
                    print(f"Checkpoint saved at {processed} documents")
        
        except Exception as e:
            print(f"Error processing {filepath}: {e}")
            continue
    
    # Process remaining documents
    if documents:
        graphrag.index_documents(documents, verbose=False)
        processed += len(documents)
    
    print(f"Processed {processed} documents total")


def generate_summary_report(graphrag, output_path: str = '/home/claude/summary_report.txt'):
    """
    Generate a comprehensive summary report
    
    Args:
        graphrag: GroqGraphRAG instance
        output_path: Output file path
    """
    G = graphrag.graph
    
    report = []
    report.append("="*70)
    report.append("GRAPHRAG SUMMARY REPORT")
    report.append("="*70)
    report.append("")
    
    # Overview
    report.append("OVERVIEW")
    report.append("-"*70)
    report.append(f"Total Chunks: {len(graphrag.chunks)}")
    report.append(f"Total Entities: {len(graphrag.entities)}")
    report.append(f"Total Relationships: {len(graphrag.relationships)}")
    report.append(f"Total Claims: {len(graphrag.claims)}")
    report.append(f"Graph Nodes: {len(G.nodes())}")
    report.append(f"Graph Edges: {len(G.edges())}")
    report.append(f"Communities: {len(graphrag.communities)}")
    report.append("")
    
    # Entity types
    report.append("ENTITY TYPES")
    report.append("-"*70)
    type_counts = {}
    for entity in graphrag.entities.values():
        type_counts[entity.type] = type_counts.get(entity.type, 0) + 1
    
    for entity_type, count in sorted(type_counts.items(), key=lambda x: x[1], reverse=True):
        report.append(f"{entity_type}: {count}")
    report.append("")
    
    # Graph metrics
    report.append("GRAPH METRICS")
    report.append("-"*70)
    report.append(f"Density: {nx.density(G):.4f}")
    report.append(f"Average Degree: {sum(dict(G.degree()).values()) / len(G.nodes()):.2f}")
    
    if nx.is_connected(G):
        report.append(f"Average Shortest Path: {nx.average_shortest_path_length(G):.2f}")
    else:
        components = list(nx.connected_components(G))
        report.append(f"Connected Components: {len(components)}")
    report.append("")
    
    # Top entities by centrality
    report.append("TOP 10 MOST CONNECTED ENTITIES")
    report.append("-"*70)
    degree_centrality = nx.degree_centrality(G)
    top_entities = sorted(degree_centrality.items(), key=lambda x: x[1], reverse=True)[:10]
    
    for i, (entity, centrality) in enumerate(top_entities, 1):
        entity_type = graphrag.entities.get(entity, type('obj', (), {'type': 'UNKNOWN'})).type
        report.append(f"{i}. {entity} ({entity_type}) - {centrality:.3f}")
    report.append("")
    
    # Communities
    report.append("COMMUNITIES")
    report.append("-"*70)
    for i, comm in enumerate(graphrag.communities[:10], 1):
        report.append(f"\n{i}. {comm.title}")
        report.append(f"   Size: {len(comm.entities)} entities")
        report.append(f"   Summary: {comm.summary[:150]}...")
    report.append("")
    
    # Write report
    report_text = "\n".join(report)
    with open(output_path, 'w') as f:
        f.write(report_text)
    
    print(f"Summary report saved to: {output_path}")
    return report_text


def compare_graphs(graphrag1, graphrag2, output_path: str = '/home/claude/comparison.txt'):
    """
    Compare two GraphRAG indices
    
    Args:
        graphrag1: First GroqGraphRAG instance
        graphrag2: Second GroqGraphRAG instance
        output_path: Output file path
    """
    report = []
    report.append("="*70)
    report.append("GRAPHRAG COMPARISON")
    report.append("="*70)
    report.append("")
    
    # Size comparison
    report.append("SIZE COMPARISON")
    report.append("-"*70)
    report.append(f"{'Metric':<30} {'Graph 1':>15} {'Graph 2':>15} {'Difference':>15}")
    report.append("-"*70)
    
    metrics = [
        ('Entities', len(graphrag1.entities), len(graphrag2.entities)),
        ('Relationships', len(graphrag1.relationships), len(graphrag2.relationships)),
        ('Graph Nodes', len(graphrag1.graph.nodes()), len(graphrag2.graph.nodes())),
        ('Graph Edges', len(graphrag1.graph.edges()), len(graphrag2.graph.edges())),
        ('Communities', len(graphrag1.communities), len(graphrag2.communities))
    ]
    
    for name, val1, val2 in metrics:
        diff = val2 - val1
        report.append(f"{name:<30} {val1:>15} {val2:>15} {diff:>15}")
    report.append("")
    
    # Entity overlap
    entities1 = set(graphrag1.entities.keys())
    entities2 = set(graphrag2.entities.keys())
    
    overlap = entities1.intersection(entities2)
    only_in_1 = entities1 - entities2
    only_in_2 = entities2 - entities1
    
    report.append("ENTITY OVERLAP")
    report.append("-"*70)
    report.append(f"Common Entities: {len(overlap)}")
    report.append(f"Only in Graph 1: {len(only_in_1)}")
    report.append(f"Only in Graph 2: {len(only_in_2)}")
    report.append("")
    
    if only_in_2:
        report.append("New Entities in Graph 2 (sample):")
        for entity in list(only_in_2)[:10]:
            report.append(f"  - {entity}")
    report.append("")
    
    # Write report
    report_text = "\n".join(report)
    with open(output_path, 'w') as f:
        f.write(report_text)
    
    print(f"Comparison saved to: {output_path}")
    return report_text


def find_shortest_path(graphrag, entity1: str, entity2: str):
    """
    Find shortest path between two entities
    
    Args:
        graphrag: GroqGraphRAG instance
        entity1: First entity name
        entity2: Second entity name
    
    Returns:
        List of entities in the path, or None if no path exists
    """
    G = graphrag.graph
    
    if entity1 not in G.nodes() or entity2 not in G.nodes():
        print(f"One or both entities not found in graph")
        return None
    
    try:
        path = nx.shortest_path(G, entity1, entity2)
        print(f"Shortest path from {entity1} to {entity2}:")
        print(" → ".join(path))
        
        # Print relationship descriptions along the path
        print("\nRelationships:")
        for i in range(len(path) - 1):
            source, target = path[i], path[i+1]
            for rel in graphrag.relationships:
                if (rel.source == source and rel.target == target) or \
                   (rel.source == target and rel.target == source):
                    print(f"  {source} ↔ {target}: {rel.description}")
                    break
        
        return path
    
    except nx.NetworkXNoPath:
        print(f"No path exists between {entity1} and {entity2}")
        return None


def export_entities_to_csv(graphrag, output_path: str = '/home/claude/entities.csv'):
    """
    Export entities to CSV file
    
    Args:
        graphrag: GroqGraphRAG instance
        output_path: Output CSV file path
    """
    import csv
    
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Name', 'Type', 'Description', 'Num_Chunks'])
        
        for name, entity in graphrag.entities.items():
            writer.writerow([
                name,
                entity.type,
                entity.description,
                len(entity.chunk_ids)
            ])
    
    print(f"Entities exported to: {output_path}")


if __name__ == "__main__":
    print("GraphRAG Utilities")
    print("Import these functions in your scripts:")
    print("  - visualize_graph()")
    print("  - visualize_communities()")
    print("  - export_to_gephi()")
    print("  - batch_process_directory()")
    print("  - generate_summary_report()")
    print("  - compare_graphs()")
    print("  - find_shortest_path()")
    print("  - export_entities_to_csv()")

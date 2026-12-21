import networkx as nx


def convert_to_digraph(G_orig: nx.MultiDiGraph) -> nx.DiGraph:
    """Collapse parallel edges to their fastest alternative by length."""
    graph = nx.DiGraph()
    graph.graph.update(G_orig.graph)
    graph.add_nodes_from(G_orig.nodes(data=True))
    for source, targets in G_orig.adjacency():
        for target, edges in targets.items():
            best = min(edges.values(), key=lambda edge: edge['length'])
            graph.add_edge(source, target, **best)
    return graph

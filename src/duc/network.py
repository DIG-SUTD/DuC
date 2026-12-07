"""Network topologies and transition matrices."""

import networkx as nx
import numpy as np


def create_graph(graph_type, params):
    n = params['n']
    if graph_type == 'regular': # Regular graph
        d = params['d']
        graph_generator = lambda: nx.random_regular_graph(d, n)
    elif graph_type == 'cycle': # Cycle graph
        graph_generator = lambda: nx.cycle_graph(n)
    elif graph_type == 'complete': # Complete graph
        graph_generator = lambda: nx.complete_graph(n)
    elif graph_type == 'erdos_renyi': # Erdos-Renyi graph
        p = params['p']
        graph_generator = lambda: nx.erdos_renyi_graph(n, p)
    elif graph_type == 'torus':  # 2D Torus grid
        m = params['m']
        k = params['k']
        assert m * k == n, "Torus dimensions must satisfy m * k = n"
        assert m >= 3 and k >= 3
        graph_generator = lambda: nx.convert_node_labels_to_integers(
            nx.grid_2d_graph(m, k, periodic=True)
        )
    # Keep generating graph until connected
    while True:
        graph = graph_generator()
        if nx.is_connected(graph):
            return graph


def transition_matrix(G):
    n = len(G)
    P = np.zeros((n, n))
    for i in G:
        d = len(G[i]) # degree of node i
        for j in G[i]:
            P[i][j] = 1/d
    return P

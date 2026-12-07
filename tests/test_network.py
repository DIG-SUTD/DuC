
"""Tests for communication networks."""

import networkx as nx
import numpy as np

from duc import create_graph, transition_matrix


def test_complete_graph():

    N = 10

    G = create_graph(
        "complete",
        {"n": N}
    )

    assert G.number_of_nodes() == N

    assert G.number_of_edges() == N * (N - 1) // 2

    assert nx.is_connected(G)

    assert all(
        degree == N - 1
        for _, degree in G.degree()
    )


def test_cycle_graph():

    N = 10

    G = create_graph(
        "cycle",
        {"n": N}
    )

    assert G.number_of_nodes() == N

    assert G.number_of_edges() == N

    assert nx.is_connected(G)

    assert all(
        degree == 2
        for _, degree in G.degree()
    )


def test_transition_matrix():

    N = 10

    G = create_graph(
        "complete",
        {"n": N}
    )

    P = np.asarray(
        transition_matrix(G)
    )

    assert P.shape == (N, N)

    assert np.all(P >= 0)

    assert np.allclose(
        P.sum(axis=1), 1.0
    )

    assert np.allclose(
        np.diag(P), 0.0
    )

    expected = (
        np.ones((N, N)) - np.eye(N)
    ) / (N - 1)

    np.testing.assert_allclose(
        P, expected
    )


def test_transition_matrix_graph_support():

    G = create_graph(
        "cycle",
        {"n": 10}
    )

    P = transition_matrix(G)

    for i in G:

        for j in G:

            if G.has_edge(i, j):

                assert P[i][j] > 0

            else:

                assert P[i][j] == 0

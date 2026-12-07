
"""Tests for malicious nodes and attacks."""

import torch
import pytest

from duc import (
    create_graph,
    init_mal,
    mal_exec,
    Walker
)


def make_walker(node, ID="00"):

    model = torch.ones(
        2,
        dtype=torch.float64,
        requires_grad=True
    )

    optimizer = torch.optim.SGD(
        [model],
        lr=0.01
    )

    return Walker(
        ID=ID,
        starting_node=node,
        model=model,
        optimizer=optimizer,
        loss_func=torch.nn.MSELoss()
    )


def test_malicious_node_initialization():

    G = create_graph(
        "complete",
        {"n": 10}
    )

    init_mal(
        G,
        num_mal=2,
        zeta=1.0
    )

    malicious_nodes = [
        i for i in G
        if G.nodes[i]["mal"]
    ]

    assert len(malicious_nodes) == 2

    assert set(malicious_nodes) == set(
        G.graph["mal_nodes"]
    )


@pytest.mark.parametrize(
    "zeta, expected_population",
    [
        (0.0, 2),
        (1.0, 1)
    ]
)
def test_pacman_attack(
    zeta,
    expected_population
):

    G = create_graph(
        "complete",
        {"n": 5}
    )

    init_mal(
        G,
        num_mal=1,
        zeta=zeta
    )

    malicious_node = G.graph["mal_nodes"][0]

    benign_node = next(
        i for i in G
        if not G.nodes[i]["mal"]
    )

    benign_walker = make_walker(
        benign_node,
        ID="00"
    )

    malicious_walker = make_walker(
        malicious_node,
        ID="01"
    )

    RWs = [
        benign_walker,
        malicious_walker
    ]

    mal_exec(
        G,
        RWs,
        t=1,
        mal_action="eat"
    )

    assert len(RWs) == expected_population

    assert benign_walker in RWs

    if zeta == 1.0:

        assert malicious_walker not in RWs


def test_no_attack():

    G = create_graph(
        "complete",
        {"n": 5}
    )

    init_mal(
        G,
        num_mal=1,
        zeta=1.0
    )

    malicious_node = G.graph["mal_nodes"][0]

    walker = make_walker(malicious_node)

    RWs = [walker]

    mal_exec(
        G,
        RWs,
        t=1,
        mal_action="none"
    )

    assert len(RWs) == 1

    assert RWs[0] is walker


"""Tests for DIL, CIL, and DuC population regulation."""

import torch

from duc import (
    Walker,
    DIL,
    CIL,
    DuC,
    create_graph,
    init_mal
)

from duc.simulator import init_node_metadata


def make_graph():

    G = create_graph(
        "complete",
        {"n": 3}
    )

    init_mal(
        G,
        num_mal=0
    )

    init_node_metadata(G)

    return G


def make_walker(node=0, ID="00"):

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


def test_dil_duplication():

    G = make_graph()

    RWs = [make_walker()]

    alg_params = {
        "A": 5,
        "q": 1.0
    }

    DIL(
        G,
        RWs,
        alg_params,
        t=6
    )

    assert len(RWs) == 2

    assert RWs[0] is not RWs[1]

    assert RWs[0].model is not RWs[1].model

    torch.testing.assert_close(
        RWs[0].model,
        RWs[1].model
    )


def test_dil_threshold_boundary():

    G = make_graph()

    RWs = [make_walker()]

    alg_params = {
        "A": 5,
        "q": 1.0
    }

    DIL(
        G,
        RWs,
        alg_params,
        t=5
    )

    assert len(RWs) == 1


def test_dil_zero_probability():

    G = make_graph()

    RWs = [make_walker()]

    alg_params = {
        "A": 5,
        "q": 0.0
    }

    DIL(
        G,
        RWs,
        alg_params,
        t=10
    )

    assert len(RWs) == 1


def test_dil_at_most_one_duplication_per_node():

    G = make_graph()

    RWs = [
        make_walker(node=0, ID="00"),
        make_walker(node=0, ID="01")
    ]

    alg_params = {
        "A": 5,
        "q": 1.0
    }

    DIL(
        G,
        RWs,
        alg_params,
        t=10
    )

    assert len(RWs) == 3


def test_dil_cannot_recover_from_extinction():

    G = make_graph()

    G.nodes[0]["RW_cache"] = make_walker()

    RWs = []

    alg_params = {
        "A": 5,
        "q": 1.0
    }

    DIL(
        G,
        RWs,
        alg_params,
        t=10
    )

    assert len(RWs) == 0


def test_cil_recovers_from_extinction():

    G = make_graph()

    cached_walker = make_walker(node=0)

    cached_walker.num_updates = 3

    G.nodes[0]["RW_cache"] = cached_walker

    RWs = []

    alg_params = {
        "A2": 5,
        "q2": 1.0
    }

    CIL(
        G,
        RWs,
        alg_params,
        t=6
    )

    assert len(RWs) == 1

    assert RWs[0].current == 0

    assert RWs[0] is not cached_walker

    assert RWs[0].num_updates == 3

    torch.testing.assert_close(
        RWs[0].model,
        cached_walker.model
    )


def test_cil_threshold_boundary():

    G = make_graph()

    G.nodes[0]["RW_cache"] = make_walker()

    RWs = []

    alg_params = {
        "A2": 5,
        "q2": 1.0
    }

    CIL(
        G,
        RWs,
        alg_params,
        t=5
    )

    assert len(RWs) == 0


def test_cil_without_cache():

    G = make_graph()

    RWs = []

    alg_params = {
        "A2": 5,
        "q2": 1.0
    }

    CIL(
        G,
        RWs,
        alg_params,
        t=10
    )

    assert len(RWs) == 0


def test_cil_zero_probability():

    G = make_graph()

    G.nodes[0]["RW_cache"] = make_walker()

    RWs = []

    alg_params = {
        "A2": 5,
        "q2": 0.0
    }

    CIL(
        G,
        RWs,
        alg_params,
        t=10
    )

    assert len(RWs) == 0


def test_duc_duplication_and_creation():

    G = make_graph()

    RWs = [
        make_walker(node=0)
    ]

    G.nodes[1]["RW_cache"] = make_walker(
        node=1,
        ID="01"
    )

    alg_params = {
        "A": 5,
        "q": 1.0,
        "A2": 5,
        "q2": 1.0
    }

    DuC(
        G,
        RWs,
        alg_params,
        t=6
    )

    assert len(RWs) == 3

    locations = [
        RW.current
        for RW in RWs
    ]

    assert locations.count(0) == 2

    assert locations.count(1) == 1


def test_duc_recovers_from_extinction():

    G = make_graph()

    G.nodes[0]["RW_cache"] = make_walker()

    RWs = []

    alg_params = {
        "A": 5,
        "q": 1.0,
        "A2": 10,
        "q2": 1.0
    }

    DuC(
        G,
        RWs,
        alg_params,
        t=11
    )

    assert len(RWs) == 1

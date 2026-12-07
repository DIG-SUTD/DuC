
"""Tests for model-carrying random walkers."""

import torch

from torch.utils.data import DataLoader, TensorDataset

from duc import (
    Walker,
    create_graph,
    transition_matrix,
    model_eval
)

from duc.simulator import (
    init_nodes,
    init_node_metadata
)


def make_test_environment():

    G = create_graph(
        "complete",
        {"n": 4}
    )

    P = transition_matrix(G)

    X = torch.ones(
        (20, 2),
        dtype=torch.float64
    )

    y = torch.full(
        (20,),
        2.0,
        dtype=torch.float64
    )

    dataset = TensorDataset(X, y)

    model = torch.zeros(
        2,
        dtype=torch.float64,
        requires_grad=True
    )

    init_nodes(
        G,
        P,
        dataset=dataset,
        batch_size=5
    )

    init_node_metadata(G, model)

    optimizer = torch.optim.SGD(
        [model],
        lr=0.1,
        momentum=0.9
    )

    walker = Walker(
        ID="00",
        starting_node=0,
        model=model,
        optimizer=optimizer,
        loss_func=torch.nn.MSELoss()
    )

    loader = DataLoader(
        dataset,
        batch_size=5
    )

    return G, P, walker, loader


def test_walker_initialization():

    G, P, walker, loader = make_test_environment()

    assert walker.ID == "00"

    assert walker.current == 0

    assert walker.num_updates == 0


def test_walker_learning():

    G, P, walker, loader = make_test_environment()

    loss_before = model_eval(
        loader,
        walker.model,
        walker.loss_func
    )

    walker.optimize(G)

    loss_after = model_eval(
        loader,
        walker.model,
        walker.loss_func
    )

    assert walker.num_updates == 1

    assert loss_after < loss_before


def test_walker_movement():

    G, P, walker, loader = make_test_environment()

    for _ in range(20):

        previous_node = walker.current

        walker.move(G, P)

        assert G.has_edge(
            previous_node,
            walker.current
        )


def test_walker_fork():

    G, P, walker, loader = make_test_environment()

    walker.optimize(G)

    child = walker.fork("01")

    assert child.ID == "01"

    assert child.current == walker.current

    assert child.num_updates == walker.num_updates

    torch.testing.assert_close(
        child.model,
        walker.model
    )

    assert child.model is not walker.model

    assert child.optimizer is not walker.optimizer

    assert (
        child.optimizer.param_groups[0]["params"][0]
        is child.model
    )

    original_model = walker.model.detach().clone()

    child.optimize(G)

    torch.testing.assert_close(
        walker.model,
        original_model
    )


def test_walker_cache_independence():

    G, P, walker, loader = make_test_environment()

    walker.optimize(G)

    walker.update_node_cache(G, t=1)

    cached_walker = G.nodes[
        walker.current
    ]["RW_cache"]

    assert cached_walker is not None

    assert cached_walker is not walker

    assert (
        cached_walker.num_updates
        == walker.num_updates
    )

    cached_model = (
        cached_walker.model.detach().clone()
    )

    walker.optimize(G)

    torch.testing.assert_close(
        cached_walker.model,
        cached_model
    )


def test_walker_poison():

    G, P, walker, loader = make_test_environment()

    walker.optimize(G)

    walker.poison(G)

    torch.testing.assert_close(
        walker.model,
        torch.zeros_like(walker.model)
    )


"""Tests for learning and communication metrics."""

from types import SimpleNamespace

import numpy as np
import torch

from torch.utils.data import DataLoader, TensorDataset

from duc import (
    create_graph,
    walker_population,
    node_staleness,
    walker_cache_staleness,
    cumulative_communication,
    prepare_mse_statistics,
    mean_active_rw_mse,
    mean_active_rw_test_accuracy
)

from duc.simulator import init_node_metadata


def test_walker_population():

    assert walker_population([]) == 0

    assert walker_population(
        [object(), object(), object()]
    ) == 3


def test_cumulative_communication():

    Zt = np.array([
        5, 3, 4, 0, 2
    ])

    expected = np.array([
        0, 3, 7, 7, 9
    ])

    actual = cumulative_communication(Zt)

    np.testing.assert_array_equal(
        actual,
        expected
    )


def test_node_staleness():

    G = create_graph(
        "complete",
        {"n": 3}
    )

    init_node_metadata(G)

    assert np.isclose(
        node_staleness(G, t=5),
        5.0
    )


def test_empty_walker_cache_staleness():

    G = create_graph(
        "complete",
        {"n": 3}
    )

    init_node_metadata(G)

    assert walker_cache_staleness(
        G,
        [],
        t=5
    ) == 0


def test_walker_cache_staleness():

    G = create_graph(
        "complete",
        {"n": 3}
    )

    init_node_metadata(G)

    active_walker = SimpleNamespace(
        num_updates=4
    )

    cached_walker = SimpleNamespace(
        num_updates=2
    )

    G.nodes[0]["RW_cache"] = cached_walker

    staleness = walker_cache_staleness(
        G,
        [active_walker],
        t=5
    )

    expected = (
        (5 - 4) + (5 - 2)
    ) / 2

    assert np.isclose(
        staleness,
        expected
    )


def test_mean_squared_error():

    X = torch.eye(
        2,
        dtype=torch.float64
    )

    y = torch.tensor(
        [1.0, 2.0],
        dtype=torch.float64
    )

    model = torch.zeros(
        2,
        dtype=torch.float64
    )

    dataset = TensorDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=2
    )

    walker = SimpleNamespace(
        model=model
    )

    XX, Xy, yy = prepare_mse_statistics(
        loader,
        model
    )

    mse = mean_active_rw_mse(
        [walker],
        XX,
        Xy,
        yy
    )

    assert np.isclose(
        mse,
        2.5
    )


def test_classification_accuracy():

    X = torch.tensor([
        [4.0, 1.0],
        [3.0, 1.0]
    ])

    y = torch.tensor(
        [0, 1],
        dtype=torch.long
    )

    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=2
    )

    walker = SimpleNamespace(
        model=torch.nn.Identity()
    )

    accuracy = mean_active_rw_test_accuracy(
        [walker],
        loader
    )

    assert np.isclose(
        accuracy,
        0.5
    )

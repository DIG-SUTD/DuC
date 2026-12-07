
"""Integration tests for the DuC simulator."""

import numpy as np
import torch
import pytest

from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from duc import (
    create_graph,
    transition_matrix,
    simulation
)


def run_regression(
    algorithm="DuC",
    seed=42,
    algorithm_seed=101
):

    N = 5

    d = 2

    T = 20

    generator = torch.Generator()

    generator.manual_seed(123)

    X = torch.randn(
        50,
        d,
        generator=generator,
        dtype=torch.float64
    )

    true_model = torch.tensor(
        [1.0, 2.0],
        dtype=torch.float64
    )

    y = X @ true_model

    dataset = TensorDataset(X, y)

    G = create_graph(
        "complete",
        {"n": N}
    )

    P = transition_matrix(G)

    initial_model = torch.zeros(
        d,
        dtype=torch.float64,
        requires_grad=True
    )

    alg_params = {
        "alg_name": algorithm,
        "Z0": 3,
        "A": 3,
        "q": 1.0,
        "A2": 8,
        "q2": 1.0,
        "alg_init_t": 0,
        "exec_nodes": "all"
    }

    return simulation(
        T=T,
        optim=torch.optim.SGD,
        optim_params={"lr": 0.01},
        loss_func=nn.MSELoss(),
        G=G,
        P=P,
        alg_params=alg_params,
        initial_model=initial_model,
        dataset=dataset,
        task="regression",
        batch_size=5,
        num_mal=1,
        zeta=1.0,
        mal_action="eat",
        eval_every=1,
        seed=seed,
        algorithm_seed=algorithm_seed,
        progress=False,
        record_loss_history=False
    )


@pytest.mark.parametrize(
    "algorithm",
    ["DIL", "CIL", "DuC"]
)
def test_regression_simulation(algorithm):

    result = run_regression(
        algorithm=algorithm
    )

    assert result["algorithm"] == algorithm

    assert len(result["Zt"]) == 21

    assert result["Zt"][0] == 3

    assert np.all(
        result["Zt"] >= 0
    )

    assert len(
        result["staleness_system_t"]
    ) == 21

    assert len(
        result["mean_mse_t"]
    ) == 21

    assert np.isfinite(
        result["mean_mse_t"]
    ).all()

    assert np.all(
        result["mean_mse_t"] >= -1e-10
    )

    assert (
        result["cumulative_communication"][0]
        == 0
    )

    assert np.all(
        np.diff(
            result["cumulative_communication"]
        ) >= 0
    )

    assert (
        result["cumulative_communication"][-1]
        == result["Zt"][1:].sum()
    )


def test_simulation_reproducibility():

    result1 = run_regression(
        algorithm="DuC",
        seed=42,
        algorithm_seed=101
    )

    result2 = run_regression(
        algorithm="DuC",
        seed=42,
        algorithm_seed=101
    )

    metrics = [
        "Zt",
        "staleness_system_t",
        "mean_mse_t",
        "cumulative_communication"
    ]

    for metric in metrics:

        np.testing.assert_allclose(
            result1[metric],
            result2[metric]
        )


def test_shared_experimental_environment():

    results = []

    for k, algorithm in enumerate(
        ["DIL", "CIL", "DuC"]
    ):

        result = run_regression(
            algorithm=algorithm,
            seed=42,
            algorithm_seed=101 + k
        )

        results.append(result)

    reference = results[0]

    for result in results[1:]:

        assert set(
            result["mal_nodes"]
        ) == set(
            reference["mal_nodes"]
        )

        assert (
            result["starting_node"]
            == reference["starting_node"]
        )

        for i in result["graph"]:

            indices1 = result["graph"].nodes[i][
                "data"
            ].indices

            indices2 = reference["graph"].nodes[i][
                "data"
            ].indices

            assert indices1 == indices2


def test_classification_simulation():

    torch.manual_seed(42)

    N = 4

    X = torch.randn(
        40,
        4
    )

    y = (
        X[:, 0] > 0
    ).long()

    dataset = TensorDataset(X, y)

    test_loader = DataLoader(
        dataset,
        batch_size=10,
        shuffle=False
    )

    initial_model = nn.Sequential(
        nn.Linear(4, 8),
        nn.ReLU(),
        nn.Linear(8, 2)
    )

    G = create_graph(
        "complete",
        {"n": N}
    )

    P = transition_matrix(G)

    alg_params = {
        "alg_name": "DuC",
        "Z0": 2,
        "A": 3,
        "q": 1.0,
        "A2": 5,
        "q2": 1.0,
        "alg_init_t": 0,
        "exec_nodes": "all"
    }

    result = simulation(
        T=10,
        optim=torch.optim.Adam,
        optim_params={"lr": 0.01},
        loss_func=nn.CrossEntropyLoss(),
        G=G,
        P=P,
        alg_params=alg_params,
        initial_model=initial_model,
        dataset=dataset,
        test_loader=test_loader,
        task="classification",
        batch_size=5,
        num_mal=0,
        mal_action="none",
        eval_every=5,
        seed=42,
        algorithm_seed=101,
        progress=False,
        record_loss_history=False
    )

    assert len(result["Zt"]) == 11

    np.testing.assert_array_equal(
        result["accuracy_steps"],
        np.array([0, 5, 10])
    )

    assert len(result["accuracy"]) == 3

    assert np.isfinite(
        result["accuracy"]
    ).all()

    assert np.all(
        result["accuracy"] >= 0
    )

    assert np.all(
        result["accuracy"] <= 1
    )


def test_zero_time_horizon():

    G = create_graph(
        "complete",
        {"n": 2}
    )

    P = transition_matrix(G)

    X = torch.ones(
        (4, 2),
        dtype=torch.float64
    )

    y = torch.ones(
        4,
        dtype=torch.float64
    )

    dataset = TensorDataset(X, y)

    initial_model = torch.zeros(
        2,
        dtype=torch.float64,
        requires_grad=True
    )

    result = simulation(
        T=0,
        optim=torch.optim.SGD,
        optim_params={"lr": 0.01},
        loss_func=nn.MSELoss(),
        G=G,
        P=P,
        alg_params={
            "alg_name": "DIL",
            "Z0": 2,
            "A": 5,
            "q": 1.0
        },
        initial_model=initial_model,
        dataset=dataset,
        task="regression",
        seed=42,
        progress=False
    )

    assert len(result["Zt"]) == 1

    assert result["Zt"][0] == 2

    assert result[
        "cumulative_communication"
    ][0] == 0

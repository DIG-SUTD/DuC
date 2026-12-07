
"""Tests for synthetic regression datasets."""

import numpy as np
import torch
import pytest

from duc import (
    make_well_conditioned_data,
    make_ill_conditioned_data
)


def test_well_conditioned_data_shape():

    n = 1000
    d = 10

    dataset, x0 = make_well_conditioned_data(
        n=n,
        d=d,
        e=0.1
    )

    X, y = dataset.tensors

    assert len(dataset) == n

    assert X.shape == (n, d)

    assert y.numel() == n

    assert np.asarray(x0).size == d

    assert torch.isfinite(X).all()

    assert torch.isfinite(y).all()


def test_well_conditioned_spectrum():

    np.random.seed(42)

    n = 5000
    d = 10

    dataset, _ = make_well_conditioned_data(
        n=n,
        d=d
    )

    X, _ = dataset.tensors

    H = X.T @ X / n

    condition_number = np.linalg.cond(
        H.numpy()
    )

    assert condition_number < 2.0


@pytest.mark.parametrize(
    "cond_num",
    [1, 10, 30, 100]
)
def test_ill_conditioned_spectrum(cond_num):

    n = 1000
    d = 10

    dataset, _ = make_ill_conditioned_data(
        n=n,
        d=d,
        cond_num=cond_num,
        seed=42
    )

    X, _ = dataset.tensors

    H = X.T @ X / n

    actual_condition_number = np.linalg.cond(
        H.numpy()
    )

    assert np.isclose(
        actual_condition_number,
        cond_num,
        rtol=1e-5
    )


def test_ill_conditioned_reproducibility():

    dataset1, x01 = make_ill_conditioned_data(
        n=100,
        d=10,
        cond_num=30,
        seed=42
    )

    dataset2, x02 = make_ill_conditioned_data(
        n=100,
        d=10,
        cond_num=30,
        seed=42
    )

    X1, y1 = dataset1.tensors

    X2, y2 = dataset2.tensors

    torch.testing.assert_close(X1, X2)

    torch.testing.assert_close(y1, y2)

    np.testing.assert_allclose(x01, x02)


def test_different_seeds_generate_different_data():

    dataset1, _ = make_ill_conditioned_data(
        n=100,
        d=10,
        seed=42
    )

    dataset2, _ = make_ill_conditioned_data(
        n=100,
        d=10,
        seed=43
    )

    X1, _ = dataset1.tensors

    X2, _ = dataset2.tensors

    assert not torch.equal(X1, X2)

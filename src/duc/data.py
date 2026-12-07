
"""Synthetic datasets for linear regression experiments."""

import numpy as np
import torch

from torch.utils.data import TensorDataset


def make_well_conditioned_data(n, d, e=0.1):
    """Generate approximately well-conditioned Gaussian data
    for linear regression.

    Parameters
    ----------
    n : int
        Number of data samples.
    d : int
        Number of features.
    e : float, optional
        Standard deviation of observation noise.
        Default is 0.1.

    Returns
    -------
    dataset : TensorDataset
        Synthetic feature and target tensors.
    x0 : torch.Tensor
        Ground-truth model parameters.
    """

    # Generate features with isotropic covariance.
    A = np.random.multivariate_normal(
        np.zeros(d),
        5 * np.identity(d),
        n
    )

    # Generate ground-truth model parameters.
    x0 = np.random.normal(0, 5, d)

    # Generate targets with additive Gaussian noise.
    b = A @ x0 + np.random.normal(0, e, n)

    # Convert NumPy arrays to PyTorch tensors.
    A = torch.as_tensor(A, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64)
    x0 = torch.as_tensor(x0, dtype=torch.float64)

    dataset = TensorDataset(A, b)

    return dataset, x0


def make_ill_conditioned_data(
    n, d, e=0.1, cond_num=30, seed=42
):
    """Generate ill-conditioned data for linear regression
    with a prescribed condition number.

    Parameters
    ----------
    n : int
        Number of data samples.
    d : int
        Number of features.
    e : float, optional
        Standard deviation of observation noise.
        Default is 0.1.
    cond_num : float, optional
        Desired condition number of A.T @ A / n.
        Default is 30.
    seed : int, optional
        Random seed for reproducibility.
        Default is 42.

    Returns
    -------
    dataset : TensorDataset
        Synthetic feature and target tensors.
    x0 : torch.Tensor
        Ground-truth model parameters.
    """

    if n < d or cond_num < 1:
        raise ValueError(
            "Require n >= d and cond_num >= 1."
        )

    rng = np.random.default_rng(seed)

    # Fix the largest eigenvalue at 5 and control
    # the condition number through the smallest eigenvalue.
    eigenvalues = np.geomspace(
        5.0,
        5.0 / cond_num,
        d
    )

    # Construct a design matrix with the desired spectrum.
    Q, _ = np.linalg.qr(
        rng.standard_normal((n, d)),
        mode="reduced"
    )

    A = Q * np.sqrt(n * eigenvalues)

    # Equalize the contribution of each direction
    # to the initial noiseless MSE at zero initialization.
    signs = rng.choice([-1.0, 1.0], size=d)

    x0 = signs / np.sqrt(d * eigenvalues)

    # Generate targets with additive Gaussian noise.
    b = A @ x0 + rng.normal(0.0, e, size=n)

    # Convert NumPy arrays to PyTorch tensors.
    A = torch.as_tensor(A, dtype=torch.float64)
    b = torch.as_tensor(b, dtype=torch.float64)
    x0 = torch.as_tensor(x0, dtype=torch.float64)

    dataset = TensorDataset(A, b)

    return dataset, x0

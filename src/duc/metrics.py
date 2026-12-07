
"""Performance metrics for decentralized random-walk learning."""

import numpy as np
import torch


def walker_population(RWs):
    """Return the number of active walkers."""

    return len(RWs)


def node_staleness(G, t):
    """Compute the average staleness of node-cached models.

    Nodes without cached walkers are treated as having
    performed zero model updates.
    """

    if len(G) == 0:
        raise ValueError("The graph must not be empty.")

    total_staleness = 0.0

    for i in G:

        cached_RW = G.nodes[i]["RW_cache"]

        if cached_RW is not None:
            u_i = cached_RW.num_updates
        else:
            u_i = 0

        total_staleness += t - u_i

    return total_staleness / len(G)


def walker_cache_staleness(G, RWs, t):
    """Compute average staleness across active walkers
    and cached walkers.
    """

    all_staleness = []

    # Active walkers.
    for RW in RWs:

        all_staleness.append(
            t - RW.num_updates
        )

    # Cached walkers.
    for i in G:

        cached_RW = G.nodes[i]["RW_cache"]

        if cached_RW is not None:

            all_staleness.append(
                t - cached_RW.num_updates
            )

    if len(all_staleness) == 0:
        return 0.0

    return float(np.mean(all_staleness))


def cumulative_communication(Zt):
    """Compute cumulative model transmissions.

    Each active walker makes one model transmission
    per time step. The initial population at t=0
    does not incur communication cost.
    """

    edge_activations = np.asarray(
        Zt, dtype=np.int64
    ).copy()

    if edge_activations.size > 0:

        edge_activations[0] = 0

    return np.cumsum(edge_activations)


@torch.no_grad()
def prepare_mse_statistics(dataloader, model_ref):
    """Precompute global statistics for efficient
    linear regression MSE evaluation.
    """

    batches = list(dataloader)

    if not batches:
        raise ValueError("The dataloader is empty.")

    X = torch.cat(
        [x for x, y in batches], dim=0
    ).to(
        device=model_ref.device,
        dtype=model_ref.dtype
    )

    y = torch.cat(
        [y for x, y in batches], dim=0
    ).to(
        device=model_ref.device,
        dtype=model_ref.dtype
    ).reshape(-1)

    n_samples = len(y)

    XX = X.T @ X / n_samples

    Xy = X.T @ y / n_samples

    yy = y.square().mean()

    return XX, Xy, yy


@torch.no_grad()
def mean_active_rw_mse(RWs, XX, Xy, yy):
    """Compute the mean MSE across active linear
    regression walkers.
    """

    if not RWs:
        return np.nan

    W = torch.stack(
        [RW.model for RW in RWs]
    )

    mses = (
        ((W @ XX) * W).sum(dim=1)
        - 2 * (W @ Xy)
        + yy
    )

    return mses.clamp_min(0).mean().item()


@torch.no_grad()
def model_test_accuracy(model, test_loader):
    """Compute classification accuracy for a
    PyTorch model.

    Returns accuracy as a fraction between 0 and 1.
    """

    # Determine the model device, including models
    # without trainable parameters.
    param = next(model.parameters(), None)
    buffer = next(model.buffers(), None)

    if param is not None:
        device = param.device
    elif buffer is not None:
        device = buffer.device
    else:
        device = torch.device("cpu")

    # Preserve the original training mode.
    was_training = model.training

    model.eval()

    correct = 0
    total = 0

    try:

        for x, y in test_loader:

            x = x.to(device)
            y = y.to(device)

            outputs = model(x)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == y
            ).sum().item()

            total += y.numel()

    finally:

        model.train(was_training)

    if total == 0:
        raise ValueError("The test dataset is empty.")

    return correct / total


def mean_active_rw_test_accuracy(RWs, test_loader):
    """Compute mean classification accuracy
    across active walkers.
    """

    if not RWs:
        return np.nan

    accuracies = [
        model_test_accuracy(RW.model, test_loader)
        for RW in RWs
    ]

    return float(np.mean(accuracies))

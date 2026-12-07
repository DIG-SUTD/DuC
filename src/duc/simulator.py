
"""Simulation framework for decentralized random-walk learning."""

import copy
import random

import numpy as np
import torch

from torch import nn
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from .algorithms import DIL, CIL, DuC
from .walker import Walker
from .attacks import init_mal, mal_exec

from .metrics import (
    walker_population,
    node_staleness,
    walker_cache_staleness,
    cumulative_communication,
    prepare_mse_statistics,
    mean_active_rw_mse,
    mean_active_rw_test_accuracy
)


def init_nodes(
    G,
    P,
    dataset=None,
    train_loaders=None,
    batch_size=1
):
    """Initialize local datasets and transition probabilities.

    Users may provide either a global dataset to be
    partitioned across nodes or predefined local dataloaders.
    """

    if len(G) == 0:
        raise ValueError("The graph must not be empty.")

    if (dataset is None) == (train_loaders is None):
        raise ValueError(
            "Provide either dataset or train_loaders."
        )

    if dataset is not None:

        data_per_node = len(dataset) // len(G)

        if data_per_node == 0:
            raise ValueError(
                "Each node must receive at least one sample."
            )

        indices = np.random.permutation(len(dataset))

    for k, i in enumerate(G):

        node = G.nodes[i]

        if dataset is not None:

            local_indices = indices[
                k * data_per_node:
                (k + 1) * data_per_node
            ].tolist()

            local_data = Subset(
                dataset,
                local_indices
            )

            node["data"] = local_data

            node["dataloader"] = DataLoader(
                local_data,
                batch_size=batch_size,
                shuffle=True
            )

        else:

            node["dataloader"] = train_loaders[i]

        # Random-walk transition probabilities.
        node["neighbors"] = list(G[i])

        node["weights"] = [
            P[i][j] for j in node["neighbors"]
        ]


def init_node_metadata(G, initial_model=None):
    """Initialize local metadata and model caches."""

    for i in G:

        node = G.nodes[i]

        # Last visit time of the walker population.
        node["L_ik"] = {"0": 0}

        # Return-time samples.
        node["Ri_samples"] = []

        # Local model and loss history.
        node["model"] = copy.deepcopy(initial_model)
        node["loss"] = []

        # Local walker cache.
        node["RW_cache"] = None


def init_RWs(
    G,
    starting_node,
    initial_model,
    optim,
    optim_params,
    loss_func,
    alg_params
):
    """Initialize independent model-carrying walkers."""

    Z0 = alg_params["Z0"]

    if not isinstance(Z0, int) or Z0 < 0:
        raise ValueError(
            "Z0 must be a nonnegative integer."
        )

    RWs = []

    for k in range(Z0):

        model_copy = copy.deepcopy(initial_model)

        if isinstance(model_copy, nn.Module):

            parameters = model_copy.parameters()

        else:

            model_copy = (
                model_copy.detach()
                .clone()
                .requires_grad_(True)
            )

            parameters = [model_copy]

        optimizer = optim(
            parameters,
            **optim_params
        )

        RW = Walker(
            ID="0" + str(k),
            starting_node=starting_node,
            model=model_copy,
            optimizer=optimizer,
            loss_func=loss_func
        )

        RWs.append(RW)

    return RWs


def simulation(
    T,
    optim,
    optim_params,
    loss_func,
    G,
    P,
    alg_params,
    initial_model,
    *,
    dataset=None,
    train_loaders=None,
    global_dataloader=None,
    test_loader=None,
    task="regression",
    batch_size=1,
    num_mal=0,
    zeta=1.0,
    mal_action="none",
    mal_init_t=0,
    staleness_type=None,
    eval_every=None,
    starting_node=None,
    seed=None,
    algorithm_seed=None,
    progress=True,
    record_loss_history=True
):
    """Run a decentralized random-walk learning simulation.

    Supported algorithms
    --------------------
    DIL, CIL, DuC

    Supported tasks
    ---------------
    regression:
        Linear regression with a Tensor model.

    classification:
        Classification with a PyTorch nn.Module.

    Random seeds
    ------------
    seed : int, optional
        Random seed for environment initialization,
        including local data partitioning, malicious
        node selection, and initial walker location.

    algorithm_seed : int, optional
        Random seed for algorithm execution, including
        random-walk transitions, attack realizations,
        walker duplication and creation, and SGD.

        If None, algorithm execution continues with
        the existing random number generator states.

    Returns
    -------
    dict
        Walker population, system staleness,
        communication cost, learning performance,
        and final walkers.
    """

    # --------------------------------------------------
    # 1. Validate simulation parameters
    # --------------------------------------------------

    if not isinstance(T, int) or T < 0:
        raise ValueError(
            "T must be a nonnegative integer."
        )

    if task not in ("regression", "classification"):
        raise ValueError("Unknown learning task.")

    if mal_action not in ("none", "eat", "poison"):
        raise ValueError("Unknown attack type.")

    if len(G) == 0:
        raise ValueError("The graph must not be empty.")

    if set(G) != set(range(len(G))):
        raise ValueError(
            "Graph nodes must be labeled 0, ..., N-1."
        )

    P = np.asarray(P, dtype=float)

    if P.shape != (len(G), len(G)):
        raise ValueError(
            "Invalid transition matrix shape."
        )

    if not np.isfinite(P).all() or np.any(P < 0):
        raise ValueError(
            "Invalid transition probabilities."
        )

    for i in G:

        if not np.isclose(
            sum(P[i][j] for j in G[i]), 1.0
        ):

            raise ValueError(
                "Transition probabilities over neighbors "
                "must sum to one."
            )

    # --------------------------------------------------
    # 2. Select the population regulation algorithm
    # --------------------------------------------------

    algorithms = {
        "DIL": DIL,
        "CIL": CIL,
        "DuC": DuC
    }

    alg_name = alg_params["alg_name"]

    if alg_name not in algorithms:
        raise ValueError(
            "Supported algorithms: DIL, CIL, DuC."
        )

    alg_func = algorithms[alg_name]

    # Validate algorithm thresholds and probabilities.
    required_pairs = []

    if alg_name in ("DIL", "DuC"):
        required_pairs.append(("A", "q"))

    if alg_name in ("CIL", "DuC"):
        required_pairs.append(("A2", "q2"))

    for threshold, probability in required_pairs:

        if alg_params[threshold] < 0:
            raise ValueError(
                f"{threshold} must be nonnegative."
            )

        if not 0 <= alg_params[probability] <= 1:
            raise ValueError(
                f"{probability} must be between 0 and 1."
            )

    # --------------------------------------------------
    # 3. Configure performance evaluation
    # --------------------------------------------------

    if eval_every is None:

        eval_every = (
            1 if task == "regression" else 50
        )

    if not isinstance(eval_every, int) or eval_every < 1:
        raise ValueError(
            "eval_every must be a positive integer."
        )

    # Preserve the two staleness definitions.
    if staleness_type is None:

        staleness_type = (
            "node" if task == "regression"
            else "walker_cache"
        )

    if staleness_type not in (
        "node", "walker_cache"
    ):
        raise ValueError("Unknown staleness type.")

    # Validate model and evaluation data.
    if task == "regression":

        if not isinstance(initial_model, torch.Tensor):
            raise TypeError(
                "Regression requires a Tensor model."
            )

        if initial_model.ndim != 1:
            raise ValueError(
                "The regression model must be a vector."
            )

        if global_dataloader is None:

            if dataset is None:
                raise ValueError(
                    "Provide global_dataloader for regression."
                )

            global_dataloader = DataLoader(
                dataset,
                batch_size=128,
                shuffle=False
            )

    else:

        if not isinstance(initial_model, nn.Module):
            raise TypeError(
                "Classification requires an nn.Module."
            )

        if test_loader is None:
            raise ValueError(
                "Classification requires test_loader."
            )

    # --------------------------------------------------
    # 4. Initialize environment randomness
    # --------------------------------------------------

    if seed is not None:

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    # Copy the graph to avoid modifying the user's
    # original graph during the simulation.
    G = G.copy()

    # Initialize local datasets and transition probabilities.
    init_nodes(
        G,
        P,
        dataset=dataset,
        train_loaders=train_loaders,
        batch_size=batch_size
    )

    # Initialize malicious nodes.
    init_mal(
        G,
        num_mal=num_mal,
        zeta=zeta
    )

    # Initialize local model caches.
    init_node_metadata(
        G,
        initial_model
    )

    # All initial walkers start at the same node.
    if starting_node is None:

        starting_node = random.choice(list(G))

    if starting_node not in G:
        raise ValueError("Invalid starting node.")

    # Initialize walkers.
    RWs = init_RWs(
        G,
        starting_node,
        initial_model,
        optim,
        optim_params,
        loss_func,
        alg_params
    )

    # --------------------------------------------------
    # 5. Initialize algorithm randomness
    # --------------------------------------------------

    # Separate algorithm execution randomness from
    # environment initialization randomness.
    if algorithm_seed is not None:

        random.seed(algorithm_seed)
        np.random.seed(algorithm_seed)
        torch.manual_seed(algorithm_seed)

    # --------------------------------------------------
    # 6. Initialize performance metrics
    # --------------------------------------------------

    Zt = np.zeros(T + 1, dtype=int)

    staleness_system_t = np.zeros(T + 1)

    evaluation_steps = []
    performance = []

    # Precompute global regression statistics.
    if task == "regression":

        XX, Xy, yy = prepare_mse_statistics(
            global_dataloader,
            initial_model
        )

    def evaluate():
        """Evaluate active walkers."""

        if task == "regression":

            return mean_active_rw_mse(
                RWs, XX, Xy, yy
            )

        return mean_active_rw_test_accuracy(
            RWs,
            test_loader
        )

    def compute_staleness(t):
        """Evaluate the selected staleness metric."""

        if staleness_type == "node":

            return node_staleness(G, t)

        return walker_cache_staleness(
            G, RWs, t
        )

    # Record initial system state.
    Zt[0] = walker_population(RWs)

    staleness_system_t[0] = compute_staleness(0)

    evaluation_steps.append(0)

    performance.append(evaluate())

    # --------------------------------------------------
    # 7. Main decentralized learning loop
    # --------------------------------------------------

    for t in tqdm(
        range(1, T + 1),
        disable=not progress,
        leave=False
    ):

        # Step 1: Execute attacks.
        attack_active = (
            t >= mal_init_t
            and mal_action != "none"
        )

        if attack_active:

            mal_exec(
                G,
                RWs,
                t,
                mal_action=mal_action,
                global_dataloader=(
                    global_dataloader
                    if task == "regression"
                    and record_loss_history
                    else None
                )
            )

        # Step 2: Regulate the walker population.
        alg_func(
            G,
            RWs,
            alg_params,
            t
        )

        # Step 3: Local learning, caching, and movement.
        for RW in RWs:

            i = RW.current

            poisoned = (
                attack_active
                and G.nodes[i]["mal"]
                and mal_action == "poison"
            )

            if not poisoned:

                RW.optimize(G)

                if (
                    task == "regression"
                    and record_loss_history
                ):

                    RW.update_loss(
                        global_dataloader
                    )

                RW.update_node_cache(G, t)

            RW.move(G, P)

        # Maintain cached loss histories.
        if (
            task == "regression"
            and record_loss_history
        ):

            for i in G:

                cached_RW = G.nodes[i]["RW_cache"]

                if (
                    cached_RW is not None
                    and cached_RW.loss
                    and len(cached_RW.loss) == t - 1
                ):

                    cached_RW.loss.append(
                        cached_RW.loss[-1]
                    )

        # Step 4: Record population and staleness.
        Zt[t] = walker_population(RWs)

        staleness_system_t[t] = compute_staleness(t)

        # Step 5: Evaluate learning performance.
        if t % eval_every == 0 or t == T:

            evaluation_steps.append(t)

            if RWs:

                performance.append(evaluate())

            else:

                # Carry forward the last recorded
                # performance during extinction.
                performance.append(
                    performance[-1]
                )

    # --------------------------------------------------
    # 8. Compute communication cost
    # --------------------------------------------------

    # Each active walker makes one move per round.
    edge_activations = Zt.copy()
    edge_activations[0] = 0

    communication = cumulative_communication(Zt)

    # --------------------------------------------------
    # 9. Assemble simulation results
    # --------------------------------------------------

    result = {
        "algorithm": alg_name,
        "task": task,
        "staleness_type": staleness_type,
        "starting_node": starting_node,
        "mal_nodes": G.graph["mal_nodes"],
        "Zt": Zt,
        "staleness_system_t": staleness_system_t,
        "edge_activations": edge_activations,
        "cumulative_communication": communication,
        "evaluation_steps": np.asarray(evaluation_steps),
        "final_walkers": RWs,
        "graph": G
    }

    if task == "regression":

        result["mean_mse_t"] = np.asarray(
            performance
        )

    else:

        result["accuracy"] = np.asarray(
            performance
        )

        result["accuracy_steps"] = np.asarray(
            evaluation_steps
        )

    return result

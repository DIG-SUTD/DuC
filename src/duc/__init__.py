
"""DuC: Resilient Random-Walk Learning via Duplication and Creation."""

from .algorithms import (
    DIL,
    CIL,
    DuC
)

from .network import (
    create_graph,
    transition_matrix
)

from .data import (
    make_well_conditioned_data,
    make_ill_conditioned_data
)

from .walker import (
    Walker,
    model_optim,
    model_eval
)

from .attacks import (
    init_mal,
    mal_exec
)

from .metrics import (
    walker_population,
    node_staleness,
    walker_cache_staleness,
    cumulative_communication,
    prepare_mse_statistics,
    mean_active_rw_mse,
    model_test_accuracy,
    mean_active_rw_test_accuracy
)

from .simulator import simulation


__version__ = "0.1.0"


__all__ = [
    # Algorithms
    "DIL",
    "CIL",
    "DuC",

    # Network
    "create_graph",
    "transition_matrix",

    # Synthetic datasets
    "make_well_conditioned_data",
    "make_ill_conditioned_data",

    # Random walker
    "Walker",
    "model_optim",
    "model_eval",

    # Attacks
    "init_mal",
    "mal_exec",

    # Performance metrics
    "walker_population",
    "node_staleness",
    "walker_cache_staleness",
    "cumulative_communication",
    "prepare_mse_statistics",
    "mean_active_rw_mse",
    "model_test_accuracy",
    "mean_active_rw_test_accuracy",

    # Simulation
    "simulation",
]

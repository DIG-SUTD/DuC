
"""MNIST classification under Pac-Man attacks.

Monte Carlo comparison of DIL, CIL, and DuC.
"""

import random
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm.auto import tqdm

from duc import (
    create_graph,
    transition_matrix,
    simulation
)


# --------------------------------------------------
# 1. Random seed management
# --------------------------------------------------

def set_seed(seed):
    """Initialize random number generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------
# 2. Neural network model
# --------------------------------------------------

class MNISTModel(nn.Module):
    """Multilayer perceptron for MNIST classification."""

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):

        return self.network(x)


# --------------------------------------------------
# 3. Load MNIST datasets
# --------------------------------------------------

def load_mnist(data_root):
    """Download and load MNIST training and test sets."""

    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root=str(data_root),
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.MNIST(
        root=str(data_root),
        train=False,
        download=True,
        transform=transform
    )

    return train_dataset, test_dataset


def select_subset(dataset, size, seed):
    """Select a reproducible random subset."""

    if size is None:

        return dataset

    if not isinstance(size, int) or not 1 <= size <= len(dataset):

        raise ValueError("Invalid dataset subset size.")

    rng = np.random.default_rng(seed)

    indices = rng.choice(
        len(dataset),
        size=size,
        replace=False
    ).tolist()

    return Subset(dataset, indices)


# --------------------------------------------------
# 4. Monte Carlo statistics
# --------------------------------------------------

def compute_statistics(values):
    """Compute Monte Carlo means and confidence intervals."""

    values = np.asarray(values, dtype=float)

    num_runs = values.shape[0]

    mean = np.mean(values, axis=0)

    if num_runs > 1:

        std = np.std(
            values,
            axis=0,
            ddof=1
        )

        sem = std / np.sqrt(num_runs)

        ci = 1.96 * sem

    else:

        std = np.full_like(mean, np.nan)

        sem = np.full_like(mean, np.nan)

        ci = np.full_like(mean, np.nan)

    return {
        "mean": mean,
        "std": std,
        "sem": sem,
        "lower": mean - ci,
        "upper": mean + ci
    }


def align_accuracy_by_communication(result, budgets):
    """Align test accuracy to a common communication budget.

    Use the last recorded accuracy whose communication
    cost does not exceed the specified budget.

    For budgets beyond the final communication cost,
    retain the final recorded accuracy.
    """

    communication = result[
        "cumulative_communication"
    ][result["accuracy_steps"]]

    accuracy = result["accuracy"]

    indices = np.searchsorted(
        communication,
        budgets,
        side="right"
    ) - 1

    indices = np.clip(
        indices,
        0,
        len(accuracy) - 1
    )

    return accuracy[indices]


# --------------------------------------------------
# 5. Plotting utilities
# --------------------------------------------------

def plot_statistics(
    ax,
    x,
    statistics,
    label,
    style,
    show_ci=True,
    scale=1.0,
    upper_bound=None
):
    """Plot Monte Carlo means and confidence intervals."""

    mean = scale * statistics["mean"]

    ax.plot(
        x,
        mean,
        label=label,
        **style
    )

    if show_ci:

        lower = scale * statistics["lower"]

        upper = scale * statistics["upper"]

        lower = np.maximum(lower, 0)

        if upper_bound is not None:

            upper = np.minimum(
                upper,
                upper_bound
            )

        ax.fill_between(
            x,
            lower,
            upper,
            color=style["color"],
            alpha=0.12,
            linewidth=0
        )


# --------------------------------------------------
# 6. Main experiment
# --------------------------------------------------

def main(
    num_runs=3,
    T=100,
    train_size=6000,
    test_size=2000,
    eval_every=50,
    long_threshold=400,
    show_ci=True,
    device="cpu",
    data_root=None
):
    """Run Monte Carlo MNIST experiments.

    Parameters
    ----------
    num_runs : int
        Number of independent runs per configuration.

    T : int
        Number of time steps per run.

    train_size : int or None
        Number of training samples. None uses the
        complete MNIST training set.

    test_size : int or None
        Number of test samples. None uses the
        complete MNIST test set.

    eval_every : int
        Test accuracy evaluation interval.

    long_threshold : int
        Creation threshold for CIL-large and DuC.

    show_ci : bool
        Whether to display approximate 95% confidence
        intervals.

    device : str
        PyTorch device: cpu, cuda, or mps.

    data_root : str or Path or None
        Directory for storing the MNIST dataset.
    """

    # --------------------------------------------------
    # 6.1 Validate experiment parameters
    # --------------------------------------------------

    if not isinstance(num_runs, int) or num_runs < 1:

        raise ValueError(
            "num_runs must be a positive integer."
        )

    if not isinstance(T, int) or T < 1:

        raise ValueError(
            "T must be a positive integer."
        )

    if not isinstance(eval_every, int) or eval_every < 1:

        raise ValueError(
            "eval_every must be a positive integer."
        )

    if long_threshold < 0:

        raise ValueError(
            "long_threshold must be nonnegative."
        )

    device = torch.device(device)

    if device.type == "cuda":

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA is not available."
            )

    if device.type == "mps":

        if not torch.backends.mps.is_available():

            raise RuntimeError(
                "MPS is not available."
            )

    # --------------------------------------------------
    # 6.2 Experimental settings
    # --------------------------------------------------

    N = 20

    Z0 = 5

    learning_rate = 0.001

    batch_size = 256

    test_batch_size = 1024

    num_mal = 1

    zeta = 1.0

    mal_action = "eat"

    mal_init_t = 0

    base_environment_seed = 42

    base_algorithm_seed = 2000000

    test_seed = 3000000

    # --------------------------------------------------
    # 6.3 Algorithm configurations
    # --------------------------------------------------

    configurations = {

        "DIL": {
            "alg_name": "DIL",
            "A": 5,
            "q": 1.0
        },

        "CIL-small": {
            "alg_name": "CIL",
            "A2": 5,
            "q2": 1.0
        },

        "CIL-large": {
            "alg_name": "CIL",
            "A2": long_threshold,
            "q2": 1.0
        },

        "DuC": {
            "alg_name": "DuC",
            "A": 10,
            "q": 1.0,
            "A2": long_threshold,
            "q2": 1.0
        }
    }

    configuration_labels = {

        "DIL":
            "DIL (A=5)",

        "CIL-small":
            "CIL (B=5)",

        "CIL-large":
            f"CIL (B={long_threshold})",

        "DuC":
            f"DuC (A=10, B={long_threshold})"
    }

    common_alg_params = {
        "Z0": Z0,
        "alg_init_t": 0,
        "exec_nodes": "all"
    }

    # --------------------------------------------------
    # 6.4 Load MNIST
    # --------------------------------------------------

    if data_root is None:

        data_root = (
            Path(__file__).resolve().parents[1]
            / "data"
            / "mnist"
        )

    full_train_dataset, full_test_dataset = load_mnist(
        data_root
    )

    # Keep the test set fixed across all experiments.
    test_dataset = select_subset(
        full_test_dataset,
        size=test_size,
        seed=test_seed
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=0
    )

    effective_train_size = (
        len(full_train_dataset)
        if train_size is None
        else train_size
    )

    if effective_train_size < N:

        raise ValueError(
            "Each node must receive training samples."
        )

    if effective_train_size % N != 0:

        raise ValueError(
            "Training size must be divisible by N."
        )

    # --------------------------------------------------
    # 6.5 Allocate experiment results
    # --------------------------------------------------

    results = {
        name: []
        for name in configurations
    }

    print("=" * 60)

    print("MNIST Classification")

    print("=" * 60)

    print("Device:", device)

    print("Runs per configuration:", num_runs)

    print(
        "Total simulations:",
        num_runs * len(configurations)
    )

    print("Time horizon:", T)

    print("Number of nodes:", N)

    print("Training samples:", effective_train_size)

    print("Testing samples:", len(test_dataset))

    print(
        "Training samples per node:",
        effective_train_size // N
    )

    print("Batch size:", batch_size)

    print("Learning rate:", learning_rate)

    print("Initial walkers:", Z0)

    print("Malicious nodes:", num_mal)

    print("Evaluation interval:", eval_every)

    print("=" * 60)

    # --------------------------------------------------
    # 7. Monte Carlo experiments
    # --------------------------------------------------

    for run in tqdm(
        range(num_runs),
        desc="MNIST Monte Carlo runs"
    ):

        # ----------------------------------------------
        # 7.1 Initialize the shared environment
        # ----------------------------------------------

        environment_seed = (
            base_environment_seed + run
        )

        set_seed(environment_seed)

        # ----------------------------------------------
        # 7.2 Select training data
        # ----------------------------------------------

        train_dataset = select_subset(
            full_train_dataset,
            size=train_size,
            seed=environment_seed
        )

        # ----------------------------------------------
        # 7.3 Construct the network
        # ----------------------------------------------

        G = create_graph(
            "complete",
            {"n": N}
        )

        P = transition_matrix(G)

        # ----------------------------------------------
        # 7.4 Initialize the shared neural network
        # ----------------------------------------------

        initial_model = MNISTModel().to(device)

        reference_environment = None

        # ----------------------------------------------
        # 7.5 Run each algorithm configuration
        # ----------------------------------------------

        for k, (name, config) in enumerate(
            configurations.items()
        ):

            algorithm_seed = (
                base_algorithm_seed
                + len(configurations) * run
                + k
            )

            current_params = {
                **common_alg_params,
                **config
            }

            result = simulation(
                T=T,

                optim=torch.optim.Adam,

                optim_params={
                    "lr": learning_rate
                },

                loss_func=nn.CrossEntropyLoss(),

                G=G,

                P=P,

                alg_params=current_params,

                initial_model=initial_model,

                dataset=train_dataset,

                test_loader=test_loader,

                task="classification",

                batch_size=batch_size,

                num_mal=num_mal,

                zeta=zeta,

                mal_action=mal_action,

                mal_init_t=mal_init_t,

                staleness_type="walker_cache",

                eval_every=eval_every,

                seed=environment_seed,

                algorithm_seed=algorithm_seed,

                progress=False,

                record_loss_history=False
            )

            # ------------------------------------------
            # 7.6 Verify shared experimental environment
            # ------------------------------------------

            current_environment = {

                "mal_nodes": tuple(
                    result["mal_nodes"]
                ),

                "starting_node":
                    result["starting_node"],

                "data_partition": tuple(
                    tuple(
                        result["graph"].nodes[i][
                            "data"
                        ].indices
                    )
                    for i in result["graph"]
                )
            }

            if reference_environment is None:

                reference_environment = (
                    current_environment
                )

            else:

                assert (
                    current_environment
                    == reference_environment
                ), "Experimental environments differ."

            # ------------------------------------------
            # 7.7 Validate simulation outputs
            # ------------------------------------------

            assert len(
                result["Zt"]
            ) == T + 1

            assert len(
                result["staleness_system_t"]
            ) == T + 1

            assert result["Zt"][0] == Z0

            assert np.all(
                result["Zt"] >= 0
            )

            assert len(
                result["accuracy"]
            ) == len(
                result["accuracy_steps"]
            )

            assert result["accuracy_steps"][0] == 0

            assert result["accuracy_steps"][-1] == T

            assert np.isfinite(
                result["accuracy"]
            ).all()

            assert np.all(
                result["accuracy"] >= 0
            )

            assert np.all(
                result["accuracy"] <= 1
            )

            assert (
                result["cumulative_communication"][-1]
                == result["Zt"][1:].sum()
            )

            # ------------------------------------------
            # 7.8 Store numerical results
            # ------------------------------------------

            run_result = {

                "run":
                    run + 1,

                "configuration":
                    name,

                "alg_params":
                    current_params.copy(),

                "environment_seed":
                    environment_seed,

                "algorithm_seed":
                    algorithm_seed,

                "mal_nodes":
                    tuple(result["mal_nodes"]),

                "starting_node":
                    result["starting_node"],

                "Zt":
                    result["Zt"].copy(),

                "staleness_system_t":
                    result["staleness_system_t"].copy(),

                "accuracy":
                    result["accuracy"].copy(),

                "accuracy_steps":
                    result["accuracy_steps"].copy(),

                "cumulative_communication":
                    result["cumulative_communication"].copy()
            }

            results[name].append(
                run_result
            )

            # Release references to the graph,
            # neural networks, and optimizer states.
            del result

    # --------------------------------------------------
    # 8. Compute Monte Carlo statistics
    # --------------------------------------------------

    statistics = {}

    for name in configurations:

        configuration_results = results[name]

        population = np.stack([
            result["Zt"]
            for result in configuration_results
        ])

        staleness = np.stack([
            result["staleness_system_t"]
            for result in configuration_results
        ])

        accuracy = np.stack([
            result["accuracy"]
            for result in configuration_results
        ])

        communication = np.stack([
            result["cumulative_communication"]
            for result in configuration_results
        ])

        statistics[name] = {

            "population":
                compute_statistics(population),

            "staleness":
                compute_statistics(staleness),

            "accuracy":
                compute_statistics(accuracy),

            "communication":
                compute_statistics(communication)
        }

    # --------------------------------------------------
    # 9. Align accuracy by communication budget
    # --------------------------------------------------

    max_communication = max(

        int(
            result["cumulative_communication"][-1]
        )

        for name in configurations

        for result in results[name]
    )

    communication_budgets = np.unique(
        np.linspace(
            0,
            max_communication,
            num=200,
            dtype=int
        )
    )

    for name in configurations:

        aligned_accuracy = np.stack([

            align_accuracy_by_communication(
                result,
                communication_budgets
            )

            for result in results[name]
        ])

        statistics[name][
            "accuracy_vs_communication"
        ] = compute_statistics(
            aligned_accuracy
        )

    # --------------------------------------------------
    # 10. Report experimental results
    # --------------------------------------------------

    print("\n" + "=" * 60)

    print("MNIST Monte Carlo Results")

    print("=" * 60)

    for name in configurations:

        stat = statistics[name]

        population = np.stack([
            result["Zt"]
            for result in results[name]
        ])

        extinction_probability = np.mean(
            np.any(
                population == 0,
                axis=1
            )
        )

        final_extinction_probability = np.mean(
            population[:, -1] == 0
        )

        print(
            f"\n{configuration_labels[name]}"
        )

        print("-" * 50)

        print(
            "Number of runs:",
            len(results[name])
        )

        print(
            "Mean final population:",
            stat["population"]["mean"][-1]
        )

        print(
            "Mean population:",
            stat["population"]["mean"].mean()
        )

        print(
            "Mean system staleness:",
            stat["staleness"]["mean"].mean()
        )

        print(
            "Mean initial accuracy:",
            f'{100 * stat["accuracy"]["mean"][0]:.2f}%'
        )

        print(
            "Mean final recorded accuracy:",
            f'{100 * stat["accuracy"]["mean"][-1]:.2f}%'
        )

        print(
            "Mean total communication:",
            stat["communication"]["mean"][-1]
        )

        print(
            "Probability of reaching extinction:",
            f"{100 * extinction_probability:.2f}%"
        )

        print(
            "Final extinction probability:",
            f"{100 * final_extinction_probability:.2f}%"
        )

        if num_runs > 1:

            print(
                "Final accuracy standard error:",
                f'{100 * stat["accuracy"]["sem"][-1]:.2f} pp'
            )

    # --------------------------------------------------
    # 11. Plotting styles
    # --------------------------------------------------

    plot_styles = {

        "DIL": {
            "color": "tab:blue",
            "linestyle": "--",
            "linewidth": 1.8,
            "zorder": 4
        },

        "CIL-small": {
            "color": "tab:orange",
            "linestyle": ":",
            "linewidth": 2.0,
            "zorder": 3
        },

        "CIL-large": {
            "color": "tab:red",
            "linestyle": "-.",
            "linewidth": 1.8,
            "zorder": 2
        },

        "DuC": {
            "color": "tab:green",
            "linestyle": "-",
            "linewidth": 1.8,
            "zorder": 1
        }
    }

    # --------------------------------------------------
    # 12. Visualize experimental results
    # --------------------------------------------------

    time_steps = np.arange(T + 1)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8)
    )

    for name in configurations:

        stat = statistics[name]

        style = plot_styles[name]

        label = configuration_labels[name]

        display_ci = (
            show_ci and num_runs > 1
        )

        accuracy_steps = results[name][0][
            "accuracy_steps"
        ]

        # ----------------------------------------------
        # Walker population
        # ----------------------------------------------

        plot_statistics(
            axes[0, 0],
            time_steps,
            stat["population"],
            label,
            style,
            show_ci=display_ci
        )

        # ----------------------------------------------
        # System staleness
        # ----------------------------------------------

        plot_statistics(
            axes[0, 1],
            time_steps,
            stat["staleness"],
            label,
            style,
            show_ci=display_ci
        )

        # ----------------------------------------------
        # Accuracy versus time
        # ----------------------------------------------

        plot_statistics(
            axes[1, 0],
            accuracy_steps,
            stat["accuracy"],
            label,
            style,
            show_ci=display_ci,
            scale=100,
            upper_bound=100
        )

        # ----------------------------------------------
        # Accuracy versus communication
        # ----------------------------------------------

        plot_statistics(
            axes[1, 1],
            communication_budgets,
            stat["accuracy_vs_communication"],
            label,
            style,
            show_ci=display_ci,
            scale=100,
            upper_bound=100
        )

    axes[0, 0].set_xlabel(
        "Time step"
    )

    axes[0, 0].set_ylabel(
        "Mean walker population"
    )

    axes[0, 1].set_xlabel(
        "Time step"
    )

    axes[0, 1].set_ylabel(
        "Mean system staleness"
    )

    axes[1, 0].set_xlabel(
        "Time step"
    )

    axes[1, 0].set_ylabel(
        "Test accuracy (%)"
    )

    axes[1, 1].set_xlabel(
        "Communication budget"
    )

    axes[1, 1].set_ylabel(
        "Test accuracy (%)"
    )

    for ax in axes.flat:

        ax.legend(fontsize=9)

        ax.grid(alpha=0.3)

        ax.set_ylim(bottom=0)

    axes[1, 0].set_ylim(0, 100)

    axes[1, 1].set_ylim(0, 100)

    fig.suptitle(
        "MNIST Classification\n"
        f"({num_runs} Monte Carlo Runs)"
    )

    plt.tight_layout()

    plt.show()

    return (
        results,
        statistics,
        communication_budgets
    )


# --------------------------------------------------
# 13. Execute the experiment
# --------------------------------------------------

if __name__ == "__main__":

    (
        results,
        statistics,
        communication_budgets
    ) = main(
        num_runs=3,
        T=100,
        train_size=6000,
        test_size=2000,
        eval_every=50,
        long_threshold=400,
        show_ci=True,
        device="cpu"
    )


"""Well-conditioned linear regression under Pac-Man attacks.

Monte Carlo comparison of DIL, CIL, and DuC.
"""

import random

import numpy as np
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from duc import (
    create_graph,
    transition_matrix,
    make_well_conditioned_data,
    simulation
)


def set_seed(seed):
    """Initialize random number generators."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_data(n, d, seed):
    """Generate well-conditioned linear regression data."""

    np.random.seed(seed)

    return make_well_conditioned_data(
        n=n,
        d=d,
        e=0.1
    )


def compute_statistics(values):
    """Compute Monte Carlo statistics."""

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

        std = np.zeros_like(mean)
        sem = np.zeros_like(mean)
        ci = np.zeros_like(mean)

    return {
        "mean": mean,
        "std": std,
        "sem": sem,
        "lower": mean - ci,
        "upper": mean + ci
    }


def align_mse_by_communication(result, budgets):
    """Align MSE to a common communication-budget grid.

    Use the last recorded MSE whose communication cost
    does not exceed the specified budget.

    For budgets beyond the final communication cost,
    retain the final recorded MSE.
    """

    communication = result[
        "cumulative_communication"
    ][result["evaluation_steps"]]

    mse = result["mean_mse_t"]

    indices = np.searchsorted(
        communication,
        budgets,
        side="right"
    ) - 1

    indices = np.clip(
        indices,
        0,
        len(mse) - 1
    )

    return mse[indices]


def plot_statistics(
    ax,
    x,
    statistics,
    label,
    style,
    show_ci=True
):
    """Plot Monte Carlo means and confidence intervals."""

    ax.plot(
        x,
        statistics["mean"],
        label=label,
        **style
    )

    if show_ci:

        ax.fill_between(
            x,
            np.maximum(
                statistics["lower"], 0
            ),
            statistics["upper"],
            color=style["color"],
            alpha=0.12,
            linewidth=0
        )


def run_experiment(
    data_generator,
    experiment_title,
    num_runs=10,
    T=100,
    show_ci=True
):
    """Run Monte Carlo experiments for linear regression.

    The experimental framework supports both
    well-conditioned and ill-conditioned datasets.
    """

    # --------------------------------------------------
    # 1. Monte Carlo settings
    # --------------------------------------------------

    base_environment_seed = 42

    base_algorithm_seed = 1000000

    algorithms = ["DIL", "CIL", "DuC"]

    algorithm_seed_offsets = {
        "DIL": 0,
        "CIL": 1,
        "DuC": 2
    }

    if num_runs < 1:

        raise ValueError(
            "num_runs must be positive."
        )

    # --------------------------------------------------
    # 2. Experimental settings
    # --------------------------------------------------

    N = 20

    n = 1000

    d = 10

    Z0 = 5

    learning_rate = 0.001

    batch_size = 10

    num_mal = 1

    zeta = 1.0

    mal_action = "eat"

    mal_init_t = 0

    # --------------------------------------------------
    # 3. Population regulation parameters
    # --------------------------------------------------

    alg_params = {
        "Z0": Z0,
        "A": 10,
        "q": 1.0,
        "A2": 40,
        "q2": 1.0,
        "alg_init_t": 0,
        "exec_nodes": "all"
    }

    # --------------------------------------------------
    # 4. Allocate Monte Carlo results
    # --------------------------------------------------

    results = {
        algorithm: []
        for algorithm in algorithms
    }

    condition_numbers = []

    print("=" * 60)
    print(experiment_title)
    print("=" * 60)

    print("Runs per algorithm:", num_runs)

    print(
        "Total simulations:",
        num_runs * len(algorithms)
    )

    print("Time horizon:", T)

    print("Number of nodes:", N)

    print("Number of data samples:", n)

    print("Model dimension:", d)

    print("Initial walker population:", Z0)

    print("Number of malicious nodes:", num_mal)

    print("=" * 60)

    # --------------------------------------------------
    # 5. Monte Carlo simulations
    # --------------------------------------------------

    for run in tqdm(
        range(num_runs),
        desc="Monte Carlo runs"
    ):

        # Each run has a different environment.
        environment_seed = (
            base_environment_seed + run
        )

        set_seed(environment_seed)

        # ----------------------------------------------
        # 5.1 Generate the shared dataset
        # ----------------------------------------------

        dataset, x0 = data_generator(
            n=n,
            d=d,
            seed=environment_seed
        )

        global_dataloader = DataLoader(
            dataset,
            batch_size=100,
            shuffle=False
        )

        X, y = dataset.tensors

        H = X.T @ X / n

        condition_number = np.linalg.cond(
            H.numpy()
        )

        condition_numbers.append(
            condition_number
        )

        # ----------------------------------------------
        # 5.2 Construct the shared network
        # ----------------------------------------------

        G = create_graph(
            "complete",
            {"n": N}
        )

        P = transition_matrix(G)

        # ----------------------------------------------
        # 5.3 Initialize the shared model
        # ----------------------------------------------

        initial_model = torch.zeros(
            d,
            dtype=torch.float64,
            requires_grad=True
        )

        reference_environment = None

        # ----------------------------------------------
        # 5.4 Run DIL, CIL, and DuC
        # ----------------------------------------------

        for algorithm in algorithms:

            algorithm_seed = (
                base_algorithm_seed
                + 3 * run
                + algorithm_seed_offsets[algorithm]
            )

            current_params = {
                **alg_params,
                "alg_name": algorithm
            }

            result = simulation(
                T=T,
                optim=torch.optim.SGD,
                optim_params={
                    "lr": learning_rate
                },
                loss_func=torch.nn.MSELoss(),
                G=G,
                P=P,
                alg_params=current_params,
                initial_model=initial_model,
                dataset=dataset,
                global_dataloader=global_dataloader,
                task="regression",
                batch_size=batch_size,
                num_mal=num_mal,
                zeta=zeta,
                mal_action=mal_action,
                mal_init_t=mal_init_t,
                staleness_type="node",
                eval_every=1,
                seed=environment_seed,
                algorithm_seed=algorithm_seed,
                progress=False
            )

            # ------------------------------------------
            # 5.5 Verify shared experimental environment
            # ------------------------------------------

            current_environment = {
                "mal_nodes": tuple(
                    result["mal_nodes"]
                ),

                "starting_node": result[
                    "starting_node"
                ],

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
            # 5.6 Validate simulation outputs
            # ------------------------------------------

            assert len(
                result["Zt"]
            ) == T + 1

            assert len(
                result["staleness_system_t"]
            ) == T + 1

            assert len(
                result["mean_mse_t"]
            ) == T + 1

            assert result["Zt"][0] == Z0

            assert np.all(
                result["Zt"] >= 0
            )

            assert np.isfinite(
                result["mean_mse_t"]
            ).all()

            assert (
                result["cumulative_communication"][-1]
                == result["Zt"][1:].sum()
            )

            # ------------------------------------------
            # 5.7 Store numerical results
            # ------------------------------------------

            run_result = {
                "run": run + 1,

                "environment_seed":
                    environment_seed,

                "algorithm_seed":
                    algorithm_seed,

                "mal_nodes":
                    result["mal_nodes"],

                "starting_node":
                    result["starting_node"],

                "condition_number":
                    condition_number,

                "Zt":
                    result["Zt"].copy(),

                "staleness_system_t":
                    result["staleness_system_t"].copy(),

                "mean_mse_t":
                    result["mean_mse_t"].copy(),

                "cumulative_communication":
                    result["cumulative_communication"].copy(),

                "evaluation_steps":
                    result["evaluation_steps"].copy()
            }

            results[algorithm].append(
                run_result
            )

            del result

    # --------------------------------------------------
    # 6. Compute Monte Carlo statistics
    # --------------------------------------------------

    statistics = {}

    for algorithm in algorithms:

        algorithm_results = results[algorithm]

        population = np.stack([
            result["Zt"]
            for result in algorithm_results
        ])

        staleness = np.stack([
            result["staleness_system_t"]
            for result in algorithm_results
        ])

        mse = np.stack([
            result["mean_mse_t"]
            for result in algorithm_results
        ])

        communication = np.stack([
            result["cumulative_communication"]
            for result in algorithm_results
        ])

        statistics[algorithm] = {
            "population": compute_statistics(
                population
            ),

            "staleness": compute_statistics(
                staleness
            ),

            "mse": compute_statistics(
                mse
            ),

            "communication": compute_statistics(
                communication
            )
        }

    # --------------------------------------------------
    # 7. Align MSE by communication budget
    # --------------------------------------------------

    max_communication = max(
        int(
            result["cumulative_communication"][-1]
        )
        for algorithm in algorithms
        for result in results[algorithm]
    )

    communication_budgets = np.unique(
        np.linspace(
            0,
            max_communication,
            num=200,
            dtype=int
        )
    )

    for algorithm in algorithms:

        aligned_mse = np.stack([
            align_mse_by_communication(
                result,
                communication_budgets
            )
            for result in results[algorithm]
        ])

        statistics[algorithm][
            "mse_vs_communication"
        ] = compute_statistics(
            aligned_mse
        )

    # --------------------------------------------------
    # 8. Report Monte Carlo results
    # --------------------------------------------------

    print("\n" + "=" * 60)

    print("Monte Carlo Results")

    print("=" * 60)

    print(
        "Average condition number:",
        np.mean(condition_numbers)
    )

    print(
        "Condition number range:",
        min(condition_numbers),
        max(condition_numbers)
    )

    for algorithm in algorithms:

        stat = statistics[algorithm]

        population = np.stack([
            result["Zt"]
            for result in results[algorithm]
        ])

        extinction_probability = np.mean(
            np.any(population == 0, axis=1)
        )

        final_extinction_probability = np.mean(
            population[:, -1] == 0
        )

        print(f"\n{algorithm}")

        print("-" * 50)

        print(
            "Number of runs:",
            len(results[algorithm])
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
            "Mean initial MSE:",
            stat["mse"]["mean"][0]
        )

        print(
            "Mean final recorded MSE:",
            stat["mse"]["mean"][-1]
        )

        print(
            "Mean final MSE standard error:",
            stat["mse"]["sem"][-1]
        )

        print(
            "Mean total communication:",
            stat["communication"]["mean"][-1]
        )

        print(
            "Probability of reaching extinction:",
            extinction_probability
        )

        print(
            "Final extinction probability:",
            final_extinction_probability
        )

        final_costs = np.array([
            result["cumulative_communication"][-1]
            for result in results[algorithm]
        ])

        print(
            "Fraction reaching maximum plotted budget:",
            np.mean(
                final_costs >= max_communication
            )
        )

    # --------------------------------------------------
    # 9. Plotting styles
    # --------------------------------------------------

    plot_styles = {
        "DIL": {
            "color": "tab:blue",
            "linestyle": "--",
            "linewidth": 1.8,
            "zorder": 3
        },

        "CIL": {
            "color": "tab:orange",
            "linestyle": ":",
            "linewidth": 2.0,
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
    # 10. Visualize Monte Carlo results
    # --------------------------------------------------

    time_steps = np.arange(T + 1)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(12, 8)
    )

    for algorithm in algorithms:

        stat = statistics[algorithm]

        style = plot_styles[algorithm]

        display_ci = (
            show_ci and num_runs > 1
        )

        # Walker population.
        plot_statistics(
            axes[0, 0],
            time_steps,
            stat["population"],
            algorithm,
            style,
            show_ci=display_ci
        )

        # System staleness.
        plot_statistics(
            axes[0, 1],
            time_steps,
            stat["staleness"],
            algorithm,
            style,
            show_ci=display_ci
        )

        # MSE versus time.
        plot_statistics(
            axes[1, 0],
            time_steps,
            stat["mse"],
            algorithm,
            style,
            show_ci=display_ci
        )

        # MSE versus communication budget.
        plot_statistics(
            axes[1, 1],
            communication_budgets,
            stat["mse_vs_communication"],
            algorithm,
            style,
            show_ci=display_ci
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
        "Mean squared error"
    )

    axes[1, 1].set_xlabel(
        "Communication budget"
    )

    axes[1, 1].set_ylabel(
        "Mean squared error"
    )

    for ax in axes.flat:

        ax.legend()

        ax.grid(alpha=0.3)

        ax.set_ylim(bottom=0)

    fig.suptitle(
        f"{experiment_title}\n"
        f"({num_runs} Monte Carlo Runs)"
    )

    plt.tight_layout()

    plt.show()

    return (
        results,
        statistics,
        communication_budgets
    )


def main(
    num_runs=10,
    T=100,
    show_ci=True
):
    """Run the well-conditioned regression experiment."""

    return run_experiment(
        data_generator=generate_data,
        experiment_title=(
            "Well-conditioned Linear Regression"
        ),
        num_runs=num_runs,
        T=T,
        show_ci=show_ci
    )


if __name__ == "__main__":

    (
        results,
        statistics,
        communication_budgets
    ) = main(
        num_runs=10,
        T=100,
        show_ci=True
    )

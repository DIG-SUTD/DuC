
"""Ill-conditioned linear regression under Pac-Man attacks.

Monte Carlo comparison of DIL, CIL, and DuC.
"""

from duc import make_ill_conditioned_data

if __package__:
    from .well_conditioned import run_experiment
else:
    from well_conditioned import run_experiment


def main(
    num_runs=10,
    T=100,
    cond_num=30,
    show_ci=True
):
    """Run the ill-conditioned regression experiment.

    Parameters
    ----------
    num_runs : int
        Number of Monte Carlo runs per algorithm.

    T : int
        Number of time steps per run.

    cond_num : float
        Desired condition number of the regression
        problem.

    show_ci : bool
        Whether to display approximate 95% confidence
        intervals.
    """

    def generate_data(n, d, seed):
        """Generate ill-conditioned regression data."""

        return make_ill_conditioned_data(
            n=n,
            d=d,
            e=0.1,
            cond_num=cond_num,
            seed=seed
        )

    return run_experiment(
        data_generator=generate_data,

        experiment_title=(
            "Ill-conditioned Linear Regression "
            f"(Condition Number = {cond_num})"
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
        cond_num=30,
        show_ci=True
    )

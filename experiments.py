"""Generate the convergence figures for one experiment or for all six pairs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from uot import GPCO, Gaussian_measures, plot_dual_traj, plot_primal_traj, plot_slope_primal


def run(dataset, penalty, output):
    np.random.seed(42)
    if dataset == "gaussian":
        mu, nu, C = Gaussian_measures(50, 50, balanced=False, plot=False)
    else:
        dim = 2 if dataset == "2d" else 3
        mu, nu, C, _, _ = GPCO(50, 50, dim, balanced=False, norm_cost_matrix=True, plot=False)

    taus = [0.1, 1, 10]
    eps = np.logspace(-9, -2, 500)[::-1]
    args = (mu, nu, C, taus, eps, penalty)
    fig_p, _, primal = plot_primal_traj(*args, n_fit=50, return_info=True)
    fig_s, _ = plot_slope_primal(*args, primal_results=primal)
    fig_d, _, dual = plot_dual_traj(*args, primal_results=primal, n_fit=50, return_info=True)
    output.mkdir(exist_ok=True, parents=True)
    for name, fig in [("primal", fig_p), ("slope", fig_s), ("dual", fig_d)]:
        fig.savefig(output / f"{dataset}_{penalty}_{name}.png", dpi=160)
        plt.close(fig)
    for tau in taus:
        print(
            f"{dataset} {penalty} tau={tau:g}  "
            f"primal slope={primal[tau]['slope']:.8f}  "
            f"dual slope={dual[tau]['slope']:.8f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["gaussian", "2d", "3d"], default="gaussian")
    parser.add_argument("--penalty", choices=["KL", "SN"], default="KL")
    parser.add_argument("--all", action="store_true", help="Run all datasets and penalties.")
    parser.add_argument("--output", type=Path, default=Path("figures"))
    options = parser.parse_args()
    if options.all:
        for dataset in ("gaussian", "2d", "3d"):
            for penalty in ("KL", "SN"):
                run(dataset, penalty, options.output)
    else:
        run(options.dataset, options.penalty, options.output)

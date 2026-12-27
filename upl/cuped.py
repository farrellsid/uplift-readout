"""CUPED variance reduction (plan E3), on simulated pre-period data only: Criteo has no
timestamp, so there is no real pre-period covariate to build CUPED from (plan §6, "Other
constants"). Pure simulation, no data access and no gate call.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from upl import experiments

SEED = 20261222
N = 200_000
STATED_RHO = 0.5
CHART_PATH = Path("results/cuped_var_reduction.png")


def simulate_var_reduction(rho: float, n: int, seed: int) -> float:
    """Simulate a standard-normal pre-period covariate X and post-period outcome Y with
    population correlation `rho`, apply the CUPED adjustment Y' = Y - theta*(X - mean(X)) with
    theta = Cov(X, Y) / Var(X), and return the empirical fractional variance reduction
    1 - Var(Y') / Var(Y). Theory: this equals rho^2 exactly in the population.
    """
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    eps = rng.standard_normal(n)
    y = rho * x + np.sqrt(1.0 - rho ** 2) * eps

    theta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    y_adj = y - theta * (x - x.mean())
    return float(1.0 - np.var(y_adj, ddof=1) / np.var(y, ddof=1))


def _plot_curve(path: Path, seed: int, n: int) -> None:
    rhos = np.round(np.arange(0.0, 0.95, 0.1), 2)
    measured = [simulate_var_reduction(float(r), n, seed + i) for i, r in enumerate(rhos)]
    theory = rhos ** 2

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(rhos, theory * 100, label="theory: rho^2", linewidth=2)
    ax.scatter(rhos, np.array(measured) * 100, color="C1", zorder=3, label=f"simulated (n={n:,})")
    ax.axvline(STATED_RHO, color="grey", linestyle="--", linewidth=1, label=f"stated rho={STATED_RHO}")
    ax.set_xlabel("pre/post correlation (rho)")
    ax.set_ylabel("variance reduction (%)")
    ax.set_title("CUPED variance reduction vs pre/post correlation (simulated)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run() -> dict:
    var_reduction = simulate_var_reduction(STATED_RHO, N, SEED)
    _plot_curve(CHART_PATH, SEED + 100, N)

    experiments.log_run("cuped:sim", "cuped_var_reduction", var_reduction, "baseline",
                         notes=f"simulated pre/post correlation rho={STATED_RHO}, n={N}")

    return {"rho": STATED_RHO, "n": N, "cuped_var_reduction": var_reduction}


def main(argv) -> int:
    if len(argv) != 0:
        print("usage: python -m upl.cuped")
        return 2
    result = run()
    print(f"wrote {CHART_PATH}")
    for k, v in result.items():
        print(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

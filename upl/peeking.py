"""Peeking inflation (plan E1): false-positive rate of checking at K interim looks, naive
(fixed z=1.96 at every look) vs an O'Brien-Fleming boundary, both as an abstract Gaussian
process and as a binary simulation at Criteo's real design (85/15 split, ~4.7% overall visit
rate, the real test-half n). No data access beyond already-logged design facts (treat_share,
visit rates, n_test_rows): this module never reads a row of Criteo, so it needs no gate call.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from upl import design, experiments

SEED = 20261222
K = 10
N_SIMS = 100_000
CHART_PATH = Path("results/peeking_fpr_curve.png")


def _binary_peeking_fpr(k: int, n_total: float, treat_share: float, p: float,
                         n_sims: int, seed: int, bounds=None) -> float:
    """Binary analogue of `design.peeking_fpr`: simulate the two-proportion z statistic at k
    equally spaced interim looks, under the null that both arms share rate `p`, at a fixed
    allocation `treat_share` and a final total n of `n_total`.
    """
    n1_total = n_total * treat_share
    n2_total = n_total * (1.0 - treat_share)
    looks_n1 = np.diff(np.round(np.linspace(0.0, n1_total, k + 1))).astype(np.int64)
    looks_n2 = np.diff(np.round(np.linspace(0.0, n2_total, k + 1))).astype(np.int64)

    rng = np.random.default_rng(seed)
    x1 = rng.binomial(looks_n1[np.newaxis, :], p, size=(n_sims, k))
    x2 = rng.binomial(looks_n2[np.newaxis, :], p, size=(n_sims, k))
    cum_n1 = np.cumsum(looks_n1)
    cum_n2 = np.cumsum(looks_n2)
    cum1 = np.cumsum(x1, axis=1)
    cum2 = np.cumsum(x2, axis=1)

    phat1 = cum1 / cum_n1[np.newaxis, :]
    phat2 = cum2 / cum_n2[np.newaxis, :]
    pooled = (cum1 + cum2) / (cum_n1 + cum_n2)[np.newaxis, :]
    se = np.sqrt(pooled * (1.0 - pooled) * (1.0 / cum_n1 + 1.0 / cum_n2)[np.newaxis, :])
    z = (phat1 - phat2) / se

    if bounds is None:
        bounds = np.full(k, 1.959963984540054)
    bounds = np.asarray(bounds, dtype=float)
    crossed = np.any(np.abs(z) > bounds[np.newaxis, :], axis=1)
    return float(crossed.mean())


def _plot_curve(path: Path, k_max: int, seed: int, n_sims: int) -> None:
    ks = np.arange(1, k_max + 1)
    naive = [design.peeking_fpr(int(k), n_sims=n_sims, seed=seed) for k in ks]
    obf = [design.peeking_fpr(int(k), n_sims=n_sims, seed=seed + 1, bounds=design.obf_bounds(int(k)))
           for k in ks]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ks, np.array(naive) * 100, marker="o", label="naive (fixed z=1.96 each look)")
    ax.plot(ks, np.array(obf) * 100, marker="o", label="O'Brien-Fleming boundary")
    ax.axhline(5.0, color="grey", linestyle="--", linewidth=1, label="nominal 5%")
    ax.set_xlabel("number of equally spaced looks (K)")
    ax.set_ylabel("false-positive rate (%)")
    ax.set_title("Peeking inflation under the null, naive vs O'Brien-Fleming")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run() -> dict:
    treat_share = experiments.latest_value("treat_share", "profile:criteo")
    visit_rate_t = experiments.latest_value("visit_rate_t", "profile:criteo")
    visit_rate_c = experiments.latest_value("visit_rate_c", "profile:criteo")
    n_test_rows = experiments.latest_value("n_test_rows", "split:criteo")
    overall_visit_rate = treat_share * visit_rate_t + (1.0 - treat_share) * visit_rate_c

    bounds = design.obf_bounds(K)

    fpr_naive = design.peeking_fpr(K, n_sims=N_SIMS, seed=SEED)
    fpr_obf = design.peeking_fpr(K, n_sims=N_SIMS, seed=SEED + 1, bounds=bounds)

    fpr_naive_criteo = _binary_peeking_fpr(
        K, n_test_rows, treat_share, overall_visit_rate, N_SIMS, SEED + 2)
    fpr_obf_criteo = _binary_peeking_fpr(
        K, n_test_rows, treat_share, overall_visit_rate, N_SIMS, SEED + 3, bounds=bounds)

    _plot_curve(CHART_PATH, K, SEED + 10, N_SIMS)

    experiments.log_run("peeking:criteo", "peeking_fpr_naive_k10", fpr_naive, "baseline")
    experiments.log_run("peeking:criteo", "peeking_fpr_obf_k10", fpr_obf, "baseline")
    experiments.log_run("peeking:criteo", "peeking_fpr_naive_k10_criteo", fpr_naive_criteo, "baseline")
    experiments.log_run("peeking:criteo", "peeking_fpr_obf_k10_criteo", fpr_obf_criteo, "baseline")

    return {
        "treat_share": treat_share,
        "overall_visit_rate": overall_visit_rate,
        "n_test_rows": n_test_rows,
        "obf_bounds_k10": bounds.tolist(),
        "peeking_fpr_naive_k10": fpr_naive,
        "peeking_fpr_obf_k10": fpr_obf,
        "peeking_fpr_naive_k10_criteo": fpr_naive_criteo,
        "peeking_fpr_obf_k10_criteo": fpr_obf_criteo,
    }


def main(argv) -> int:
    if len(argv) != 0:
        print("usage: python -m upl.peeking")
        return 2
    result = run()
    print(f"wrote {CHART_PATH}")
    for k, v in result.items():
        print(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

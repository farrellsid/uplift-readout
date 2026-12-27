"""Design-cost primitives (plan E1/E3/E4): 85/15 split inflation, MDE, peeking inflation and
O'Brien-Fleming boundaries. Interface fixed by tests/acceptance/test_design.py.

Pure functions, no data access and no gate call: everything here is a property of a trial's
*design* (allocation ratio, number of looks, arm sizes), never of an outcome, so nothing in
this module needs the pre-registration gate. upl.peeking / upl.costs / upl.cuped apply these
functions to Criteo's observed design and to simulated data.
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _stats

# Internal Monte Carlo calibration for obf_bounds: fixed seed and a large sample so the
# returned boundary is deterministic and precise, independent of any caller-supplied seed.
_OBF_CALIB_SEED = 20261222
_OBF_CALIB_SIMS = 200_000


def split_inflation(treat_share: float) -> float:
    """Sample-size inflation factor from a 50/50 allocation to `treat_share`/`1-treat_share`.

    For a two-sample comparison with fixed total n, Var(difference) per unit of n scales as
    1 / (p * (1 - p)), which is minimised at p = 0.5 (value 0.25). The inflation factor needed
    to hold the same MDE at an unequal split is therefore 0.25 / (p * (1 - p)).
    """
    p = float(treat_share)
    return 0.25 / (p * (1.0 - p))


def mde(n1: float, n2: float, p: float, alpha: float = 0.05, power: float = 0.80) -> float:
    """Minimum detectable difference in two proportions (normal approximation to the
    two-sample z-test), for arm sizes n1, n2 and a common proportion `p` used for both arms'
    variance term (the standard pooled-variance-under-H0 convention).
    """
    z_alpha2 = float(_stats.norm.ppf(1.0 - alpha / 2.0))
    z_beta = float(_stats.norm.ppf(power))
    return float((z_alpha2 + z_beta) * np.sqrt(p * (1.0 - p) * (1.0 / n1 + 1.0 / n2)))


def _simulate_null_z(k: int, n_sims: int, seed: int) -> np.ndarray:
    """(n_sims, k) matrix of standardized Z statistics at k equally spaced information times
    t_j = j/k under the null, with the canonical group-sequential correlation structure
    corr(Z_i, Z_j) = sqrt(min(t_i, t_j) / max(t_i, t_j)) that a cumulative-sample test statistic
    has. Built as a standard Brownian motion W(t) (independent increments over [t_{j-1}, t_j])
    divided by sqrt(t_j); this gives exactly that correlation structure by construction.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(1, k + 1) / k
    dt = np.diff(np.concatenate(([0.0], t)))
    increments = rng.standard_normal((n_sims, k)) * np.sqrt(dt)
    w = np.cumsum(increments, axis=1)
    return w / np.sqrt(t)


def peeking_fpr(k: int, n_sims: int = 20000, seed: int = 0, bounds=None) -> float:
    """Monte Carlo false-positive rate of checking a two-sided z-test at k equally spaced
    interim looks under the null (no true effect).

    `bounds` is a length-k array of per-look critical values; it defaults to a fixed 1.96 at
    every look, i.e. naive repeated significance testing with no correction. Pass
    `obf_bounds(k)` for an O'Brien-Fleming boundary that controls the family-wise rate.
    """
    z = _simulate_null_z(k, n_sims, seed)
    if bounds is None:
        bounds = np.full(k, 1.959963984540054)
    bounds = np.asarray(bounds, dtype=float)
    crossed = np.any(np.abs(z) > bounds[np.newaxis, :], axis=1)
    return float(crossed.mean())


def obf_bounds(k: int, alpha: float = 0.05) -> np.ndarray:
    """O'Brien-Fleming boundary (Z-scale), length k, for k equally spaced looks.

    Uses the classic O'Brien-Fleming shape b_j = C * sqrt(k / j) (conservative at early looks,
    converging to close to the fixed-sample critical value at the final look) and finds C by
    bisection against a fixed, high-precision Monte Carlo estimate of the family-wise two-sided
    type-I error, so that error equals `alpha`. This is a Monte Carlo calibration rather than
    the exact recursive alpha-spending integral (no group-sequential-design package is an
    approved dependency). At the precision used here the two agree closely enough for this purpose.
    """
    z = _simulate_null_z(k, _OBF_CALIB_SIMS, _OBF_CALIB_SEED)
    shape = np.sqrt(k / np.arange(1, k + 1))

    def fpr_for(c: float) -> float:
        b = c * shape
        return float(np.any(np.abs(z) > b[np.newaxis, :], axis=1).mean())

    lo, hi = 0.5, 6.0
    for _ in range(50):
        mid = (lo + hi) / 2.0
        if fpr_for(mid) > alpha:
            lo = mid
        else:
            hi = mid
    c = (lo + hi) / 2.0
    return c * shape

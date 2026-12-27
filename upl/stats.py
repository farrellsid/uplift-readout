"""Holm correction, a two-sided z p-value, and TOST equivalence (plan §2 and P10).

z_pvalue and tost both take a standard error produced by upl.boot (cluster_bootstrap /
boot_se), not an analytic one, matching the plan's "two-sided z-tests using the bootstrap
standard error".
"""
from __future__ import annotations

import numpy as np
from scipy import stats as _stats

_Z90 = float(_stats.norm.ppf(0.95))  # one-sided 5% / two-sided-equivalent 90% CI, per TOST convention


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values, in the input's original order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    sorted_p = p[order]

    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for i in range(m):
        running_max = max(running_max, (m - i) * sorted_p[i])
        adjusted[i] = min(running_max, 1.0)

    out = np.empty(m, dtype=float)
    out[order] = adjusted
    return out


def z_pvalue(estimate: float, se: float) -> float:
    """Two-sided p-value for estimate/se against a standard normal null."""
    z = estimate / se
    return float(2.0 * _stats.norm.sf(abs(z)))


def normal_ci(estimate: float, se: float, level: float = 0.95):
    """(lo, hi) normal-approximation interval from a bootstrap standard error.

    Matches the convention the plan fixes for the tests themselves ("two-sided z-tests using
    the bootstrap standard error"), so an interval and its p-value can never disagree about
    whether zero is inside. `level=0.90` reproduces the interval `tost` decides on.
    """
    z = float(_stats.norm.ppf(0.5 + level / 2.0))
    return float(estimate - z * se), float(estimate + z * se)


def tost(diff: float, se: float, margin: float) -> bool:
    """Two one-sided tests: True if the 90% CI for `diff` lies entirely within (-margin, margin)."""
    lo = diff - _Z90 * se
    hi = diff + _Z90 * se
    return bool(lo >= -margin and hi <= margin)

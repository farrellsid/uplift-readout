"""TOC, RATE (AUTOC/Qini) and uplift@k (plan §2, "Metric: RATE-Qini on AIPW scores").

Units are ranked by a priority score (the ranker's predicted uplift); `toc` and `rate` are
evaluated against per-row AIPW scores (see upl.aipw), not raw outcomes, so they are valid for
any comparison in the pre-registered family (P1-P9).

Ties in priority are broken by original array position (stable sort keeps earlier rows first),
matching how grf's rank_average_treatment_effect handles ties, and making toc/rate deterministic
given an input order.
"""
from __future__ import annotations

import numpy as np


def _sorted_scores(priority, scores) -> np.ndarray:
    priority = np.asarray(priority)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-priority, kind="stable")
    return scores[order]


def toc(priority, scores) -> np.ndarray:
    """Targeting Operator Characteristic: for k = 1..n, mean(top-k by priority) - overall mean."""
    scores = np.asarray(scores, dtype=float)
    sorted_scores = _sorted_scores(priority, scores)
    n = len(sorted_scores)
    k = np.arange(1, n + 1)
    topk_mean = np.cumsum(sorted_scores) / k
    return topk_mean - scores.mean()


def rate(priority, scores, method: str = "qini") -> float:
    """RATE: a scalar summary of the TOC curve.

    "autoc" is the plain average of TOC(k) over k = 1..n (equal weight per rank).
    "qini" weights TOC(k) by k/n, matching the Qini curve's area-under-curve convention
    (weights targeting a larger fraction of the population more heavily).
    """
    t = toc(priority, scores)
    n = len(t)
    if method == "autoc":
        return float(t.mean())
    if method == "qini":
        weights = np.arange(1, n + 1) / n
        return float((weights * t).mean())
    raise ValueError(f"unknown rate method: {method!r}")


def uplift_at(priority, scores, frac: float) -> float:
    """Mean score within the top `frac` fraction of units ranked by priority (not baseline-adjusted)."""
    sorted_scores = _sorted_scores(priority, scores)
    n = len(sorted_scores)
    k = int(round(frac * n))
    k = max(1, min(n, k))
    return float(sorted_scores[:k].mean())

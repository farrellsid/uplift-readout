"""Cluster bootstrap over the feature-hash grouping (plan §2, "Uncertainty").

Two equivalent paths:
  - `cluster_bootstrap` + `boot_se`: materialises a row-index array per resample. Simple and
    exact, but ~7M test-half rows x B=500 resamples would not fit in memory alongside the
    other projects sharing this laptop.
  - `boot_weights` + `weighted_rate`: yields a per-row integer weight (cluster draw count)
    instead of an index array, and recomputes RATE from one fixed sort order per ranker plus
    those weights. `boot_weights` and `cluster_bootstrap` consume their shared seeded
    `default_rng` identically (same `rng.integers(0, m, size=m)` call per resample), so for a
    given seed the two paths draw the exact same cluster counts (see
    tests/unit/test_boot_weighted.py for the equivalence check on small data).
"""
from __future__ import annotations

from typing import Callable, Iterable, Iterator

import numpy as np


def _cluster_lookup(cluster_ids):
    cluster_ids = np.asarray(cluster_ids)
    _, inverse = np.unique(cluster_ids, return_inverse=True)
    m = int(inverse.max()) + 1 if len(inverse) else 0
    return inverse, m


def cluster_bootstrap(cluster_ids, B: int, seed: int) -> list[np.ndarray]:
    """B resamples of whole clusters, drawn with replacement. Returns a list of row-index arrays."""
    inverse, m = _cluster_lookup(cluster_ids)
    n = len(inverse)
    rng = np.random.default_rng(seed)

    out = []
    for _ in range(B):
        draws = rng.integers(0, m, size=m)
        counts = np.bincount(draws, minlength=m)
        idx = np.repeat(np.arange(n), counts[inverse])
        out.append(idx)
    return out


def boot_se(statistic: Callable, resamples: Iterable[np.ndarray], *arrays):
    """SE (and the raw bootstrap estimates) of `statistic(*arrays)` over index-array resamples."""
    estimates = []
    for idx in resamples:
        args = [np.asarray(a)[idx] for a in arrays]
        estimates.append(statistic(*args))
    estimates = np.asarray(estimates, dtype=float)
    return float(estimates.std(ddof=1)), estimates


def boot_weights(cluster_ids, B: int, seed: int) -> Iterator[np.ndarray]:
    """Yield B per-row weight arrays (cluster draw counts), one per resample.

    Uses the same seeded generator and the same `rng.integers(0, m, size=m)` call per
    resample as `cluster_bootstrap`, so for the same seed the two paths agree exactly.
    """
    inverse, m = _cluster_lookup(cluster_ids)
    rng = np.random.default_rng(seed)

    for _ in range(B):
        draws = rng.integers(0, m, size=m)
        counts = np.bincount(draws, minlength=m)
        yield counts[inverse].astype(np.float64)


def _ranked(order, scores, weights):
    """`scores` and `weights` in rank order. `order=None` means they already are.

    Gathering 7M float64s through a random permutation is cache-hostile and costs about as
    much as the rest of a `weighted_rate` call, so a caller running B resamples over one
    fixed order (the C1 bootstrap) pre-sorts the scores once and passes `order=None`.
    """
    scores = np.asarray(scores, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if order is None:
        return scores, weights
    order = np.asarray(order)
    return scores[order], weights[order]


def weighted_rate(order, scores, weights, weight: str = "qini") -> float:
    """RATE computed from a fixed sort `order` (e.g. np.argsort(-priority, kind="stable"))
    plus a per-row bootstrap `weight` (as from `boot_weights`), without materialising the
    expanded (repeated-row) array that `cluster_bootstrap` + `rate.rate` would build.

    `order=None` means `scores` and `weights` are already in rank order.

    Exactly equals `rate.rate` applied to the expanded array for the same weights (proven for
    small data in tests/unit/test_boot_weighted.py): each weight-w_i row stands in for w_i
    consecutive identical-score positions in the expanded ranking, and summing their
    contribution in closed form (looped only over 1..max(weight), not over n or N) reproduces
    the same cumulative-mean curve that `rate.toc` evaluates position-by-position.
    """
    s_o, w_o = _ranked(order, scores, weights)
    n = len(s_o)
    if n == 0:
        raise ValueError("weighted_rate: empty input")

    cum_w = np.cumsum(w_o)
    cum_sw = np.cumsum(w_o * s_o)
    w_excl = cum_w - w_o
    sw_excl = cum_sw - w_o * s_o

    total_w = float(cum_w[-1])
    total_sw = float(cum_sw[-1])
    if total_w <= 0:
        raise ValueError("weighted_rate: total weight is zero (no cluster drawn)")
    global_mean = total_sw / total_w

    max_w = int(w_o.max())
    sum_m = 0.0
    sum_pm = 0.0
    for k in range(1, max_w + 1):
        mask = w_o >= k
        p_k = w_excl[mask] + k
        m_k = (sw_excl[mask] + k * s_o[mask]) / p_k
        sum_m += float(m_k.sum())
        sum_pm += float((p_k * m_k).sum())

    if weight == "autoc":
        return sum_m / total_w - global_mean
    if weight == "qini":
        return sum_pm / total_w ** 2 - global_mean * (total_w + 1) / (2 * total_w)
    raise ValueError(f"unknown weight method: {weight!r}")


def weighted_uplift_at(order, scores, weights, fracs) -> np.ndarray:
    """uplift@k for each fraction in `fracs`, from a fixed sort `order` plus bootstrap `weights`.

    The companion of `weighted_rate` for `rate.uplift_at`: the mean score inside the top
    `frac` of the resampled population, without materialising the expanded (repeated-row)
    array. In the expanded ranking a row of weight w occupies w consecutive positions, so the
    top k = round(frac * total_weight) positions are the rows whose cumulative weight is below
    k plus a fractional part of the one row that straddles the boundary. Exactly equals
    `rate.uplift_at` on the expanded array (tests/unit/test_c1_eval.py).

    All fractions share one pair of cumulative sums, which is why this takes a tuple rather
    than one frac at a time: the bootstrap calls it B times over millions of rows.
    `order=None` means `scores` and `weights` are already in rank order.
    """
    s_o, w_o = _ranked(order, scores, weights)
    if len(s_o) == 0:
        raise ValueError("weighted_uplift_at: empty input")

    cum_w = np.cumsum(w_o)
    cum_sw = np.cumsum(w_o * s_o)
    total_w = float(cum_w[-1])
    if total_w <= 0:
        raise ValueError("weighted_uplift_at: total weight is zero (no cluster drawn)")

    out = np.empty(len(fracs), dtype=float)
    for i, frac in enumerate(fracs):
        k = float(min(max(1.0, round(frac * total_w)), total_w))
        # first position whose cumulative weight reaches k; its predecessor is strictly below
        # k, so the straddling row always carries positive weight.
        j = int(np.searchsorted(cum_w, k, side="left"))
        prev_w = float(cum_w[j - 1]) if j > 0 else 0.0
        prev_sw = float(cum_sw[j - 1]) if j > 0 else 0.0
        out[i] = (prev_sw + (k - prev_w) * s_o[j]) / k
    return out

"""AIPW (augmented inverse-propensity-weighted) scores (plan §2, "Fixed for every comparison").

score_i = (mu1_i - mu0_i) + t_i*(y_i - mu1_i)/e_i - (1 - t_i)*(y_i - mu0_i)/(1 - e_i)

Doubly robust: unbiased for the ATE if either the outcome models (mu0, mu1) or the propensity
(e) is correctly specified, not both. Per-row scores feed the rate/bootstrap machinery; the
"outcome" column is whichever label (visit, conversion) the comparison is run on.
"""
from __future__ import annotations

import numpy as np


def aipw_scores(y, t, mu0, mu1, e) -> np.ndarray:
    """Per-row AIPW pseudo-outcomes. Raises ValueError if any propensity is outside (0, 1)."""
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    mu0 = np.asarray(mu0, dtype=float)
    mu1 = np.asarray(mu1, dtype=float)
    e = np.asarray(e, dtype=float)

    if np.any(e <= 0) or np.any(e >= 1):
        raise ValueError("propensity e must lie strictly within (0, 1); clip before scoring")

    return (mu1 - mu0) + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)

import numpy as np
import pytest

aipw = pytest.importorskip("upl.aipw")


def test_formula_by_hand():
    s = aipw.aipw_scores([1, 0], [1, 0], [0.2, 0.3], [0.5, 0.6], [0.4, 0.4])
    assert np.allclose(s, [0.3 + (1 - 0.5) / 0.4, 0.3 - (0 - 0.3) / 0.6])


def test_unbiased_with_wrong_outcome_model_under_known_propensity():
    rng = np.random.default_rng(0)
    n = 400000
    x = rng.random(n)
    t = (rng.random(n) < 0.85).astype(int)
    tau = 0.1 * x
    y = (rng.random(n) < 0.2 + tau * t).astype(int)
    s = aipw.aipw_scores(y, t, np.zeros(n), np.zeros(n), np.full(n, 0.85))
    assert abs(s.mean() - 0.05) < 0.006


def test_rejects_extreme_propensity():
    with pytest.raises(ValueError):
        aipw.aipw_scores([1], [1], [0], [0], [1.0])

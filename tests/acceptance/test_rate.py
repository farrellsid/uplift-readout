import numpy as np
import pytest

rate = pytest.importorskip("upl.rate")


def test_toc_by_hand():
    t = rate.toc([3, 2, 1, 0], [4.0, 0.0, 0.0, 0.0])
    assert np.allclose(t, [3.0, 1.0, 1 / 3, 0.0])


def test_rate_values_by_hand():
    pr, sc = [3, 2, 1, 0], [4.0, 0.0, 0.0, 0.0]
    assert np.isclose(rate.rate(pr, sc, "autoc"), (3 + 1 + 1 / 3 + 0) / 4)
    assert np.isclose(rate.rate(pr, sc, "qini"), (0.25 * 3 + 0.5 * 1 + 0.75 / 3) / 4)


def test_random_priority_near_zero_and_oracle_positive():
    rng = np.random.default_rng(0)
    tau = rng.random(50000)
    s = tau + rng.normal(0, 1, 50000)
    assert rate.rate(tau, s, "qini") > 0.03
    assert abs(rate.rate(rng.random(50000), s, "qini")) < 0.01


def test_ties_are_stable():
    assert np.allclose(rate.toc([1, 1, 1], [3.0, 0.0, 0.0]), [2.0, 0.5, 0.0])


def test_uplift_at():
    assert rate.uplift_at([3, 2, 1, 0], [4.0, 2.0, 0.0, 0.0], 0.5) == 3.0

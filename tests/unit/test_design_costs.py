"""Unit tests for upl.design / upl.costs / upl.cuped beyond the acceptance tests
(tests/acceptance/test_design.py only exercises k=5). Checks the OBF calibration and peeking
machinery generalise to another k, and the closed-form helpers in costs/cuped.
"""
import numpy as np

from upl import costs, cuped, design


def test_obf_bounds_generalises_to_k10():
    b = design.obf_bounds(10)
    assert len(b) == 10
    assert np.all(np.diff(b) < 0), "OBF boundary must be strictly decreasing"
    assert 1.9 < b[-1] < 2.2
    fpr = design.peeking_fpr(10, n_sims=20000, seed=42, bounds=b)
    assert abs(fpr - 0.05) < 0.01


def test_obf_bounds_generalises_to_k3():
    b = design.obf_bounds(3)
    assert b[0] > b[-1]
    fpr = design.peeking_fpr(3, n_sims=20000, seed=7, bounds=b)
    assert abs(fpr - 0.05) < 0.01


def test_split_inflation_monotonic_away_from_half():
    assert design.split_inflation(0.5) < design.split_inflation(0.7) < design.split_inflation(0.9)


def test_dilution_factor_matches_inverse_square():
    assert np.isclose(costs.dilution_factor(0.036), 1.0 / 0.036 ** 2)
    # halving the exposure rate quadruples the users needed (it is an inverse-square law)
    assert np.isclose(costs.dilution_factor(0.01), 4 * costs.dilution_factor(0.02))


def test_cuped_var_reduction_matches_rho_squared():
    for rho in (0.0, 0.3, 0.7):
        measured = cuped.simulate_var_reduction(rho, n=200_000, seed=123)
        assert abs(measured - rho ** 2) < 0.01

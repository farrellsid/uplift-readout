import numpy as np
import pytest

design = pytest.importorskip("upl.design")


def test_split_inflation_85_15():
    assert np.isclose(design.split_inflation(0.85), 1.9607843, atol=1e-6)
    assert design.split_inflation(0.5) == 1.0


def test_mde_matches_formula():
    m = design.mde(10000, 10000, 0.5)
    assert np.isclose(m, (1.959964 + 0.841621) * np.sqrt(0.25 * 2 / 10000), rtol=1e-4)


def test_peeking_inflates_and_obf_controls():
    naive = design.peeking_fpr(5, n_sims=20000, seed=1)
    assert 0.12 < naive < 0.17
    b = design.obf_bounds(5)
    assert b[0] > b[-1] and 1.9 < b[-1] < 2.1
    assert abs(design.peeking_fpr(5, n_sims=20000, seed=2, bounds=b) - 0.05) < 0.008

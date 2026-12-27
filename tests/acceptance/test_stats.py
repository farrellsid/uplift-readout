import numpy as np
import pytest

stats = pytest.importorskip("upl.stats")


def test_holm_by_hand():
    assert np.allclose(stats.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_z_pvalue():
    assert np.isclose(stats.z_pvalue(1.959964, 1.0), 0.05, atol=1e-5)


def test_tost():
    assert stats.tost(0.0, 0.001, 0.005)
    assert not stats.tost(0.004, 0.002, 0.005)

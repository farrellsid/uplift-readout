import numpy as np
import pytest

split = pytest.importorskip("upl.split")


def test_no_group_straddles():
    rng = np.random.default_rng(1)
    g = rng.integers(0, 500, 20000)
    m = split.grouped_split(g, 0.5, seed=3)
    for v in np.unique(g):
        assert m[g == v].all() or (~m[g == v]).all()
    assert 0.4 < m.mean() < 0.6


def test_seed_reproducible():
    g = np.arange(1000) // 3
    assert (split.grouped_split(g, 0.5, 7) == split.grouped_split(g, 0.5, 7)).all()


def test_force_train_and_mega_clusters():
    g = np.r_[np.zeros(1500, int), np.arange(1, 1001)]
    mega = split.mega_clusters(g, 1000)
    assert mega[:1500].all() and not mega[1500:].any()
    m = split.grouped_split(g, 0.9, seed=0, force_train=mega)
    assert not m[:1500].any()

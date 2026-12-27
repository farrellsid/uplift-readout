import numpy as np
import pytest

boot = pytest.importorskip("upl.boot")


def test_resamples_whole_clusters():
    c = np.repeat(np.arange(50), 4)
    for idx in boot.cluster_bootstrap(c, 20, seed=1):
        vals, cnt = np.unique(c[idx], return_counts=True)
        assert (cnt % 4 == 0).all()
        assert len(idx) == 200


def test_reproducible():
    c = np.repeat(np.arange(30), 2)
    a = boot.cluster_bootstrap(c, 5, seed=9)
    b = boot.cluster_bootstrap(c, 5, seed=9)
    assert all((x == y).all() for x, y in zip(a, b))


def test_clustered_se_larger_than_naive_for_correlated_data():
    rng = np.random.default_rng(0)
    c = np.repeat(np.arange(200), 10)
    y = rng.normal(0, 1, 200)[c] + rng.normal(0, 0.1, 2000)
    se, _ = boot.boot_se(np.mean, boot.cluster_bootstrap(c, 300, seed=2), y)
    assert se > 2 * y.std() / np.sqrt(2000)

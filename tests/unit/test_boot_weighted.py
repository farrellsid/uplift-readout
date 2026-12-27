"""The weighted bootstrap fast path: on small data, weighted_rate(boot_weights(...)) must equal
rate.rate(...) run over the materialised index arrays from cluster_bootstrap(...), for the
same seed. The acceptance tests do not cover the fast path, so this unit test does.
"""
import numpy as np

from upl import boot, rate


def test_weighted_path_matches_index_path_same_seed():
    rng = np.random.default_rng(3)
    n_clusters, cluster_size = 25, 3
    cluster_ids = np.repeat(np.arange(n_clusters), cluster_size)
    n = len(cluster_ids)
    priority = rng.random(n)
    scores = rng.normal(0, 1, n)
    order = np.argsort(-priority, kind="stable")

    B, seed = 15, 7
    idx_resamples = boot.cluster_bootstrap(cluster_ids, B, seed=seed)
    weight_resamples = list(boot.boot_weights(cluster_ids, B, seed=seed))

    for idx, w in zip(idx_resamples, weight_resamples):
        for method in ("qini", "autoc"):
            expected = rate.rate(priority[idx], scores[idx], method)
            got = boot.weighted_rate(order, scores, w, weight=method)
            assert np.isclose(got, expected, atol=1e-9), (method, got, expected)


def test_weighted_path_matches_with_duplicate_cluster_draws():
    # Force some clusters to be drawn 2-3x within a resample by using few, large clusters,
    # so the max(weight) > 1 branch of weighted_rate's closed-form loop is exercised.
    cluster_ids = np.repeat(np.arange(4), 5)
    n = len(cluster_ids)
    priority = np.arange(n, dtype=float)[::-1]
    rng = np.random.default_rng(1)
    scores = rng.normal(0, 1, n)
    order = np.argsort(-priority, kind="stable")

    B, seed = 10, 42
    idx_resamples = boot.cluster_bootstrap(cluster_ids, B, seed=seed)
    weight_resamples = list(boot.boot_weights(cluster_ids, B, seed=seed))
    assert any(w.max() >= 2 for w in weight_resamples), "test setup should exercise duplicate draws"

    for idx, w in zip(idx_resamples, weight_resamples):
        expected = rate.rate(priority[idx], scores[idx], "qini")
        got = boot.weighted_rate(order, scores, w, weight="qini")
        assert np.isclose(got, expected, atol=1e-9)

"""Learner API checks: every ranker fits and predicts, and the uplift learners rank a
known heterogeneous effect in the right direction under Criteo's 85/15 imbalance.

The direction check is what catches a sign error or a mis-specified class transformation --
the thing a RATE number would quietly hide. Not part of the acceptance suite.
"""
import numpy as np
import pytest

from upl import learners, sim

SEED = 7


def _strong_signal(n=6000, seed=SEED):
    """A deliberately easy, Criteo-shaped trial: 85/15, effect only where x0 > 0."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, sim.N_FEATURES))
    t = (rng.random(n) < 0.85).astype(int)
    high = X[:, 0] > 0
    tau = np.where(high, 0.30, 0.0)
    p = np.clip(0.20 + t * tau, 0, 1)
    y = (rng.random(n) < p).astype(int)
    exposure = ((rng.random(n) < 0.5 + 0.4 * np.sign(X[:, 3])) & (t == 1)).astype(int)
    return X, t, y, exposure, high


@pytest.mark.parametrize("name", list(learners.RANKERS))
def test_every_ranker_fits_and_predicts(name):
    X, t, y, exposure, _ = _strong_signal(n=1500)
    ranker = learners.RANKERS[name](seed=SEED)
    out = ranker.fit(X, t, y, exposure=exposure, propensity=0.85)
    assert out is ranker, "fit must return self"

    pred = ranker.predict(X[:500])
    pred = np.asarray(pred)
    assert pred.shape == (500,)
    assert np.all(np.isfinite(pred))


@pytest.mark.parametrize("name", learners.UPLIFT_RANKERS)
def test_uplift_learners_rank_the_treated_effect_upwards(name):
    X, t, y, exposure, high = _strong_signal()
    ranker = learners.RANKERS[name](seed=SEED).fit(X, t, y, exposure=exposure, propensity=0.85)
    pred = ranker.predict(X)
    assert pred[high].mean() > pred[~high].mean(), name


def test_exposure_ranker_tracks_exposure_not_uplift():
    X, t, y, exposure, high = _strong_signal()
    ranker = learners.ExposureRanker(seed=SEED).fit(X, t, y, exposure=exposure)
    pred = ranker.predict(X)
    assert pred[X[:, 3] > 0].mean() > pred[X[:, 3] <= 0].mean()
    # it is a probability, so it must stay in [0, 1] (unlike an uplift score)
    assert pred.min() >= 0.0 and pred.max() <= 1.0


def test_response_ranker_tracks_the_outcome_level():
    X, t, y, exposure, high = _strong_signal()
    ranker = learners.ResponseRanker(seed=SEED).fit(X, t, y)
    pred = ranker.predict(X)
    # the baseline is flat here, so among treated rows "who responds" is driven by the effect
    assert pred[high].mean() > pred[~high].mean()


def test_random_ranker_is_reproducible_and_signal_free():
    X, t, y, exposure, high = _strong_signal(n=2000)
    a = learners.RandomRanker(seed=SEED).fit(X, t, y).predict(X)
    b = learners.RandomRanker(seed=SEED).fit(X, t, y).predict(X)
    c = learners.RandomRanker(seed=SEED + 1).fit(X, t, y).predict(X)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)
    assert abs(np.corrcoef(a, X[:, 0])[0, 1]) < 0.1


def test_class_transformation_needs_a_valid_propensity():
    X, t, y, exposure, _ = _strong_signal(n=800)
    with pytest.raises(ValueError):
        learners.ClassTransformation(seed=SEED).fit(X, t, y, propensity=1.0)


def test_exposure_ranker_requires_exposure():
    X, t, y, _, _ = _strong_signal(n=800)
    with pytest.raises(ValueError):
        learners.ExposureRanker(seed=SEED).fit(X, t, y)


def test_single_class_labels_fall_back_to_a_constant():
    """A fold with no positive control row must not kill the seed (Criteo-like rarity)."""
    X = np.random.default_rng(0).standard_normal((200, 4))
    model = learners.fit_classifier(X, np.zeros(200, dtype=int), seed=SEED)
    pred = model.proba1(X[:10])
    assert pred.shape == (10,)
    assert np.all(pred == 0.0)

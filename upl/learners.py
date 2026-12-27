"""Uplift learners and baseline rankers behind one API (plan menu S1/C1).

Every ranker implements::

    fit(X, t, y, **kw) -> self
    predict(X)         -> priority score (higher = target first)

The priority score is only ever used as a *ranking*, never as a calibrated effect estimate:
RATE (upl.rate) consumes the order, and the value that is reported comes from the AIPW scores
(upl.aipw), not from the learner. That is why a baseline whose score is a probability
(exposure, response) sits in the same list as a learner whose score is an uplift.

LEAN (plan §2 "Fixed choices"): library defaults for every learner, zero hyper-parameter
search, equal budget. The only departures from stock defaults are
  * ``n_jobs=4`` (LightGBM's ``num_threads``) and ``n_jobs=4`` for the causal forest, because
    four projects share this 16 GB laptop;
  * a fixed ``random_state`` everywhere, so a run can be reproduced;
  * LightGBM ``verbose=-1``, which only silences console output (LightGBM prints a
    "No further splits with positive gain" line per tree on data this sparse).
None of those change the fitted model's shape, so "defaults" still holds.
"""
from __future__ import annotations

import numpy as np
from econml.grf import CausalForest
from lightgbm import LGBMClassifier

SEED = 20261222
N_JOBS = 4


class _ConstantProba:
    """Stand-in for a classifier when the training labels have a single class.

    With Criteo-like rarity (about 4% positives) and a 15% control arm, a small fold can hold
    no positive control row at all; ``LGBMClassifier.fit`` would then raise. Returning the
    constant it would have learned keeps the ranker defined (a constant score ranks nothing,
    which is the honest answer) instead of failing the whole seed.
    """

    def __init__(self, p: float):
        self.p = float(p)

    def proba1(self, X) -> np.ndarray:
        return np.full(len(X), self.p, dtype=float)


class _Proba:
    """Thin adapter so every model in this module answers ``proba1(X)``."""

    def __init__(self, model):
        self.model = model

    def proba1(self, X) -> np.ndarray:
        return np.asarray(self.model.predict_proba(X))[:, 1]


def fit_classifier(X, y, seed: int, sample_weight=None):
    """LightGBM classifier at library defaults, or a constant if y has a single class."""
    y = np.asarray(y)
    classes = np.unique(y)
    if len(classes) < 2:
        return _ConstantProba(float(classes[0]) if len(classes) else 0.0)
    model = LGBMClassifier(n_jobs=N_JOBS, random_state=seed, verbose=-1)
    model.fit(np.asarray(X, dtype=np.float64), y, sample_weight=sample_weight)
    return _Proba(model)


class Ranker:
    """Base class: a fitted ranker turns features into a targeting priority."""

    name = "ranker"

    def __init__(self, seed: int = SEED):
        self.seed = int(seed)

    def fit(self, X, t, y, **kw):  # pragma: no cover - interface only
        raise NotImplementedError

    def predict(self, X):  # pragma: no cover - interface only
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}(seed={self.seed})"


class CausalForestLearner(Ranker):
    """Honest causal forest, econml's port of grf.

    econml defaults (n_estimators=100, honest=True, max_samples=0.45, ...) are kept; only
    n_jobs and random_state are set. ``predict`` returns theta(x), the local treatment
    effect, as an (n, 1) array; it is flattened to a 1-D priority.
    """

    name = "causal_forest"

    def fit(self, X, t, y, **kw):
        self.model_ = CausalForest(n_jobs=N_JOBS, random_state=self.seed)
        self.model_.fit(
            np.asarray(X, dtype=np.float64),
            np.asarray(t, dtype=np.float64),
            np.asarray(y, dtype=np.float64),
        )
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        pred = np.asarray(self.model_.predict(X), dtype=float)
        return pred.reshape(len(X), -1)[:, 0]


class TLearner(Ranker):
    """Two LightGBM classifiers: priority = P(y | x, treated) - P(y | x, control)."""

    name = "t_learner"

    def fit(self, X, t, y, **kw):
        X = np.asarray(X, dtype=np.float64)
        treated = np.asarray(t).astype(bool)
        y = np.asarray(y)
        self.m1_ = fit_classifier(X[treated], y[treated], self.seed)
        self.m0_ = fit_classifier(X[~treated], y[~treated], self.seed)
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return self.m1_.proba1(X) - self.m0_.proba1(X)


class ClassTransformation(Ranker):
    """Class transformation (Jaskowski & Jaroszewicz), corrected for the 85/15 imbalance.

    Transformed label ``z = 1{t == y}``: it is 1 for a treated responder and for an untreated
    non-responder, the two groups that a nudge-worthy person falls into. Under a 50/50 design
    ``tau(x) = 2 P(z = 1 | x) - 1`` exactly; under Criteo's 85/15 design that identity fails,
    so each row carries the inverse-propensity weight ``1/e`` (treated) or ``1/(1 - e)``
    (control), which re-balances the two arms to 50/50 inside the fitted objective and
    restores the identity. ``FORM`` records which of the several published variants this is.

    ``propensity`` may be a scalar or a per-row array; with none given the observed treated
    share stands in (which is right for a completely randomised design).
    """

    name = "class_transform"
    FORM = "label-flip z=1{t==y} with inverse-propensity sample weights; tau_hat = 2p - 1"

    def fit(self, X, t, y, propensity=None, **kw):
        X = np.asarray(X, dtype=np.float64)
        t = np.asarray(t).astype(int)
        y = np.asarray(y).astype(int)

        if propensity is None:
            propensity = float(t.mean())
        e = np.broadcast_to(np.asarray(propensity, dtype=float), t.shape)
        if np.any(e <= 0) or np.any(e >= 1):
            raise ValueError("propensity must lie strictly within (0, 1)")

        z = (t == y).astype(int)
        weight = np.where(t == 1, 1.0 / e, 1.0 / (1.0 - e))
        self.model_ = fit_classifier(X, z, self.seed, sample_weight=weight)
        return self

    def predict(self, X) -> np.ndarray:
        return 2.0 * self.model_.proba1(np.asarray(X, dtype=np.float64)) - 1.0


class ExposureRanker(Ranker):
    """Criteo's honest comparator (plan P1): P(exposed | x, T = 1), fit on treated rows only.

    Exposure is post-treatment, so it is never compared exposed-vs-unexposed (plan §2
    "Banned"); it is only used to build a ranking a buyer could build without a trial.
    """

    name = "exposure"

    def fit(self, X, t, y, exposure=None, **kw):
        if exposure is None:
            raise ValueError("ExposureRanker.fit needs exposure=<array>")
        X = np.asarray(X, dtype=np.float64)
        treated = np.asarray(t).astype(bool)
        s = np.asarray(exposure).astype(int)
        self.model_ = fit_classifier(X[treated], s[treated], self.seed)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model_.proba1(np.asarray(X, dtype=np.float64))


class ResponseRanker(Ranker):
    """"People who would act anyway": P(y | x, treated), fit on treated rows (plan P7-P9)."""

    name = "response"

    def fit(self, X, t, y, **kw):
        X = np.asarray(X, dtype=np.float64)
        treated = np.asarray(t).astype(bool)
        y = np.asarray(y)
        self.model_ = fit_classifier(X[treated], y[treated], self.seed)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model_.proba1(np.asarray(X, dtype=np.float64))


class RandomRanker(Ranker):
    """Random targeting: the floor every learner has to clear (plan P4-P6)."""

    name = "random"

    def fit(self, X, t, y, **kw):
        return self

    def predict(self, X) -> np.ndarray:
        return np.random.default_rng(self.seed).random(len(np.asarray(X)))


RANKER_CLASSES = (
    CausalForestLearner,
    TLearner,
    ClassTransformation,
    ExposureRanker,
    ResponseRanker,
    RandomRanker,
)
RANKERS = {cls.name: cls for cls in RANKER_CLASSES}
UPLIFT_RANKERS = ("causal_forest", "t_learner", "class_transform")
BASELINE_RANKERS = ("exposure", "response", "random")


def build_rankers(seed: int = SEED, names=None) -> dict:
    """Fresh, unfitted rankers keyed by name, in the declared order."""
    names = tuple(RANKERS) if names is None else tuple(names)
    return {name: RANKERS[name](seed=seed) for name in names}

"""Unit tests for upl.mich: the Michigan rankers, M1-M3, the budget curve and
"who got picked".

Everything here runs on a synthetic Michigan-shaped fixture, so the tests say nothing about
the real trial and do not need the .dta file; what they pin is the machinery -- that the
likely-voter ranker really is fit on Control rows, that the bootstrap fast path agrees with
the reference `upl.rate` at unit weights, that M1-M3 carry the pre-registered names and
Holm family size, that suppression keeps every published table above the cell minimum, and
that the gate is called before the held-out half is touched.
"""
import json

import numpy as np
import pandas as pd
import pytest

from upl import boot, gate, publish, rate
from upl import mich

SEED = 20261222


# --------------------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------------------

def synth_michigan(n: int = 3000, seed: int = 7, treat_share: float = mich.E_PREREG,
                   n_blocks: int = 40) -> pd.DataFrame:
    """A frame with the same columns and shapes the cleaned Michigan file has.

    Households of 1-3 people share an `hh_id` and a `cluster`; turnout rises with vote
    history and the mailer's effect is largest for people with little history, so the uplift
    learners and the likely-voter ranker disagree, which is what the comparisons are about.
    """
    rng = np.random.default_rng(seed)
    hh_sizes = rng.integers(1, 4, size=n)
    hh_id, cluster, rows = [], [], 0
    hid = 0
    while rows < n:
        size = int(hh_sizes[hid % n])
        size = min(size, n - rows)
        hh_id += [1000 + hid] * size
        cluster += [float(hid % n_blocks)] * size
        rows += size
        hid += 1
    hh_id = np.asarray(hh_id, dtype=float)
    cluster = np.asarray(cluster, dtype=float)

    history = {c: rng.integers(0, 2, size=n) for c in ("g2000", "g2002", "p2000", "p2002", "p2004")}
    hist_count = sum(history.values())
    age = rng.integers(20, 95, size=n)
    female = rng.integers(0, 2, size=n)
    hh_size = np.asarray([float((hh_id == h).sum()) for h in hh_id])

    # households are randomised, not people: one coin per household
    uniq = np.unique(hh_id)
    treated_hh = set(uniq[rng.random(len(uniq)) < treat_share].tolist())
    t = np.asarray([1 if h in treated_hh else 0 for h in hh_id], dtype=int)

    p0 = 0.10 + 0.05 * hist_count
    tau = 0.16 - 0.03 * hist_count
    p = np.clip(p0 + t * tau, 0.01, 0.99)
    voted = (rng.random(n) < p).astype(int)

    return pd.DataFrame({
        "treatment": np.where(t == 1, mich.TREATED_ARM, mich.CONTROL_ARM),
        "voted": voted,
        "age_2006": age.astype(int),
        "female": female,
        "hh_id": hh_id,
        "cluster": cluster,
        "hh_size": hh_size,
        **history,
    })


@pytest.fixture(scope="module")
def halves():
    df = synth_michigan()
    test_hh = set(np.unique(df["hh_id"])[::2].tolist())
    is_test = df["hh_id"].isin(test_hh).to_numpy()
    return (df.loc[~is_test].reset_index(drop=True), df.loc[is_test].reset_index(drop=True))


@pytest.fixture(scope="module")
def analysed(halves):
    train, test = halves
    result, tables = mich.analyse(train, test, B=12, seed=SEED,
                                  e_design=float((pd.concat([train, test])["treatment"]
                                                  == mich.TREATED_ARM).mean()))
    return result, tables


# --------------------------------------------------------------------------------------
# the pre-registered features and rankers (addendum §4)
# --------------------------------------------------------------------------------------

def test_features_are_the_eight_fixed_ones_and_exclude_g2004():
    assert mich.FEATURES == ("female", "age_2006", "hh_size", "g2000", "g2002", "p2000",
                             "p2002", "p2004")
    for banned in ("g2004", "hh_id", "cluster"):
        assert banned not in mich.FEATURES
    df = synth_michigan(n=200)
    X = mich.feature_matrix(df)
    assert X.shape == (200, 8)
    # column order is the fixed one, not pandas' column order
    np.testing.assert_allclose(X[:, 1], df["age_2006"].to_numpy())


def test_feature_matrix_raises_on_a_missing_feature():
    df = synth_michigan(n=50).drop(columns=["p2004"])
    with pytest.raises(ValueError, match="p2004"):
        mich.feature_matrix(df)


def test_likely_voter_is_fit_on_control_rows_only():
    """The comparator is P(voted | x, Control), so treated rows must not move it.

    Control rows carry y = g2000; treated rows carry the exact opposite. A ranker fitted on
    control rows ranks g2000 == 1 first; one fitted on everything (or on treated rows) could
    not, because the two halves of the fixture disagree about the sign.
    """
    n = 2000
    rng = np.random.default_rng(3)
    g = rng.integers(0, 2, size=n)
    t = (np.arange(n) % 2).astype(int)
    y = np.where(t == 0, g, 1 - g)
    X = np.column_stack([g, rng.normal(size=n)])

    ranker = mich.LikelyVoterRanker(seed=SEED).fit(X, t, y)
    pred = ranker.predict(X)
    assert pred[g == 1].mean() > pred[g == 0].mean()
    assert ((pred >= 0) & (pred <= 1)).all()  # it is a probability, used only as a ranking


def test_four_rankers_fit_and_predict(halves):
    train, test = halves
    rankers, seconds = mich.fit_rankers(train, SEED, verbose=False)
    assert set(rankers) == set(mich.RANKER_NAMES) == {"causal_forest", "t_learner",
                                                      "likely_voter", "random"}
    assert set(seconds) == set(mich.RANKER_NAMES)
    X = mich.feature_matrix(test)
    for name, ranker in rankers.items():
        pred = np.asarray(ranker.predict(X))
        assert pred.shape == (len(test),), name
        assert np.isfinite(pred).all(), name


def test_michigan_rankers_do_not_change_the_criteo_registry():
    """The likely-voter ranker lives in upl.mich, so C1's fixed ranker set is untouched."""
    from upl import learners

    assert "likely_voter" not in learners.RANKERS
    assert set(learners.RANKERS) == {"causal_forest", "t_learner", "class_transform",
                                     "exposure", "response", "random"}


# --------------------------------------------------------------------------------------
# propensity (addendum §3)
# --------------------------------------------------------------------------------------

def test_design_propensity_matches_the_committed_value_or_raises():
    n = 229444
    treated = np.zeros(n, dtype=bool)
    treated[:38201] = True
    df = pd.DataFrame({"treatment": np.where(treated, mich.TREATED_ARM, mich.CONTROL_ARM)})
    assert mich.design_propensity(df) == pytest.approx(38201 / 229444)
    assert round(mich.design_propensity(df), 6) == mich.E_PREREG

    off = pd.DataFrame({"treatment": np.where(np.arange(n) < 40000, mich.TREATED_ARM,
                                              mich.CONTROL_ARM)})
    with pytest.raises(ValueError, match="pre-registered"):
        mich.design_propensity(off)


def test_block_propensity_is_the_realised_share_in_each_block():
    analysis = pd.DataFrame({
        "treatment": [mich.TREATED_ARM] + [mich.CONTROL_ARM] * 3
                     + [mich.TREATED_ARM] * 2 + [mich.CONTROL_ARM] * 2,
        "cluster": [1.0] * 4 + [2.0] * 4,
    })
    rows = pd.DataFrame({"cluster": [2.0, 1.0, 2.0]})
    np.testing.assert_allclose(mich.block_propensity(analysis, rows), [0.5, 0.25, 0.5])


def test_block_propensity_refuses_a_degenerate_block():
    analysis = pd.DataFrame({
        "treatment": [mich.CONTROL_ARM] * 4 + [mich.TREATED_ARM, mich.CONTROL_ARM] * 2,
        "cluster": [1.0] * 4 + [2.0] * 4,
    })
    with pytest.raises(ValueError, match="degenerate"):
        mich.block_propensity(analysis, pd.DataFrame({"cluster": [1.0]}))


def test_block_propensity_refuses_an_unknown_block():
    analysis = pd.DataFrame({"treatment": [mich.TREATED_ARM, mich.CONTROL_ARM],
                             "cluster": [1.0, 1.0]})
    with pytest.raises(ValueError, match="absent"):
        mich.block_propensity(analysis, pd.DataFrame({"cluster": [9.0]}))


# --------------------------------------------------------------------------------------
# the bootstrap fast path against the reference implementation
# --------------------------------------------------------------------------------------

def test_rate_points_equal_the_locked_rate_at_unit_weights():
    rng = np.random.default_rng(11)
    scores = rng.normal(size=400)
    priority = rng.normal(size=400)
    order = np.argsort(-priority, kind="stable")
    points = mich._rate_points({"x": scores[order]}, len(scores))
    assert points["x"] == pytest.approx(rate.rate(priority, scores, method="qini"))


def test_uplift_points_equal_the_locked_uplift_at_at_unit_weights():
    rng = np.random.default_rng(12)
    scores = rng.normal(size=500)
    priority = rng.normal(size=500)
    order = np.argsort(-priority, kind="stable")
    got = mich._uplift_points({"x": scores[order]}, len(scores), ["x"], mich.BUDGETS)["x"]
    for i, frac in enumerate(mich.BUDGETS):
        assert got[i] == pytest.approx(rate.uplift_at(priority, scores, frac))


def test_bootstrap_shares_one_resample_across_rankers_and_arms():
    """Paired differences need the SAME cluster draws for every ranker in a resample."""
    rng = np.random.default_rng(13)
    n = 300
    clusters = rng.integers(0, 60, size=n)
    scores = {"primary": rng.normal(size=n), "pblock": rng.normal(size=n)}
    orders = {"a": np.argsort(-rng.normal(size=n), kind="stable"),
              "b": np.argsort(-rng.normal(size=n), kind="stable")}
    ranked = mich._ranked(scores, orders, {"primary": ("a", "b"), "pblock": ("a",)})

    out = mich.bootstrap_arms(clusters, orders, ranked, B=5, seed=SEED,
                              uplift_rankers=("a",), fracs=(0.2,), label="t",
                              progress_every=1000)
    assert set(out) == {"primary", "pblock", "uplift"}
    assert set(out["primary"]) == {"a", "b"}
    assert set(out["pblock"]) == {"a"}
    assert out["uplift"]["a"].shape == (5, 1)

    # the same seed reproduces the weights, so each draw can be checked against the reference
    for b, w in enumerate(boot.boot_weights(clusters, 5, SEED)):
        expected = boot.weighted_rate(orders["a"], scores["primary"], w, weight="qini")
        assert out["primary"]["a"][b] == pytest.approx(expected)
        expected_up = boot.weighted_uplift_at(orders["a"], scores["primary"], w, (0.2,))
        assert out["uplift"]["a"][b, 0] == pytest.approx(expected_up[0])


def test_bootstrap_rejects_B_below_two():
    with pytest.raises(ValueError, match="at least 2"):
        mich.bootstrap_arms(np.arange(10), {"a": np.arange(10)},
                            {"primary": {"a": np.zeros(10)}}, B=1, seed=SEED)


# --------------------------------------------------------------------------------------
# M1-M3 (addendum §5)
# --------------------------------------------------------------------------------------

def test_holm_family_names_and_structure():
    points = {"causal_forest": 0.010, "t_learner": 0.008, "likely_voter": 0.004,
              "random": 0.0001}
    rng = np.random.default_rng(14)
    draws = {k: v + rng.normal(scale=0.001, size=200) for k, v in points.items()}

    rows, diffs = mich.holm_family(points, draws)
    assert [r["id"] for r in rows] == ["m1", "m2", "m3"]
    assert [r["metric"] for r in rows] == ["m1_delta", "m2_rate_cf", "m3_delta"]
    assert all(r["family_size"] == 3 for r in rows)

    # M1 = RATE(cf) - RATE(likely voters); M2 = RATE(cf) itself; M3 = RATE(T) - RATE(likely)
    assert rows[0]["estimate"] == pytest.approx(0.010 - 0.004)
    assert rows[1]["estimate"] == pytest.approx(0.010)
    assert rows[2]["estimate"] == pytest.approx(0.008 - 0.004)
    assert rows[1]["comparator"] == "random targeting (RATE = 0)"
    np.testing.assert_allclose(diffs["m1"][1], draws["causal_forest"] - draws["likely_voter"])

    # Holm over three tests: adjusted p >= raw p, and the CI agrees with the p-value on zero
    for r in rows:
        assert r["p_holm"] >= r["p_raw"] - 1e-12
        covers_zero = r["ci_lo"] <= 0 <= r["ci_hi"]
        assert covers_zero == (r["p_raw"] >= 0.05)


def test_holm_family_zero_se_is_read_conservatively():
    points = {"causal_forest": 0.01, "t_learner": 0.01, "likely_voter": 0.01, "random": 0.0}
    draws = {k: np.full(10, v) for k, v in points.items()}
    rows, _ = mich.holm_family(points, draws)
    m1 = rows[0]
    assert m1["se"] == 0.0 and m1["p_raw"] == 1.0 and m1["significant_holm"] is False


def test_sensitivity_rows_flag_sign_and_significance_changes():
    points = {"causal_forest": 0.01, "t_learner": 0.01, "likely_voter": 0.0, "random": 0.0}
    tight = {k: v + np.linspace(-1e-5, 1e-5, 200) for k, v in points.items()}
    rows, _ = mich.holm_family(points, tight)
    assert rows[0]["significant_holm"] is True

    flipped = {"causal_forest": -0.01, "t_learner": 0.01, "likely_voter": 0.0, "random": 0.0}
    sens = mich.sensitivity_rows(rows, flipped,
                                 {k: v + np.linspace(-1e-5, 1e-5, 200)
                                  for k, v in flipped.items()}, "flipped")
    assert sens[0]["sign_differs"] is True
    assert sens[0]["significance_differs"] is False
    assert sens[0]["arm"] == "flipped"

    # independent noise per ranker, not a shared offset: a shared offset cancels in the
    # paired difference and leaves only floating-point residue, which is not a wide SE.
    noise = np.random.default_rng(16)
    wide = {k: v + noise.normal(scale=0.5, size=200) for k, v in points.items()}
    sens_wide = mich.sensitivity_rows(rows, points, wide, "wide")
    assert sens_wide[0]["significance_differs"] is True
    assert sens_wide[0]["sign_differs"] is False


# --------------------------------------------------------------------------------------
# the budget curve (addendum §6a)
# --------------------------------------------------------------------------------------

def test_budget_curve_is_per_1000_with_percentile_cis_and_a_block_se():
    fracs = (0.1, 0.2)
    points = {name: np.array([0.01, 0.02]) for name in mich.BUDGET_LISTS}
    rng = np.random.default_rng(15)
    hh = {name: 0.01 + rng.normal(scale=0.001, size=(200, 2)) for name in mich.BUDGET_LISTS}
    blocks = {name: 0.01 + rng.normal(scale=0.004, size=(200, 2)) for name in mich.BUDGET_LISTS}

    curve = mich.budget_curve(points, hh, blocks, fracs)
    assert len(curve) == len(fracs) * len(mich.BUDGET_LISTS)
    first = curve[0]
    assert first["per_1000"] == pytest.approx(10.0)  # 0.01 * 1,000
    assert first["k_pct"] == 10
    expected = np.percentile(hh[first["list"]][:, 0] * 1000, [2.5, 97.5])
    assert (first["ci_lo"], first["ci_hi"]) == pytest.approx(tuple(expected))
    # the block SE is read off the block resamples, not the household ones: here the fixture
    # makes the block draws four times as dispersed, so the column cannot be the wrong one.
    # (Whether blocks really widen the interval on the real trial is a measurement, not a
    # property of this code, and B = 20 cannot resolve it.)
    assert first["sensitivity_se_blocks"] > first["se"]


def test_budget_grid_is_five_to_fifty_in_steps_of_five():
    assert mich.BUDGETS == (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
    assert mich.K_PICKED == 0.20


# --------------------------------------------------------------------------------------
# "who got picked" (addendum §6b, P7)
# --------------------------------------------------------------------------------------

def test_trait_bands_are_marginal_and_banded_as_pre_registered():
    df = pd.DataFrame({
        "age_2006": [20, 29, 30, 44, 45, 64, 65, 106],
        "hh_size": [1.0, 2.0, 3.0, 4.0, 7.0, 1.0, 2.0, 3.0],
        **{c: [1, 0, 0, 0, 0, 0, 0, 1] for c in ("g2000", "g2002", "p2000", "p2002", "p2004")},
    })
    bands = mich.trait_bands(df)
    assert list(bands["age_band"]) == ["18-29", "18-29", "30-44", "30-44", "45-64", "45-64",
                                       "65+", "65+"]
    assert list(bands["hh_size"]) == ["1", "2", "3+", "3+", "3+", "1", "2", "3+"]
    assert list(bands["vote_history"]) == ["5", "0", "0", "0", "0", "0", "0", "5"]
    assert list(bands["vote_history"].categories) == ["0", "1", "2", "3", "4", "5"]


def test_who_got_picked_suppresses_small_cells_and_passes_the_publish_check():
    df = synth_michigan(n=4000, seed=21)
    rng = np.random.default_rng(22)
    orders = {name: np.argsort(-rng.normal(size=len(df)), kind="stable")
              for name in mich.BUDGET_LISTS}

    picked = mich.who_got_picked(df, orders, k=0.2, min_cell=100)
    assert picked["k_n"] == 800
    for trait, frame in picked["frames"].items():
        publish.check_table(frame)  # raises if any published cell fell under the minimum
        assert (frame["n"] >= 100).all()
        assert set(frame["list"]) <= {"population", *mich.BUDGET_LISTS}

    # a high minimum suppresses more, and the suppression is always counted, never silent
    strict = mich.who_got_picked(df, orders, k=0.2, min_cell=600)
    assert strict["suppressed_cells"] > picked["suppressed_cells"]
    assert strict["min_cell"] == 600


def test_who_got_picked_shares_sum_to_one_when_nothing_is_suppressed():
    df = synth_michigan(n=4000, seed=23)
    rng = np.random.default_rng(24)
    orders = {name: np.argsort(-rng.normal(size=len(df)), kind="stable")
              for name in mich.BUDGET_LISTS}
    picked = mich.who_got_picked(df, orders, k=0.2, min_cell=0)
    assert picked["suppressed_cells"] == 0
    for trait, frame in picked["frames"].items():
        totals = frame.groupby("list")["share"].sum()
        np.testing.assert_allclose(totals.to_numpy(), 1.0, atol=1e-9)
        assert picked["published_share_covered"][f"{trait}:population"] == pytest.approx(1.0)


def test_who_got_picked_top_k_follows_the_ranking():
    """The population column is everyone; a list's column is only its top-k."""
    df = synth_michigan(n=1000, seed=25)
    age = df["age_2006"].to_numpy()
    orders = {name: np.argsort(-age, kind="stable") for name in mich.BUDGET_LISTS}
    picked = mich.who_got_picked(df, orders, k=0.2, min_cell=1)
    frame = picked["frames"]["age_band"]
    oldest = frame.loc[(frame["list"] == "causal_forest") & (frame["band"] == "65+"), "share"]
    base = frame.loc[(frame["list"] == "population") & (frame["band"] == "65+"), "share"]
    assert float(oldest.iloc[0]) > float(base.iloc[0])


# --------------------------------------------------------------------------------------
# end to end on the fixture: tables, metrics, ledger names, publishing
# --------------------------------------------------------------------------------------

def test_analyse_produces_every_pre_registered_table(analysed):
    result, tables = analysed
    assert set(tables) == {"m1_m3", "budget_curve", "vote_history", "age_band", "hh_size"}
    assert len(tables["m1_m3"]) == 3
    assert len(tables["budget_curve"]) == 10 * 3
    for frame in tables.values():
        publish.check_table(frame)
        assert not set(frame.columns) & set(publish.FORBIDDEN_COLUMNS)


def test_analyse_logs_the_seven_metrics_the_task_names(analysed):
    result, _ = analysed
    required = ("m1_delta", "m1_p_holm", "m2_rate_cf", "m3_delta",
                "uplift20_cf", "uplift20_likely", "uplift20_random")
    for metric in required:
        assert metric in result["metrics"], metric
        assert np.isfinite(result["metrics"][metric]), metric


def test_analyse_result_is_json_serialisable_and_carries_the_label(analysed):
    result, _ = analysed
    json.dumps(result)  # raises on a numpy scalar or an ndarray left in the payload
    assert "Gerber, Green & Larimer (2008)" in result["label"]
    assert "Kunzel" in result["label"]
    assert len(result["never_claimed"]) == 4
    assert set(result["outcome_wordings"]) == {"positive", "null", "negative", "near_uniform"}

    # Aggregates only: no key may be an identifying column, and no list may be long enough to
    # be per-row (the longest legitimate one is the 30-row budget curve). The forbidden column
    # NAMES do appear in the publishing-rules prose, which is the point of that prose, so this
    # walks the structure instead of grepping the text.
    # "id" is in FORBIDDEN_COLUMNS as a table column name; here it is the comparison's own
    # label ("m1"), the same key the Criteo result JSON uses, so it is not a person identifier.
    identifying = tuple(c for c in publish.FORBIDDEN_COLUMNS if c != "id")

    def walk(node, path=""):
        if isinstance(node, dict):
            for key, value in node.items():
                assert key not in identifying, f"{path}/{key}"
                walk(value, f"{path}/{key}")
        elif isinstance(node, list):
            assert len(node) <= 40, f"{path} has {len(node)} entries: per-row data?"
            for i, value in enumerate(node):
                walk(value, f"{path}[{i}]")

    walk(result)


def test_analyse_reports_both_pre_registered_sensitivities(analysed):
    result, _ = analysed
    assert [r["id"] for r in result["sensitivity_pblock"]] == ["m1", "m2", "m3"]
    assert [r["id"] for r in result["sensitivity_blocks"]] == ["m1", "m2", "m3"]
    for row in result["budget_curve"]:
        assert row["sensitivity_se_blocks"] > 0


def test_s6b_limitation_travels_only_with_a_positive_m1(analysed):
    result, _ = analysed
    m1 = next(r for r in result["holm_family"] if r["id"] == "m1")
    assert result["s6b_limitation_applies"] is (m1["estimate"] > 0)
    assert bool(result["s6b_limitation"]) is result["s6b_limitation_applies"]


def test_analyse_rejects_B_below_two(halves):
    train, test = halves
    with pytest.raises(ValueError, match="at least 2"):
        mich.analyse(train, test, B=1, seed=SEED, e_design=0.166494)


# --------------------------------------------------------------------------------------
# the gate (the static scan is in tests/acceptance/test_gate.py)
# --------------------------------------------------------------------------------------

def test_load_test_half_calls_the_gate_before_reading(monkeypatch):
    def boom(repo_root="."):
        raise gate.GateClosed("shut")

    monkeypatch.setattr(mich.gate, "require_michigan_preregistered", boom)
    with pytest.raises(gate.GateClosed):
        mich.load_test_half(".")


def test_run_calls_the_gate_first(monkeypatch, tmp_path):
    calls = []

    def boom(repo_root="."):
        calls.append(repo_root)
        raise gate.GateClosed("shut")

    def never(*a, **kw):  # pragma: no cover - must not be reached
        raise AssertionError("the data was read before the gate was checked")

    monkeypatch.setattr(mich.gate, "require_michigan_preregistered", boom)
    monkeypatch.setattr(mich, "_frame_and_split", never)
    with pytest.raises(gate.GateClosed):
        mich.run(10, tmp_path / "out")
    assert calls == ["."]

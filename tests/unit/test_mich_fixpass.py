"""Unit tests for `upl.mich fixpass` (post hoc): the reproduction check, the paired budget
differences, the expected-random line and the random-draw percentile.

Everything runs on a synthetic Michigan-shaped fixture, in the style of
`tests/unit/test_mich.py`: nothing here reads the real .dta file, needs a later step's output
or says anything about the real trial. What it pins is the arithmetic the post hoc step adds:

* the paired difference at each budget is (causal-forest draws minus likely-voter draws) on the
  SAME household resamples, and its point estimate is the difference of the two published
  budget-curve points (that paired difference was not computed before);
* the expected-random line is the AIPW ATE x 1,000 and is flat in k (the single
  pre-registered random draw flatters both real lists);
* the percentile of the pre-registered random draw among fresh random orderings;
* the reproduction check fails loudly when a reference value moves by more than 1e-9, and
  ignores the CIs (they depend on B).
"""
import json

import numpy as np
import pandas as pd
import pytest

from upl import boot, publish
from upl import mich

SEED = 20261222


# --------------------------------------------------------------------------------------
# fixtures (same shape as tests/unit/test_mich.py's)
# --------------------------------------------------------------------------------------

def synth_michigan(n: int = 2000, seed: int = 7, treat_share: float = mich.E_PREREG,
                   n_blocks: int = 30) -> pd.DataFrame:
    """A frame with the same columns and shapes the cleaned Michigan file has."""
    rng = np.random.default_rng(seed)
    hh_sizes = rng.integers(1, 4, size=n)
    hh_id, cluster, rows, hid = [], [], 0, 0
    while rows < n:
        size = min(int(hh_sizes[hid % n]), n - rows)
        hh_id += [1000 + hid] * size
        cluster += [float(hid % n_blocks)] * size
        rows += size
        hid += 1
    hh_id = np.asarray(hh_id, dtype=float)
    cluster = np.asarray(cluster, dtype=float)

    history = {c: rng.integers(0, 2, size=n)
               for c in ("g2000", "g2002", "p2000", "p2002", "p2004")}
    hist_count = sum(history.values())
    hh_size = np.asarray([float((hh_id == h).sum()) for h in hh_id])

    uniq = np.unique(hh_id)
    treated_hh = set(uniq[rng.random(len(uniq)) < treat_share].tolist())
    t = np.asarray([1 if h in treated_hh else 0 for h in hh_id], dtype=int)

    p = np.clip(0.10 + 0.05 * hist_count + t * (0.16 - 0.03 * hist_count), 0.01, 0.99)
    return pd.DataFrame({
        "treatment": np.where(t == 1, mich.TREATED_ARM, mich.CONTROL_ARM),
        "voted": (rng.random(n) < p).astype(int),
        "age_2006": rng.integers(20, 95, size=n).astype(int),
        "female": rng.integers(0, 2, size=n),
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
def e_design(halves):
    train, test = halves
    both = pd.concat([train, test])
    return float((both["treatment"] == mich.TREATED_ARM).mean())


@pytest.fixture(scope="module")
def analysed(halves, e_design):
    """`analyse_with_draws` on the fixture: the result, its tables and the household draws."""
    train, test = halves
    return mich.analyse_with_draws(train, test, B=8, seed=SEED, e_design=e_design)


# --------------------------------------------------------------------------------------
# the refactor: `analyse` still produces exactly what it produced before
# --------------------------------------------------------------------------------------

def _comparable(result: dict) -> str:
    """The result JSON without the two wall-clock fields, which are not numbers under test."""
    stripped = {k: v for k, v in result.items() if k not in ("seconds", "fit_seconds")}
    return json.dumps(stripped, sort_keys=True)


def test_analyse_still_returns_the_same_two_values_and_numbers(halves, e_design, analysed):
    """The draws are reachable through a helper both entry points share, so `analyse`'s own
    output is byte-identical to `analyse_with_draws`' first two values (tests/unit/test_mich.py
    pins the rest of its behaviour)."""
    train, test = halves
    expected_result, expected_tables, _ = analysed

    pair = mich.analyse(train, test, B=8, seed=SEED, e_design=e_design)
    assert len(pair) == 2
    result, tables = pair

    assert _comparable(result) == _comparable(expected_result)
    assert set(tables) == set(expected_tables)
    for key, frame in tables.items():
        pd.testing.assert_frame_equal(frame, expected_tables[key])


def test_draws_are_the_household_resamples_analyse_already_used(analysed):
    result, _tables, draws = analysed
    assert set(mich.BUDGET_LISTS) <= set(draws["hh_uplift"])
    assert set(mich.RANKER_NAMES) <= set(draws["hh_rate"])
    for name in mich.BUDGET_LISTS:
        assert draws["hh_uplift"][name].shape == (result["B"], len(mich.BUDGETS))
    # the draws are the ones the published CIs came from, not a fresh bootstrap
    for point in result["budget_curve"]:
        i = mich.BUDGETS.index(point["k"])
        column = draws["hh_uplift"][point["list"]][:, i] * mich.PER_1000
        lo, hi = np.percentile(column, [2.5, 97.5])
        assert point["ci_lo"] == pytest.approx(lo)
        assert point["ci_hi"] == pytest.approx(hi)
    assert len(draws["scores"]) == result["n_test_rows"]


# --------------------------------------------------------------------------------------
# the paired budget difference
# --------------------------------------------------------------------------------------

def test_paired_difference_is_the_difference_on_the_same_resamples(analysed):
    result, _tables, draws = analysed
    rows, diff_draws = mich.paired_budget_differences(
        draws["uplift_points"], draws["hh_uplift"], mich.BUDGETS)

    expected = ((draws["hh_uplift"]["causal_forest"] - draws["hh_uplift"]["likely_voter"])
                * mich.PER_1000)
    np.testing.assert_array_equal(diff_draws, expected)

    assert len(rows) == len(mich.BUDGETS)
    for i, row in enumerate(rows):
        assert row["k_pct"] == int(round(mich.BUDGETS[i] * 100))
        point = (draws["uplift_points"]["causal_forest"][i]
                 - draws["uplift_points"]["likely_voter"][i]) * mich.PER_1000
        assert row["per_1000"] == pytest.approx(point, abs=0, rel=1e-15)
        lo, hi = np.percentile(expected[:, i], [2.5, 97.5])
        assert row["ci_lo"] == pytest.approx(lo)
        assert row["ci_hi"] == pytest.approx(hi)
        assert row["se"] == pytest.approx(np.std(expected[:, i], ddof=1))


def test_paired_point_equals_the_two_published_budget_curve_points(analysed):
    """The new post hoc row is a difference of numbers already published, not a re-estimate."""
    result, _tables, draws = analysed
    rows, _ = mich.paired_budget_differences(
        draws["uplift_points"], draws["hh_uplift"], mich.BUDGETS)
    curve = {(p["k_pct"], p["list"]): p["per_1000"] for p in result["budget_curve"]}
    for row in rows:
        k = row["k_pct"]
        assert row["per_1000"] == pytest.approx(
            curve[(k, "causal_forest")] - curve[(k, "likely_voter")], abs=1e-12)


def test_paired_difference_on_a_toy_example():
    points = {"causal_forest": np.array([0.02, 0.03]),
              "likely_voter": np.array([0.01, 0.04])}
    hh = {"causal_forest": np.array([[0.02, 0.03], [0.04, 0.05], [0.00, 0.01]]),
          "likely_voter": np.array([[0.01, 0.04], [0.01, 0.04], [0.01, 0.04]])}
    rows, diff = mich.paired_budget_differences(points, hh, (0.1, 0.2))

    np.testing.assert_allclose(diff, [[10.0, -10.0], [30.0, 10.0], [-10.0, -30.0]])
    assert [r["per_1000"] for r in rows] == pytest.approx([10.0, -10.0])
    assert rows[0]["comparison"] == "causal_forest_minus_likely_voter"


# --------------------------------------------------------------------------------------
# random targeting drawn at its expectation
# --------------------------------------------------------------------------------------

def test_expected_random_line_is_the_ate_per_1000_at_every_k():
    rng = np.random.default_rng(31)
    scores = rng.normal(loc=0.08, scale=0.4, size=600)
    clusters = rng.integers(0, 120, size=600)

    line = mich.random_expected_line(scores, clusters, B=50, seed=SEED, fracs=mich.BUDGETS)
    assert line["per_1000"] == pytest.approx(float(scores.mean()) * 1000.0)
    assert line["flat_in_k"] is True
    assert len(line["by_budget"]) == len(mich.BUDGETS)
    for entry, frac in zip(line["by_budget"], mich.BUDGETS):
        assert entry["k"] == frac
        assert entry["per_1000"] == pytest.approx(line["per_1000"])
        assert entry["ci_lo"] == pytest.approx(line["ci_lo"])
        assert entry["ci_hi"] == pytest.approx(line["ci_hi"])


def test_expected_random_cis_come_from_the_household_resamples():
    rng = np.random.default_rng(32)
    scores = rng.normal(loc=0.08, scale=0.4, size=400)
    clusters = rng.integers(0, 90, size=400)

    line = mich.random_expected_line(scores, clusters, B=40, seed=SEED)
    expected = np.array([float((w * scores).sum() / w.sum()) * 1000.0
                         for w in boot.boot_weights(clusters, 40, SEED)])
    lo, hi = np.percentile(expected, [2.5, 97.5])
    assert line["ci_lo"] == pytest.approx(lo)
    assert line["ci_hi"] == pytest.approx(hi)
    assert line["se"] == pytest.approx(np.std(expected, ddof=1))


def test_random_draw_percentile_on_a_toy_example():
    """500 planted draws, the value sitting above exactly six of them: the 1.2th percentile."""
    draws = np.arange(500, dtype=float)
    assert mich.draw_percentile(draws, 6.0) == pytest.approx(1.2)
    assert mich.draw_percentile(draws, 0.0) == pytest.approx(0.0)
    assert mich.draw_percentile(draws, 500.0) == pytest.approx(100.0)
    assert mich.draw_percentile(np.array([1.0, 2.0, 3.0, 4.0]), 3.0) == pytest.approx(50.0)


def test_random_draw_rates_are_fresh_seeded_orderings_of_the_same_scores():
    rng = np.random.default_rng(33)
    scores = rng.normal(size=300)
    rates = mich.random_draw_rates(scores, R=6, seed=SEED)

    assert rates.shape == (6,)
    ones = np.ones(len(scores))
    for i in range(1, 7):
        order = np.random.default_rng(SEED + i).permutation(len(scores))
        expected = boot.weighted_rate(None, scores[order], ones, weight=mich.RATE_METHOD)
        assert rates[i - 1] == pytest.approx(expected)
    # same seed, same draws; a different seed base gives different ones
    np.testing.assert_array_equal(rates, mich.random_draw_rates(scores, R=6, seed=SEED))
    assert not np.allclose(rates, mich.random_draw_rates(scores, R=6, seed=SEED + 1000))


# --------------------------------------------------------------------------------------
# the reproduction check
# --------------------------------------------------------------------------------------

def test_reproduction_check_passes_against_the_same_numbers(analysed):
    result, _tables, _draws = analysed
    assert mich.reproduction_check(result, result) == []
    mich.require_reproduction(result, result)  # does not raise


def test_reproduction_check_ignores_the_cis_which_depend_on_b(analysed):
    result, _tables, _draws = analysed
    reference = json.loads(json.dumps(result))
    for row in reference["holm_family"]:
        row["se"] = 99.0
        row["ci_lo"], row["ci_hi"] = -99.0, 99.0
        row["p_holm"] = 1.0
    for point in reference["budget_curve"]:
        point["ci_lo"], point["ci_hi"], point["se"] = -99.0, 99.0, 99.0
    reference["B"] = 1000
    assert mich.reproduction_check(result, reference) == []


@pytest.mark.parametrize("delta", [2e-9, 1e-6, -1e-3])
def test_reproduction_check_raises_on_a_planted_m1_difference(analysed, delta):
    result, _tables, _draws = analysed
    reference = json.loads(json.dumps(result))
    reference["holm_family"][0]["estimate"] += delta

    problems = mich.reproduction_check(result, reference)
    assert len(problems) == 1 and "m1" in problems[0]
    with pytest.raises(mich.ReproductionFailure, match="m1"):
        mich.require_reproduction(result, reference)


def test_reproduction_check_raises_on_a_planted_budget_point(analysed):
    result, _tables, _draws = analysed
    reference = json.loads(json.dumps(result))
    reference["budget_curve"][3]["per_1000"] += 1e-8
    target = (reference["budget_curve"][3]["k_pct"], reference["budget_curve"][3]["list"])

    problems = mich.reproduction_check(result, reference)
    assert len(problems) == 1
    assert str(target[0]) in problems[0] and target[1] in problems[0]
    with pytest.raises(mich.ReproductionFailure):
        mich.require_reproduction(result, reference)


def test_reproduction_check_tolerates_changes_below_the_tolerance(analysed):
    result, _tables, _draws = analysed
    reference = json.loads(json.dumps(result))
    reference["holm_family"][1]["estimate"] += 1e-12
    reference["budget_curve"][0]["per_1000"] += 1e-12
    assert mich.reproduction_check(result, reference) == []


def test_reproduction_check_reports_a_missing_reference_value(analysed):
    result, _tables, _draws = analysed
    reference = json.loads(json.dumps(result))
    reference["budget_curve"] = reference["budget_curve"][:-1]
    reference["holm_family"] = reference["holm_family"][:2]
    problems = mich.reproduction_check(result, reference)
    assert len(problems) == 2
    assert any("missing" in p for p in problems)


# --------------------------------------------------------------------------------------
# the assembled post hoc result, its table and its fx_ metric names
# --------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def fixpassed(analysed):
    result, _tables, draws = analysed
    return mich.fixpass_result(result, draws, random_draws=12, reference=result)


def test_fixpass_result_carries_the_named_fx_metrics(fixpassed):
    fx, _table = fixpassed
    metrics = fx["metrics"]
    required = ["fx_mich_reproduced", "fx_mich_random_expected", "fx_mich_random_expected_lo",
                "fx_mich_random_expected_hi", "fx_mich_random_draw_pctile",
                "fx_mich_random_draws_mean", "fx_mich_random_draws_sd"]
    for k_pct in (5, 10, 15, 20, 25, 30, 35, 40, 45, 50):
        required += [f"fx_mich_diff{k_pct}_cf_likely",
                     f"fx_mich_diff{k_pct}_cf_likely_lo",
                     f"fx_mich_diff{k_pct}_cf_likely_hi",
                     f"fx_mich_diff{k_pct}_cf_likely_se"]
    assert sorted(metrics) == sorted(required)
    for name, value in metrics.items():
        assert np.isfinite(value), name
    assert metrics["fx_mich_reproduced"] == 1.0
    assert fx["reproduced"] is True
    assert all(name.startswith("fx_") for name in metrics)


def test_fixpass_result_is_json_serialisable_and_labelled_post_hoc(fixpassed):
    fx, _table = fixpassed
    json.dumps(fx)  # raises on a numpy scalar or an ndarray left in the payload
    for key in ("paired", "random_expected", "random_draws"):
        assert "post hoc" in fx["labels"][key]
    assert fx["random_draws"]["percentile_definition"]
    assert "pre-registered" in fx["preregistered_random_draw"]["label"]


def test_fixpass_table_is_publishable_and_has_no_count_column(fixpassed):
    _fx, table = fixpassed
    publish.check_table(table)
    assert list(table.columns) == ["k_pct", "comparison", "per_1000", "ci_lo", "ci_hi", "se"]
    assert "n" not in table.columns
    assert not set(table.columns) & set(publish.FORBIDDEN_COLUMNS)
    assert len(table) == len(mich.BUDGETS)


def test_fixpass_result_percentile_matches_its_own_draws(fixpassed, analysed):
    fx, _table = fixpassed
    result, _tables, _draws = analysed
    block = fx["random_draws"]
    assert block["n_orderings"] == 12
    assert block["preregistered_rate_qini"] == pytest.approx(
        result["rate_qini"]["random"]["rate_qini"])
    assert 0.0 <= block["percentile"] <= 100.0
    assert fx["metrics"]["fx_mich_random_draw_pctile"] == pytest.approx(block["percentile"])
    assert fx["metrics"]["fx_mich_random_draws_mean"] == pytest.approx(block["mean"])
    assert fx["metrics"]["fx_mich_random_draws_sd"] == pytest.approx(block["sd"])


def test_fixpass_result_refuses_to_build_when_reproduction_fails(analysed):
    result, _tables, draws = analysed
    reference = json.loads(json.dumps(result))
    reference["holm_family"][0]["estimate"] += 1e-6
    with pytest.raises(mich.ReproductionFailure):
        mich.fixpass_result(result, draws, random_draws=4, reference=reference)


# --------------------------------------------------------------------------------------
# CLI wiring
# --------------------------------------------------------------------------------------

def test_fixpass_cli_exits_1_when_reproduction_fails(monkeypatch, capsys):
    def boom(**kwargs):
        raise mich.ReproductionFailure("m1 estimate -0.1 does not reproduce")

    monkeypatch.setattr(mich, "fixpass", boom)
    code = mich.main(["fixpass", "--B", "20", "--random-draws", "5", "--out", "nowhere"])
    assert code == 1
    assert "does not reproduce" in capsys.readouterr().out


def test_fixpass_cli_calls_the_gate_first(monkeypatch, tmp_path):
    calls = []

    def boom(repo_root="."):
        calls.append(repo_root)
        raise mich.gate.GateClosed("shut")

    def never(*a, **kw):  # pragma: no cover - must not be reached
        raise AssertionError("the data was read before the gate was checked")

    monkeypatch.setattr(mich.gate, "require_michigan_preregistered", boom)
    monkeypatch.setattr(mich, "_frame_and_split", never)
    with pytest.raises(mich.gate.GateClosed):
        mich.fixpass(B=10, random_draws=5, out=tmp_path / "out")
    assert calls == ["."]

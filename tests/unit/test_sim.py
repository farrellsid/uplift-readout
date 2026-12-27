"""Known-truth simulation checks.

The most important test is the first one: each scenario's *generated* ATE must match its
design within Monte Carlo error at n = 200k. The rest check the pieces that the generated ATE
alone cannot: the Criteo-like rates, the RATE-Qini linear decomposition that the analytic SE
rests on, and that the analytic SE agrees with a row bootstrap.

These are not part of the acceptance suite (there is no tests/acceptance file for the simulation).
"""
import numpy as np
import pytest

from upl import boot, rate as rate_mod, sim

N_MC = 200_000


def _ate_and_se(data):
    """Difference in means and its standard error, from the generated data alone."""
    y, t = data["y"].astype(float), data["t"].astype(bool)
    y1, y0 = y[t], y[~t]
    ate = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return float(ate), float(se)


@pytest.mark.parametrize("scenario", sim.SCENARIOS)
def test_generated_ate_matches_design_within_mc_error(scenario):
    data = sim.generate(scenario, seed=sim.SEED, n=N_MC)
    design = sim.design_ate(scenario)

    ate, se = _ate_and_se(data)
    assert abs(ate - design) <= 4.0 * se, f"{scenario}: ATE {ate:.5f} vs design {design} (se {se:.5f})"

    # The stored tau is the exact conditional effect of the drawn data, so its mean pins the
    # design ATE far more tightly than the realised difference in means does.
    tau_mean = float(data["tau"].mean())
    assert abs(tau_mean - design) <= 5e-4, f"{scenario}: mean tau {tau_mean:.6f} vs design {design}"


def test_design_rates_are_criteo_like():
    data = sim.generate("constant", seed=sim.SEED, n=N_MC)
    t = data["t"].astype(bool)

    assert abs(t.mean() - sim.TREATED_SHARE) < 0.003
    assert abs(data["y"][~t].mean() - sim.CONTROL_VISIT_RATE) < 0.004
    assert abs(data["exposure"][t].mean() - sim.EXPOSURE_RATE) < 0.002
    assert abs(data["y"].mean() - 0.047) < 0.003  # plan: base visit about 4.7%
    assert (data["exposure"][~t] == 0).all()  # exposure is one-sided: control is never exposed


def test_scenarios_share_one_population_per_seed():
    """Common random numbers: only the outcome model differs between scenarios."""
    a = sim.generate("null", seed=5, n=2000)
    b = sim.generate("skewed", seed=5, n=2000)
    assert np.array_equal(a["X"], b["X"])
    assert np.array_equal(a["t"], b["t"])
    assert np.array_equal(a["exposure"], b["exposure"])
    assert not np.array_equal(a["y"], b["y"])


def test_null_scenario_has_no_effect_anywhere():
    data = sim.generate("null", seed=1, n=20_000)
    assert np.all(data["tau"] == 0.0)


def test_exposure_scenarios_differ_in_effect_direction():
    """S6a's tau is a monotone function of exposure probability alone; S6b's is not.

    This is exactly why the plan expects Delta_exp < 0 in S6a (the exposure ranker ranks tau
    perfectly, and with far less noise than any uplift learner) and > 0 in S6b.
    """
    from scipy import stats

    a = sim.generate("exposure_only", seed=2, n=50_000)
    b = sim.generate("exposure_effect", seed=2, n=50_000)
    q = a["q"]
    assert stats.spearmanr(a["tau"], q).statistic > 0.9999
    assert stats.spearmanr(b["tau"], q).statistic < 0.95
    # the extra variation runs along x5/x6, which exposure does not see
    resid = b["tau"] / np.maximum(q, 1e-12)
    assert np.corrcoef(resid, b["X"][:, 5])[0, 1] > 0.5


def test_s6b_exposure_ranking_is_materially_wrong_by_design():
    """S6b's point is that exposure probability is no longer a sufficient target.

    Measured on the generator only (known tau, known q, no model): ranking by exposure must
    leave a real part of the achievable RATE-Qini unclaimed, otherwise the scenario is S6a
    with a wobble and no learner could ever make Delta_exp positive. S6a is the control:
    there, exposure IS the right target and claims essentially all of it.

    The bound is 0.75 because that is what the ceiling allows: 1 pp of ITT uplift delivered
    through a 3.6% exposure rate means a 28 pp effect on the exposed, which cannot vary much
    *upwards* before the outcome probability hits 1, so the effect-when-seen can never
    dominate exposure probability as a source of variation at Criteo's rates. EXPOSURE_COEFS
    was chosen against this number (measured 0.66), not against any estimate.
    """
    s6b = sim.s6b_decoupling()
    print("s6b decoupling:", s6b)
    assert s6b["captured_by_exposure"] < 0.75, s6b
    assert s6b["rate_true_oracle"] - s6b["rate_true_exposure"] > 5e-4, s6b

    a = sim.generate("exposure_only", seed=sim.SEED, n=200_000)
    captured_s6a = rate_mod.rate(a["q"], a["tau"], "qini") / rate_mod.rate(a["tau"], a["tau"], "qini")
    print("s6a captured by exposure:", captured_s6a)
    assert captured_s6a > 0.999


def test_unknown_scenario_raises():
    with pytest.raises(ValueError):
        sim.generate("nope", seed=1, n=10)


def test_qini_rank_weights_reproduce_rate_qini():
    """The SE rests on RATE-Qini being mean_j(b_j * s_(j)); check it against upl.rate."""
    rng = np.random.default_rng(11)
    for n in (7, 50, 501):
        priority = rng.normal(size=n)
        scores = rng.normal(size=n)
        order = np.argsort(-priority, kind="stable")
        b = sim.qini_rank_weights(n)
        got = float(np.mean(b * scores[order]))
        assert np.isclose(got, rate_mod.rate(priority, scores, "qini"), atol=1e-12)

    # and via the per-row rank map that evaluate_once uses
    priority = rng.normal(size=400)
    scores = rng.normal(size=400)
    per_row = sim.qini_rank_weights(400)[sim._ranks(priority)]
    assert np.isclose(float(np.mean(per_row * scores)),
                      rate_mod.rate(priority, scores, "qini"), atol=1e-12)


def test_analytic_se_matches_a_row_bootstrap():
    """The influence-function SE should match a bootstrap over rows (iid, singleton clusters).

    The simulation has no clusters, so the plan's cluster bootstrap degenerates to a row
    bootstrap; 20 seeds x 6 scenarios x B=500 would cost far more than it buys, so sim.py
    uses the analytic form. This test is what justifies that substitution.
    """
    rng = np.random.default_rng(3)
    n = 4000
    priority = rng.normal(size=n)
    scores = priority * 0.3 + rng.normal(size=n)

    analytic = sim._se_from_contributions(sim.qini_rank_weights(n)[sim._ranks(priority)] * scores)

    resamples = boot.cluster_bootstrap(np.arange(n), B=200, seed=9)
    booted, _ = boot.boot_se(lambda p, s: rate_mod.rate(p, s, "qini"), resamples, priority, scores)

    assert 0.8 < analytic / booted < 1.25, (analytic, booted)


def _bugcheck_fixture_rows(seed, ate_true=sim.ATE, treated_share=sim.TREATED_SHARE,
                            exposure_rate=sim.EXPOSURE_RATE, cf_true=0.0007, exp_true=0.0017,
                            oracle_true=0.00283, corrupt_delta_exp_true=False):
    shared = dict(scenario="exposure_effect", seed=seed, n_total=200000, n_train=100000,
                  n_eval=100000, delta_exp=cf_true - exp_true, delta_exp_se=0.0007,
                  delta_exp_true=(999.0 if corrupt_delta_exp_true else cf_true - exp_true),
                  ate_est=ate_true, ate_true=ate_true, treated_share=treated_share,
                  visit_rate=0.047, exposure_rate_treated=exposure_rate)
    trues = {"causal_forest": cf_true, "exposure": exp_true, sim.ORACLE: oracle_true,
             "t_learner": cf_true, "class_transform": cf_true, "response": cf_true, "random": 0.0}
    return [dict(shared, ranker=name, rate_qini=val, rate_qini_se=0.0005, rate_qini_true=val)
            for name, val in trues.items()]


def test_bugcheck_s6b_reports_no_bug_on_a_clean_fixture(tmp_path):
    """A fixture shaped like the real n=200k CSVs, oracle genuinely ahead of exposure on every
    seed and ground truth at design: bugcheck_s6b must say "no bug" (the power gap, if any,
    lives in cf_true < exp_true, which this function does not judge)."""
    rows = []
    for seed in range(5):
        rows.extend(_bugcheck_fixture_rows(seed))
    path = tmp_path / "fixture.csv"
    import pandas as pd
    pd.DataFrame(rows).to_csv(path, index=False)

    report = sim.bugcheck_s6b(path)
    assert report["bug_found"] is False
    assert report["ground_truth_ok"] is True
    assert report["oracle_beats_exposure_every_seed"] is True
    assert report["max_recompute_diff"] < 1e-9


def test_bugcheck_s6b_catches_a_stale_delta_exp_true_column(tmp_path):
    rows = []
    for seed in range(5):
        rows.extend(_bugcheck_fixture_rows(seed, corrupt_delta_exp_true=True))
    path = tmp_path / "fixture.csv"
    import pandas as pd
    pd.DataFrame(rows).to_csv(path, index=False)

    report = sim.bugcheck_s6b(path)
    assert report["bug_found"] is True
    assert report["max_recompute_diff"] > 1.0


def test_bugcheck_s6b_catches_oracle_not_beating_exposure(tmp_path):
    """If the oracle (known tau) did not beat the fitted exposure ranker, S6b's design itself
    would be unsound -- a different conclusion from "the fitted forest is underpowered"."""
    rows = []
    for seed in range(5):
        rows.extend(_bugcheck_fixture_rows(seed, exp_true=0.01))  # exposure "true" above oracle
    path = tmp_path / "fixture.csv"
    import pandas as pd
    pd.DataFrame(rows).to_csv(path, index=False)

    report = sim.bugcheck_s6b(path)
    assert report["bug_found"] is True
    assert report["oracle_beats_exposure_every_seed"] is False


def test_bugcheck_s6b_on_the_real_t5b_n200k_run():
    """The actual check: run bugcheck_s6b against the real
    s1_n200k_exposure_effect.csv. No bug -- ground truth matches design, the oracle beats the
    fitted exposure ranker on every one of the 20 seeds, and delta_exp_true reconciles exactly;
    the negative Delta_exp is the already-documented power gap (results/sim_report.md), not a
    defect in this CSV or in bugcheck_s6b's own arithmetic."""
    from pathlib import Path

    path = Path("results/sim/s1_n200k_exposure_effect.csv")
    if not path.exists():
        pytest.skip("the n=200k CSV is not present in this checkout")

    report = sim.bugcheck_s6b(path)
    assert report["bug_found"] is False, report
    assert report["ground_truth_ok"] is True, report
    assert report["oracle_beats_exposure_every_seed"] is True, report
    assert report["max_recompute_diff"] < 1e-9, report
    assert report["causal_forest_true_mean_measured"] < report["exposure_true_mean_measured"], report

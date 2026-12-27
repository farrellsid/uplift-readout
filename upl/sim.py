"""Known-truth simulations (plan menu S1; expectations in plan §2 "Simulation expectations").

Six scenarios at Criteo-like rates, where tau(x) is known exactly, so the whole measurement
chain -- learner, AIPW score, RATE-Qini, Delta_exp -- can be checked against an answer nobody
had to estimate. The pre-registered expectations this feeds (checked in `upl.simreport`, not here) are:

  * **null**: "beats random" in no more than 2 of 20 seeds;
  * **exposure_only** (S6a): Delta_exp < 0, because exposure is a far less noisy target than
    visit uplift when the ad's effect on a user who sees it is constant;
  * **exposure_effect** (S6b): Delta_exp > 0, because exposure alone cannot see the second
    direction along which the effect varies.

Design (all six scenarios share one skeleton; only the outcome model changes)
----------------------------------------------------------------------------
x ~ N(0, I_12). Treatment t ~ Bernoulli(0.85), independent of x, so the propensity is KNOWN
(0.85) and is the one AIPW uses -- the simulation is about the ranking machinery, not about
propensity estimation. The baseline visit probability p0(x) = expit(b0 + 0.5 x0 + 0.3 x1 +
0.2 x2) is calibrated so E[p0] = 3.83% (Criteo's control visit rate, run r013). Exposure, in
every scenario, is s ~ Bernoulli(q(x)) for treated rows only, with q(x) = expit(c0 + 0.6 x3 +
0.4 x4) calibrated to E[q] = 3.6% (Criteo's measured exposure rate among treated, run r016).
The design ATE is 1 pp in every scenario except null, giving an overall visit rate of about
4.7%. Exposure is one-sided: a control row is never exposed.

  | scenario        | effect of treatment on a treated row                                  |
  |-----------------|-----------------------------------------------------------------------|
  | null            | 0                                                                     |
  | constant        | 0.01                                                                  |
  | smooth          | 0.01 (1 + 0.9 tanh(0.8 x0 + 0.6 x1 - 0.5 x2))                         |
  | skewed          | 0.01 exp(1.2 x0 - 0.72): right-skewed, a small group gains most       |
  | exposure_only   | delta if the row is exposed, delta = 0.01/0.036 constant (S6a)        |
  | exposure_effect | delta(x) = 2 (0.01/0.036) expit(3 (0.8 x5 + 0.6 x6)) if exposed       |

Every heterogeneous shape has an exactly known mean -- odd (tanh), exact-mean log-normal
(exp(a z - a^2/2)), or symmetric logistic (E[expit(kZ)] = 1/2) -- so E[tau] is the design ATE
exactly, not approximately, and the unit tests can check the generated ATE against it. In S6b
the effect modifier uses x5, x6 while exposure uses x3, x4: "a different direction"
(independent under N(0, I)). That is what makes the exposure ranker insufficient there and
sufficient in S6a, where tau(x) = q(x) delta is a monotone function of exposure probability
alone. How *far* from sufficient is a free parameter, set by ``s6b_decoupling`` (a property of
the generator, measured without fitting anything) rather than by any estimate.

``tau`` is stored as the exact conditional ITT effect of the generated data,
E[y | t=1, x] - E[y | t=0, x], after the probability clip, so the "true" RATE is the truth for
the data actually drawn.

A measured caveat on S6b (`python -m upl.sim design`)
----------------------------------------------------
In S6b an uplift ranking genuinely can beat exposure: ranking by the known tau is worth
RATE-Qini 0.0028 against 0.0019 for ranking by the known q. But a causal forest *fitted* on
10,000 rows (half of the plan's n = 20,000) recovers only about 20% of that ceiling, while the
exposure ranker recovers about 54% of it from a far easier classification problem -- so the
fitted Delta_exp comes out negative, not positive, at the planned simulation size. At 50,000
training rows the forest reaches about 49%. The expectation is therefore a question about the
simulation's size, not about the scenario's design, and the simulation readout has to check
whether it survives.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import KFold

from upl import learners as learners_mod
from upl.aipw import aipw_scores
from upl.publish import check_table
from upl.rate import rate

SEED = 20261222
N_FEATURES = 12
TREATED_SHARE = 0.85  # known propensity; AIPW uses this value, not an estimate
CONTROL_VISIT_RATE = 0.0383  # Criteo visit_rate_c (results/experiments.csv r013)
EXPOSURE_RATE = 0.036  # Criteo exposure_rate_t (r016); plan §6 "3.6% one-sided exposure"
ATE = 0.01  # plan: ITT uplift about 1 pp
N_FOLDS = 5  # plan §2: "Nuisance models are cross-fitted (5 folds)"

# Feature loadings. Baseline, exposure and effect-modification deliberately use disjoint
# features so the three rankings are distinguishable (except where a scenario ties them).
BASE_COEFS = {0: 0.5, 1: 0.3, 2: 0.2}
# Exposure dispersion. The 3.6% exposure *rate* is Criteo's, measured (r016); how strongly
# exposure probability varies with x is not pinned by the plan or by anything in the data, and
# it decides whether S6a and S6b are distinguishable at all. sigma = 0.72 on the logit scale
# (q runs from about 1.3% to 14%) is the setting that keeps both corners honest: in S6a
# exposure still claims 100% of the achievable targeting gain, while in S6b it claims only
# about 66%, leaving a real gap for an uplift ranking to win. See `s6b_decoupling`.
EXPOSURE_COEFS = {3: 0.6, 4: 0.4}
SMOOTH_COEFS = {0: 0.8, 1: 0.6, 2: -0.5}
EFFECT_COEFS = {5: 0.8, 6: 0.6}  # unit variance by construction (0.8^2 + 0.6^2 = 1)
HET_AMPLITUDE = 0.9  # tau spans +-90% of its mean in `smooth`
SKEW_A = 1.2  # log-normal slope in `skewed`; mean is exact for any a
# S6b: the effect on an exposed user is 2 * DELTA_EXPOSED * expit(slope * z). E[expit(slope Z)]
# is exactly 0.5 for any slope (expit(u) + expit(-u) = 1 and Z is symmetric), so the design ATE
# stays exactly 1 pp, the effect stays positive and is capped at 2 * DELTA_EXPOSED (about 56 pp,
# so the outcome probability never hits the 1.0 ceiling and nothing is clipped away). The slope
# is set by the design rule in `s6b_decoupling` below.
EFFECT_LOGIT_SLOPE = 3.0

SCENARIOS = ("null", "constant", "smooth", "skewed", "exposure_only", "exposure_effect")
EXPOSURE_SCENARIOS = ("exposure_only", "exposure_effect")
ORACLE = "oracle"  # tau itself as the priority: the best any ranker could do

OUT_COLUMNS = [
    "scenario", "seed", "n_total", "n_train", "n_eval", "ranker",
    "rate_qini", "rate_qini_se", "rate_qini_true",
    "delta_exp", "delta_exp_se", "delta_exp_true",
    "ate_est", "ate_true", "treated_share", "visit_rate", "exposure_rate_treated",
]


# --------------------------------------------------------------------------------------
# design calibration
# --------------------------------------------------------------------------------------

def _index(X: np.ndarray, coefs: dict) -> np.ndarray:
    out = np.zeros(len(X))
    for j, c in coefs.items():
        out += c * X[:, j]
    return out


def _sigma(coefs: dict) -> float:
    return float(np.sqrt(sum(c * c for c in coefs.values())))


def _calibrate_intercept(sigma: float, target: float, nodes: int = 80) -> float:
    """Solve E[expit(b + sigma Z)] = target for b, Z ~ N(0, 1).

    Gauss-Hermite quadrature plus bisection: deterministic and accurate to machine precision,
    so the design rates (3.83% baseline, 3.6% exposure) are exact properties of the
    generator rather than something that has to be re-measured per seed. A Monte Carlo
    calibration would make the design depend on a calibration seed.
    """
    x, w = np.polynomial.hermite.hermgauss(nodes)
    z = np.sqrt(2.0) * x
    weight = w / np.sqrt(np.pi)

    def mean_at(b: float) -> float:
        return float(np.sum(weight * expit(b + sigma * z)))

    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mean_at(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


BASE_INTERCEPT = _calibrate_intercept(_sigma(BASE_COEFS), CONTROL_VISIT_RATE)
EXPOSURE_INTERCEPT = _calibrate_intercept(_sigma(EXPOSURE_COEFS), EXPOSURE_RATE)
# Effect on a user who actually sees the ad. 1 pp of ITT uplift delivered through a 3.6%
# exposure rate implies a large effect on the exposed: that is Criteo's arithmetic, not a
# modelling choice, and it is why exposure is such a strong target in S6a.
DELTA_EXPOSED = ATE / EXPOSURE_RATE


def effect_on_treated(scenario: str, X: np.ndarray) -> np.ndarray:
    """The treated-arm effect each row would get *if* the nudge reached it.

    For the four direct scenarios that is tau(x) itself; for S6a/S6b it is the effect on a
    user who sees the ad, which only lands on the rows that are actually exposed.
    """
    if scenario == "null":
        return np.zeros(len(X))
    if scenario == "constant":
        return np.full(len(X), ATE)
    if scenario == "smooth":
        return ATE * (1.0 + HET_AMPLITUDE * np.tanh(_index(X, SMOOTH_COEFS)))
    if scenario == "skewed":
        return ATE * np.exp(SKEW_A * X[:, 0] - 0.5 * SKEW_A ** 2)
    if scenario == "exposure_only":
        return np.full(len(X), DELTA_EXPOSED)
    if scenario == "exposure_effect":
        return 2.0 * DELTA_EXPOSED * expit(EFFECT_LOGIT_SLOPE * _index(X, EFFECT_COEFS))
    raise ValueError(f"unknown scenario: {scenario!r}")


def s6b_decoupling(seed: int = SEED, n: int = 200_000) -> dict:
    """How much of the achievable targeting gain the exposure ranking leaves on the table.

    S6b only *is* S6b if ranking by exposure probability is materially wrong -- otherwise it
    is S6a with a wobble, and Delta_exp > 0 could never be expected however good the learner.
    This measures that property of the generator alone: RATE-Qini computed on the known tau,
    ranking by the known q(x), against ranking by tau itself (the ceiling). No model is fitted
    and no estimate is involved, so EFFECT_LOGIT_SLOPE can be set by this number without
    tuning anything towards a result.
    """
    data = generate("exposure_effect", seed=seed, n=n)
    tau, q = data["tau"], data["q"]
    by_exposure = rate(q, tau, "qini")
    ceiling = rate(tau, tau, "qini")
    return {
        "rate_true_exposure": float(by_exposure),
        "rate_true_oracle": float(ceiling),
        "captured_by_exposure": float(by_exposure / ceiling),
    }


def bugcheck_s6b(csv_path: Path = Path("results/sim/s1_n200k_exposure_effect.csv")) -> dict:
    """Is S6b's n=200,000 Delta_exp failure a bug, or the power limitation already
    documented getting worse (not better) with more data?

    Pure diagnostics over the already-computed CSV -- no model is refit. Three checks:
      1. ground truth at this n (mean ate_true/treated_share/exposure_rate_treated across the
         20 seeds) matches the generator's design constants, cross-checked against
         ``s6b_decoupling``'s generator-only truth (no fitting involved on either side);
      2. the oracle ranking (the known tau) beats the *fitted* exposure ranker's true RATE-Qini
         on every seed -- if it didn't, the scenario's design would be unsound, not the learner;
      3. the CSV's ``delta_exp_true`` column exactly equals
         ``rate_qini_true[causal_forest] - rate_qini_true[exposure]`` for every seed (catches a
         stale or mismatched column, not a modelling issue).
    A bug is any of the three failing; "no bug" means the failure is the already-documented
    power gap, now measured at this size.
    """
    df = pd.read_csv(csv_path)
    truth = s6b_decoupling(n=200_000)  # generator-only; independent of this CSV

    pivot = df.pivot(index="seed", columns="ranker", values="rate_qini_true")
    recomputed_delta_exp_true = pivot["causal_forest"] - pivot["exposure"]
    stored_delta_exp_true = df.groupby("seed")["delta_exp_true"].first()
    max_recompute_diff = float((recomputed_delta_exp_true - stored_delta_exp_true).abs().max())

    oracle_minus_exposure = pivot[ORACLE] - pivot["exposure"]
    oracle_beats_exposure_every_seed = bool((oracle_minus_exposure > 0).all())

    ate_true_mean = float(df.groupby("seed")["ate_true"].first().mean())
    treated_share_mean = float(df.groupby("seed")["treated_share"].first().mean())
    exposure_rate_mean = float(df.groupby("seed")["exposure_rate_treated"].first().mean())
    ground_truth_ok = (
        abs(ate_true_mean - ATE) < 0.001
        and abs(treated_share_mean - TREATED_SHARE) < 0.005
        and abs(exposure_rate_mean - EXPOSURE_RATE) < 0.003
    )

    bug_found = not (ground_truth_ok and oracle_beats_exposure_every_seed and max_recompute_diff < 1e-9)
    return {
        "bug_found": bug_found,
        "ground_truth_ok": ground_truth_ok,
        "oracle_beats_exposure_every_seed": oracle_beats_exposure_every_seed,
        "max_recompute_diff": max_recompute_diff,
        "ate_true_mean": ate_true_mean,
        "treated_share_mean": treated_share_mean,
        "exposure_rate_mean": exposure_rate_mean,
        "oracle_true_mean_measured": float(pivot[ORACLE].mean()),
        "exposure_true_mean_measured": float(pivot["exposure"].mean()),
        "causal_forest_true_mean_measured": float(pivot["causal_forest"].mean()),
        "s6b_rate_true_oracle_design": truth["rate_true_oracle"],
    }


def generate(scenario: str, seed: int, n: int) -> dict:
    """Draw one simulated trial. Returns X, t, y, exposure, tau (true CATE) and p0.

    The same seed gives the same x, t, exposure and outcome uniforms in every scenario
    (common random numbers): only the outcome model changes, so scenarios are paired and the
    comparison between them carries no population noise.
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario: {scenario!r} (expected one of {SCENARIOS})")

    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, N_FEATURES))
    t = (rng.random(n) < TREATED_SHARE).astype(np.int8)
    q = expit(EXPOSURE_INTERCEPT + _index(X, EXPOSURE_COEFS))
    exposure = ((rng.random(n) < q) & (t == 1)).astype(np.int8)
    u = rng.random(n)

    p0 = expit(BASE_INTERCEPT + _index(X, BASE_COEFS))
    delta = effect_on_treated(scenario, X)

    if scenario in EXPOSURE_SCENARIOS:
        realised = np.where(exposure == 1, delta, 0.0)
        # E[y | t=1, x] averages over exposure, and the clip applies to the exposed branch.
        tau = q * (np.clip(p0 + delta, 0.0, 1.0) - p0)
    else:
        realised = np.where(t == 1, delta, 0.0)
        tau = np.clip(p0 + delta, 0.0, 1.0) - p0

    p = np.clip(p0 + realised, 0.0, 1.0)
    y = (u < p).astype(np.int8)

    return {"X": X, "t": t, "y": y, "exposure": exposure, "tau": tau, "p0": p0, "q": q}


def design_ate(scenario: str) -> float:
    """The ATE the scenario is designed to have (what the unit tests check against)."""
    return 0.0 if scenario == "null" else ATE


# --------------------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------------------

def crossfit_nuisance(X, t, y, folds: int = N_FOLDS, seed: int = SEED):
    """Out-of-fold mu0(x) = E[y|x,T=0] and mu1(x) = E[y|x,T=1], LightGBM at defaults.

    Cross-fitting (plan §2) keeps each row's nuisance prediction out of its own fit, so the
    AIPW score is not biased towards the fitted outcome model.
    """
    X = np.asarray(X, dtype=np.float64)
    t = np.asarray(t).astype(int)
    y = np.asarray(y).astype(int)
    n = len(X)

    mu0 = np.zeros(n)
    mu1 = np.zeros(n)
    kf = KFold(n_splits=folds, shuffle=True, random_state=int(seed) % (2 ** 31))
    for fit_idx, out_idx in kf.split(X):
        Xf, tf, yf = X[fit_idx], t[fit_idx], y[fit_idx]
        m1 = learners_mod.fit_classifier(Xf[tf == 1], yf[tf == 1], seed)
        m0 = learners_mod.fit_classifier(Xf[tf == 0], yf[tf == 0], seed)
        mu1[out_idx] = m1.proba1(X[out_idx])
        mu0[out_idx] = m0.proba1(X[out_idx])
    return mu0, mu1


def qini_rank_weights(n: int) -> np.ndarray:
    """Per-rank weights b_j with RATE-Qini == mean_j(b_j * score_(j)).

    RATE-Qini is a *linear* functional of the scores once the ranking is fixed:
        RATE = (1/n^2) sum_j (n - j + 1) s_(j) - mean(s) (n + 1) / (2n)
    so b_j = [(n - j + 1) - (n + 1)/2] / n. Checked against upl.rate.rate in
    tests/unit/test_sim.py.
    """
    j = np.arange(1, n + 1, dtype=float)
    return ((n - j + 1.0) - (n + 1.0) / 2.0) / n


def _ranks(priority: np.ndarray) -> np.ndarray:
    """Rank of each row (0 = targeted first), with upl.rate's stable tie-breaking."""
    order = np.argsort(-np.asarray(priority), kind="stable")
    out = np.empty(len(order), dtype=np.int64)
    out[order] = np.arange(len(order))
    return out


def _se_from_contributions(contrib: np.ndarray) -> float:
    """Influence-function SE for a statistic written as mean_i(contrib_i).

    What it conditions on, so the readout reads it correctly: the ranking (fitted on the other half)
    and the cross-fitted nuisance models are taken as given, exactly as grf's
    ``rank_average_treatment_effect`` does. So it is the sampling SE of the evaluation half,
    not a refit-to-refit spread (that is extension X1). Simulated rows are iid, so the plan's
    cluster bootstrap degenerates to a row bootstrap, which this matches to within a few
    percent (tests/unit/test_sim.py::test_analytic_se_matches_a_row_bootstrap); the real-data
    path keeps the bootstrap, because there the clusters are real.
    """
    n = len(contrib)
    return float(np.std(contrib, ddof=1) / np.sqrt(n))


def evaluate_once(scenario: str, seed: int, n: int, folds: int = N_FOLDS) -> list:
    """Fit every ranker on half, score the other half, return one row dict per ranker.

    The halves are the first and second n/2 rows: the rows are iid by construction, so a
    shuffle would only add a second source of seed-dependence for nothing.
    """
    data = generate(scenario, seed, n)
    n_train = n // 2
    tr = np.arange(n_train)
    ev = np.arange(n_train, n)

    X, t, y, s, tau = data["X"], data["t"], data["y"], data["exposure"], data["tau"]

    priorities = {}
    for name, ranker in learners_mod.build_rankers(seed).items():
        ranker.fit(X[tr], t[tr], y[tr], exposure=s[tr], propensity=TREATED_SHARE)
        priorities[name] = np.asarray(ranker.predict(X[ev]), dtype=float)
    priorities[ORACLE] = tau[ev].astype(float)

    mu0, mu1 = crossfit_nuisance(X[ev], t[ev], y[ev], folds=folds, seed=seed)
    scores = aipw_scores(y[ev], t[ev], mu0, mu1, TREATED_SHARE)
    tau_ev = tau[ev]

    n_eval = len(ev)
    b = qini_rank_weights(n_eval)
    per_row = {name: b[_ranks(p)] for name, p in priorities.items()}

    rates, ses, trues = {}, {}, {}
    for name, p in priorities.items():
        rates[name] = rate(p, scores, "qini")
        trues[name] = rate(p, tau_ev, "qini")
        ses[name] = _se_from_contributions(per_row[name] * scores)

    # Delta_exp is paired: the same AIPW score enters both terms, only the rank weight
    # differs, so its SE comes from the per-row difference (the paired-bootstrap analogue).
    d_contrib = (per_row["causal_forest"] - per_row["exposure"]) * scores
    delta_exp = float(np.mean(d_contrib))
    delta_exp_se = _se_from_contributions(d_contrib)
    delta_exp_true = trues["causal_forest"] - trues["exposure"]

    shared = {
        "scenario": scenario,
        "seed": int(seed),
        "n_total": int(n),
        "n_train": int(n_train),
        "n_eval": int(n_eval),
        "delta_exp": delta_exp,
        "delta_exp_se": delta_exp_se,
        "delta_exp_true": float(delta_exp_true),
        "ate_est": float(np.mean(scores)),
        "ate_true": float(np.mean(tau_ev)),
        "treated_share": float(t.mean()),
        "visit_rate": float(y.mean()),
        "exposure_rate_treated": float(s[t == 1].mean()),
    }
    return [
        dict(shared, ranker=name, rate_qini=float(rates[name]),
             rate_qini_se=float(ses[name]), rate_qini_true=float(trues[name]))
        for name in priorities
    ]


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------

def _under_results(out: Path) -> bool:
    try:
        Path(out).resolve().relative_to(Path("results").resolve())
        return True
    except ValueError:
        return False


def _log_scenario(scenario: str, rows: pd.DataFrame) -> None:
    from upl import experiments

    arm = f"sim:{scenario}"
    seeds = rows["seed"].nunique()
    experiments.log_run(arm, f"sim_{scenario}_n_seeds", seeds, "baseline")
    experiments.log_run(arm, f"sim_{scenario}_ate_true", rows["ate_true"].mean(), "baseline")
    experiments.log_run(arm, f"sim_{scenario}_ate_est_mean", rows["ate_est"].mean(), "baseline")
    experiments.log_run(arm, f"sim_{scenario}_delta_exp_mean", rows["delta_exp"].mean(), "baseline")
    for ranker, grp in rows.groupby("ranker", sort=False):
        experiments.log_run(
            arm, f"sim_{scenario}_rate_qini_{ranker}_mean", grp["rate_qini"].mean(), "baseline"
        )


def design_report(seed: int = SEED, n_truth: int = 200_000, power_sizes=(20_000, 100_000)) -> dict:
    """Design diagnostics: is each exposure corner what it claims to be, and can a *fitted*
    forest reach S6b's pre-registered Delta_exp > 0 at the planned simulation size?

    The first two numbers need no model at all (they compare ranking by the known q against
    ranking by the known tau); the power numbers fit one forest per size and report the share
    of the ceiling its fitted ranking is actually worth. Logged so the choice of
    EXPOSURE_COEFS, and the open question about n, are auditable.
    """
    s6b = s6b_decoupling(seed=seed, n=n_truth)
    a = generate("exposure_only", seed=seed, n=n_truth)
    out = {
        "s6a_capture_by_exposure": float(rate(a["q"], a["tau"], "qini") / rate(a["tau"], a["tau"], "qini")),
        "s6b_capture_by_exposure": s6b["captured_by_exposure"],
        "s6b_rate_true_exposure": s6b["rate_true_exposure"],
        "s6b_rate_true_oracle": s6b["rate_true_oracle"],
    }
    for n in power_sizes:
        rows = {r["ranker"]: r for r in evaluate_once("exposure_effect", seed, n)}
        ceiling = rows[ORACLE]["rate_qini_true"]
        out[f"s6b_cf_capture_n{n}"] = float(rows["causal_forest"]["rate_qini_true"] / ceiling)
        out[f"s6b_exposure_capture_n{n}"] = float(rows["exposure"]["rate_qini_true"] / ceiling)
    return out


def run(scenarios, n_seeds: int, n: int, out) -> pd.DataFrame:
    """Run `scenarios` x `n_seeds` seeds at size `n`, write the per-row CSV, return it."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seeds = [SEED + i for i in range(n_seeds)]

    frames = []
    for scenario in scenarios:
        rows = []
        for seed in seeds:
            rows.extend(evaluate_once(scenario, seed, n))
            print(f"  {scenario} seed={seed} done", flush=True)
        frame = pd.DataFrame(rows, columns=OUT_COLUMNS)
        frames.append(frame)
        if _under_results(out):
            _log_scenario(scenario, frame)

    table = pd.concat(frames, ignore_index=True)
    check_table(table)  # no identifying column can reach results/ (the data is synthetic anyway)
    table.to_csv(out, index=False)
    return table


def main(argv) -> int:
    parser = argparse.ArgumentParser(prog="python -m upl.sim")
    sub = parser.add_subparsers(dest="command", required=True)
    runp = sub.add_parser("run", help="run the known-truth scenarios")
    group = runp.add_mutually_exclusive_group(required=True)
    group.add_argument("--scenario", choices=SCENARIOS)
    group.add_argument("--all", action="store_true")
    runp.add_argument("--seeds", type=int, default=1)
    runp.add_argument("--n", type=int, default=20000)
    runp.add_argument("--out", required=True)
    sub.add_parser("design", help="log the generator-only design diagnostics")
    sub.add_parser("bugcheck-s6b", help="check S6b's n=200k failure for a bug (no refit)")
    args = parser.parse_args(argv)

    if args.command == "design":
        from upl import experiments

        report = design_report()
        for metric, value in report.items():
            run_id = experiments.log_run(
                "sim:design", f"sim_design_{metric}", value, "baseline",
                notes=f"seed {SEED}; generator-only unless n in the name",
            )
            print(f"  {run_id} sim_design_{metric} = {value:.4f}")
        return 0

    if args.command == "bugcheck-s6b":
        from upl import experiments

        report = bugcheck_s6b()
        verdict = int(report["bug_found"])
        run_id = experiments.log_run(
            "sim:bugcheck_s6b", "sim_s6b_bugcheck_verdict", verdict, "baseline",
            notes="bounded bug check: 1=bug found, 0=no bug (documented power limitation)",
        )
        print(f"  {run_id} sim_s6b_bugcheck_verdict = {verdict}")
        for metric, value in report.items():
            if metric == "bug_found":
                continue
            run_id = experiments.log_run(
                "sim:bugcheck_s6b", f"sim_s6b_bugcheck_{metric}", value, "baseline",
                notes="bounded bug check",
            )
            print(f"  {run_id} sim_s6b_bugcheck_{metric} = {value}")
        return 0

    scenarios = SCENARIOS if args.all else (args.scenario,)
    print(f"sim: scenarios={list(scenarios)} seeds={args.seeds} n={args.n} -> {args.out}")
    table = run(scenarios, args.seeds, args.n, args.out)
    print(f"wrote {args.out}: {len(table)} rows")
    summary = table.groupby(["scenario", "ranker"], sort=False)[["rate_qini", "rate_qini_true"]].mean()
    print(summary.to_string())
    print("delta_exp means:")
    print(table.groupby("scenario", sort=False)["delta_exp"].mean().to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

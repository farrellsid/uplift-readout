# Pre-registration: Criteo uplift readout (plan §2)

_Criteo panel: subsampled data, not real incrementality; features are anonymous. Data:
Diemert, Betlei, Renaudin & Amini (2018), "A Large Scale Benchmark for Uplift Modeling",
AdKDD & TargetAd workshop, KDD 2018; CC BY-NC-SA 4.0._

**Status.** Draft written by task T8 on 2026-07-16, from
`career-projects/projects/ds-uplift-causal-readout/plans/eval-plan-final.md` §1-§2 and §6 and
planner decisions P1-P14. It becomes the pre-registration only when Farrell commits it to
`plans/preregistration.md` (planner decision P3). Until then `upl.gate.require_preregistered`
raises and nothing in `upl/` may read the test half.

**What this document binds.** Every comparison, metric, estimator, correction and threshold
below is fixed before the test half of the Criteo data is read for the first time. Numbers that
A0 (task T1, T2) measured on the *training* half or on row counts are written in as constants
here, so that no later session can choose them. Any departure from this document after it is
committed is reported as a departure, in the readout, with the reason and the date.

**Enforcement.** The loader of the test half is named `load_test_half`; a locked acceptance test
(`tests/acceptance/test_gate.py`) scans `upl/` and fails if any module naming it does not call
`upl.gate.require_preregistered`. The gate checks that this file is tracked by git and clean.
The gate is never bypassed.

---

## 1. The question and the estimand

**The question.** In Criteo's public ad trial, does any uplift model pick users who gain more
from being bid on than simply picking the users we are most likely to show the ad to?

**Estimand.** The headline is **Δ_exp**: the paired difference in RATE-Qini on `visit` between
the causal forest (named in advance) and an exposure ranker. It uses the held-out half of the
data, AIPW scores, and a cluster bootstrap. A simulation with known answers checks first that
this estimand can come out positive, negative or zero when it should (§6).

**The headline learner is named in advance.** "grf" in the plan is run as **causal forest
(econml's grf implementation, econml 0.17.1)** — `econml.grf.CausalForest`, an honest causal
forest with grf's splitting criterion, in Python (planner decision P2). R's `grf` package is not
installed and is not used; the numpy RATE implementation is therefore validated against the
planner's hand-computed locked tests and against the known-truth simulations (§6), not against
`grf::rank_average_treatment_effect`.

## 2. What each outcome lets us claim (plan §1, copied)

| Outcome | What it lets us claim |
|---|---|
| **Positive** (Δ_exp > 0 after Holm) | In this subsampled dataset, the ad's effect varies across users in ways beyond who gets to see it. |
| **Null** (CI covers 0) | The targeting gain is reproducible by predicting exposure. The CI rules out gains above **[U]** extra visits per 1,000. |
| **Negative** (Δ_exp < 0) | The exposure ranker is the better targeting signal here, and the uplift models add noise. This is the result simulation S6a predicts when exposure drives all the variation. |
| **Mixed** (learners beat random but not exposure, or the result depends on the propensity version) | Reported as is. Pooling is then "not shown immaterial". |

`[U]` is filled from the realised bootstrap CI at the readout; it is not chosen afterwards —
it is whatever the pre-registered P11 upper limit comes out to be.

## 3. Never claimed (plan §1, copied)

- **Real-world lift**, because Criteo subsampled the data to hide it.
- **Anything at the user level**, because there is no user ID.
- **Feature meanings**, because the features are random projections.

Two further standing sentences, from plan §6, are printed wherever the numbers are:

- "Grouping prevents leakage between identical rows but does not identify users, so CIs may be
  too narrow if users recur with different vectors."
- "With an e-hat this flat, AIPW is effectively regression adjustment."

## 4. Fixed for every comparison

| Item | Fixed value |
|---|---|
| Rows | The **test half** of a 50/50 split grouped by feature-vector hash: **6,989,796 rows** (the training half is also 6,989,796; 13,979,592 in total). Split seed 20261222. Run ids r001, r002. |
| Mega-clusters | Feature vectors with more than 1,000 rows go wholly to training. The excluded row share is **mega_excluded_share = 0.0** (r003) — no feature-vector cluster in Criteo v2.1 exceeds 1,000 rows (`cluster_size_share_101_1000 = 0.0`, `cluster_size_share_gt1000 = 0.0`). The plan's "evaluate those clusters separately if the share exceeds 1%" (CORE item A2) is therefore **moot** and is not run. |
| Learners | Trained on a matched **1,000,000-row sample of the training half**, equal for every learner. |
| Metric | **RATE-Qini on AIPW scores**. Nuisance models (mu0, mu1) are cross-fitted, **5 folds**, inside the test half. RATE-Qini is `mean_k (k/n) * TOC_k`; ties keep the original row order (stable sort). |
| RATE implementation | numpy (`upl.rate`), checked against the planner's hand-computed locked tests (`tests/acceptance/test_rate.py`) and against known-truth simulations (§6). The LEAN cut "numpy RATE" means it is *not* checked against R grf. |
| Uncertainty | **Cluster bootstrap over the feature hash, B = 500**, with resamples shared across rankers (so differences are paired). Implemented as per-cluster multinomial weights rather than index arrays, for memory (planner decision P8); a unit test shows the two agree exactly. |
| Tests | Two-sided **z-tests** using the bootstrap standard error (`upl.stats.z_pvalue`). |
| Multiplicity | **Holm-Bonferroni at α = 0.05 over the 9-test family P1-P9** (`upl.stats.holm`). P10-P12 sit outside the family and are reported with CIs. |
| Primary outcome | **visit** (following Diemert et al.). Conversion has about 4.1k control events and is an extension, not run under LEAN. |
| Treatment | **ITT**, with 3.6% one-sided exposure (`exposure_rate_t = 0.03600211`, r016). |

## 5. The pre-registered comparisons (plan §2, table reproduced)

| # | Comparison | Comparator | Expectation / margin |
|---|---|---|---|
| **P1** | **Headline:** Δ_exp = RATE(causal forest) − RATE(exposure ranker) | Exposure ranker: P(exposed \| x, T = 1), fit on treated training rows | None (two-sided) |
| P2-P3 | Δ for the T-learner and for class transformation vs the exposure ranker | Same | None |
| P4-P6 | Causal forest, T-learner and class transformation: RATE ≠ 0 | Random targeting | None |
| P7-P9 | Each uplift learner vs the response ranker, P(visit \| x, treated) | Response ranker | None |
| P10 | Pooling diagnostic. Shift = estimate under logistic e-hat minus estimate under constant e = 0.85, for P1-P9 | - | Equivalence test, two one-sided tests (TOST, 90% CI). The shift counts as "immaterial" only if its CI lies within **±25% of the smallest Holm-family point difference**. Otherwise: "not shown immaterial" |
| P11 | Secondary, outside Holm: **uplift@10% and @30%** in extra visits per 1,000, causal forest vs exposure ranker | - | CI reported |
| P12 | Duplicates: P1-P9 re-run on dedup rows (one per vector, T and outcomes) | - | **Co-reported always. Keep-all is primary** |

The six rankers are exactly those in `upl.learners.RANKERS`, fitted with library defaults:
`causal_forest`, `t_learner`, `class_transform` (the three uplift learners) and `exposure`,
`response`, `random` (the three comparators).

**Class transformation, form fixed.** `z = 1{t == y}` fitted by LightGBM with
inverse-propensity sample weights (`1/e` treated, `1/(1-e)` control), scored as
`tau_hat = 2p − 1`. Under a 50/50 design `tau(x) = 2 P(z = 1 | x) − 1` exactly; under Criteo's
85/15 design the weights restore that identity. Recorded in code as
`ClassTransformation.FORM`.

**Banned.** Any exposed-vs-unexposed comparison of treated users. Exposure is post-treatment.
It is used only to build a ranking a buyer could build without a trial.

## 6. Pre-registered simulation expectations, and what they measured

The known-truth simulation (`upl.sim`, six scenarios: null, constant, smooth, skewed,
exposure-only, exposure+effect) runs at Criteo-like rates and fits the same estimators as the
real analysis. Under LEAN the simulation runs at **n = 20,000** ("grf in the simulations at
n = 20k only"); decision P13 added a re-run of the two exposure scenarios at **n = 200,000**,
and that larger size is the deciding one for S6a and S6b. Full readout:
`results/sim_report.md`; data `results/sim/s1.csv`,
`results/sim/s1_n200k_exposure_only.csv`, `results/sim/s1_n200k_exposure_effect.csv`.

| Expectation (plan §2) | Bar | Measured | Verdict | Run ids |
|---|---|---|---|---|
| **S1 null** (no heterogeneity): "beats random" occurs in no more than 2 of 20 seeds | ≤ 2 of 20 | **2 of 20** seeds have some uplift learner's two-sided z-test of RATE-Qini against 0 significant at α = 0.05 | **PASS** | r189 |
| **S6a** (only exposure varies): **Δ_exp < 0** | mean < 0 | n = 20,000: mean **−0.00076**, 55% of seeds below 0. n = 200,000 (deciding): mean **−0.00155**, **100%** of seeds below 0 | **PASS** at both sizes | r190, r191 (20k); r194, r195 (200k) |
| **S6b** (the ad's effect also varies): **Δ_exp > 0** | mean > 0 | n = 20,000: mean **−0.00024**, 35% of seeds above 0. n = 200,000 (deciding): mean **−0.00105**, **5%** of seeds above 0 | **FAIL** at both sizes | r192, r193 (20k); r196, r197 (200k) |

### 6a. S6b is recorded here as a known limitation, not as a passed bar

This is stated in the pre-registration because it is the honest position to hold *before* the
real data is read, and because a reader is entitled to know which of the three method checks
could not be met.

- **It is not a bug.** A bounded bug check was run (task T6c, Farrell's decision P14):
  `sim_s6b_bugcheck_verdict = 0`, no bug found (r240; diagnostics r241-r250). The ground truth
  at n = 200,000 matches the design (mean `ate_true` 0.01000 vs design 0.01; `treated_share`
  0.85002 vs 0.85; `exposure_rate_treated` 0.03627 vs 0.036); the oracle ranker (ranking by the
  *known* effect) beats the fitted exposure ranker on **every one** of the 20 seeds, so the
  scenario does leave a real gain for an uplift ranking to win; and `delta_exp_true` reconciles
  exactly (max difference 0.0) with the CSV's own per-ranker columns.
- **It is a power limit of the simulation's affordable size.** The simulation fits each learner
  on n/2 rows per seed — 10,000 at n = 20,000, 100,000 at n = 200,000 — against the 1,000,000
  training rows the real C1 fit uses. Capture of the oracle's achievable RATE-Qini ceiling
  (0.00283) in S6b:

  | n | causal forest captures | exposure ranker captures |
  |---|---|---|
  | 20,000 | 13.4% (0.00038) | 41.7% (0.00118) |
  | 200,000 | 23.2% (0.00066) | 59.2% (0.00168) |

  The forest's capture roughly doubles over that range, but predicting exposure is a far easier
  problem (one binary outcome, two driving features) and improves faster, so the *gap* widens
  before it can narrow. At the sizes a laptop-bound simulation can afford, the fitted forest
  cannot beat ranking by exposure in a world where the effect also depends on exposure; the
  oracle can.
- **What this does and does not license.** S1-null and S6a stand as passed checks: the method
  does not manufacture heterogeneity where there is none (S1-null), and Δ_exp does come out
  negative when exposure drives all the variation (S6a). S6b's failure means we have **not**
  demonstrated, in simulation, that this estimand can come out positive at the simulation's
  size. Therefore: **a positive Δ_exp on the real data (P1) is reported with this limitation
  attached**, and the readout says that the positive direction of the estimand was never
  validated at 20k-200k rows, only at the oracle level. A negative or null Δ_exp is unaffected,
  because S6a validated the negative direction.
- **No tuning.** The S6b generator's constants were set against a generator-only statistic with
  no model fitted (task T4 decision, `s6b_decoupling`), and were not revisited after the failure.
  Three alternatives (raise the signal above Criteo-like levels, re-parameterise exposure
  dispersion per scenario, drop S6b to a diagnostic) were rejected and are recorded in
  `factory/projects/uplift/decisions.md`.

## 7. Fixed choices (plan §2, with the A0 numbers written in)

### Propensity (recorded after A0, as the plan requires)

- **Model:** L2-logistic on f0-f11 with isotonic calibration
  (`LogisticRegression(max_iter=1000)` inside `CalibratedClassifierCV(method='isotonic', cv=5)`),
  fit on the full training half.
- **Clipped at the 1st and 99th percentiles of the training-half e-hat:**
  **clip_lo = 0.845897**, **clip_hi = 0.875354** (exactly 0.8458971858024598 and
  0.8753544330596924; r017, r018, also `results/propensity.json`).
- **Treatment AUC = 0.50879** (r019). The plan's §6 constant was "treatment AUC 0.511"; the
  measured value on the training half is 0.5088, i.e. slightly *flatter* than the plan assumed.
- **Readout wording, fixed:** "with an e-hat this flat, AIPW is effectively regression
  adjustment."
- Supporting A0 facts, also fixed: observed `treat_share = 0.8500385` (r013),
  `max_abs_smd = 0.0477` (r021), `srm_pvalue ≈ 1.0` (r020 — a sanity check only, because the
  design share had to be taken from the observed share: no dataset paper text is present in
  `data/raw/`), `visit_rate_t = 0.048579`, `visit_rate_c = 0.038325` (r014, r015).
- **P10's constant-propensity arm uses e = 0.85 exactly**, as the plan states, not the observed
  0.8500385.

### Hyperparameters

- **LEAN: library defaults for every learner, equal budget, zero search.** The defaults are
  therefore part of this pre-registration: econml `CausalForest` (n_estimators = 100,
  honest = True, max_samples = 0.45, min_samples_leaf = 5; only `n_jobs = 4` and `random_state`
  are set), LightGBM (100 trees, 31 leaves, min_child_samples = 20, num_threads = 4),
  `sklearn.KFold(shuffle=True)` for the 5-fold cross-fitting, LightGBM for the cross-fitted
  nuisance models. Seeds are enumerated from 20261222.
- CORE's "20 configurations per LightGBM learner, scored by validation RATE on training-half DR
  scores" is **out of scope** for this pass (planner decision P1). The readout says "library
  defaults, no tuning", which is a statement about the result's ceiling, not an excuse.

### Duplicates

- 1,259,545 exact duplicate rows (9.0% of 13,979,592; r005); 6,175,766 feature-vector clusters
  (r006) in the training half; **79.9% of training-half rows sit in a singleton feature-vector
  cluster** and 20.1% in clusters of 2-10 rows (row-weighted, `cluster_size_share_1 = 0.79863`,
  `cluster_size_share_2_10 = 0.20133`); **2.88% of training-half clusters** span both arms
  (r012, cluster-weighted). Keep-all is primary; the split is grouped by feature-vector hash and the bootstrap
  clusters on it; dedup results are always co-reported (P12).

### Publishing

- Aggregates only; never rows, feature vectors, per-row scores or trained models; no published
  cell under 100; never any id column (`upl.publish.check_table` runs before any table is
  written).
- Every published Criteo number is labelled **"subsampled data, not real incrementality"** and
  cites **Diemert et al., AdKDD 2018 (CC BY-NC-SA 4.0)**. Published aggregates carry
  CC BY-NC-SA in `data/LICENSE`; code is MIT. Treating a portfolio as non-commercial use is a
  judgement call, not legal advice.
- The official ailab.criteo.com link redirects to a dead Azure host; the loader pulls from
  Hugging Face `criteo/criteo-uplift` at revision 2424920019e4 and checks SHA-256
  (`2716e1bf…` csv.gz, `d88944c9…` parquet) before any run. No data is committed.

## 8. Reporting rules fixed in advance

1. **All of P1-P12 are reported**, in this order, whatever the signs. Nothing is dropped for
   being null or negative; the null and negative wordings in §2 are written out above and are
   used verbatim if they apply.
2. **The resume bullet is filled from the result, not chosen.** Plan §5 bullet 1 has a text, a
   null wording and a negative wording already written; the readout fills whichever matches.
3. **Holm-adjusted p-values are printed beside raw ones** for P1-P9, with the family size (9)
   named.
4. **Departures** from this document are listed in the readout under a "Departures" heading,
   with the date and reason, even when they are improvements.
5. **S6b's limitation (§6a) is restated** wherever Δ_exp is reported as positive.

---

_Pre-registration drafted 2026-07-16 (task T8). Criteo panel: subsampled data, not real
incrementality; features are anonymous. Diemert, Betlei, Renaudin & Amini (2018), AdKDD,
CC BY-NC-SA 4.0._

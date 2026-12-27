# How it works

A technical readout of the pipeline behind `results/readout.md`, for someone who wants to check
the method and not only the headline numbers. The code is in `upl/`, the acceptance tests
(hand-computed, not copied from the implementation) are in `tests/acceptance/`, and the unit
tests are in `tests/unit/`.

## 1. The question, twice

The same method runs on two randomised trials, and the question is the same for both: does an uplift model pick people who gain more from a nudge
than the obvious list a buyer could build without running a trial at all?

| | Criteo (ad trial) | Michigan (voter-mailer trial) |
|---|---|---|
| Nudge | being shown an ad | the "Neighbors" mailer |
| Obvious list | users likely to see the ad (exposure ranker) | people likely to vote anyway (likely-voter ranker) |
| Rows | 13,979,592, anonymous features | 344,084, named demographic + vote-history features |
| Outcome | `visit` (binary) | `voted` in the 2006 primary (binary) |
| Headline estimand | Δ_exp = RATE-Qini(causal forest) − RATE-Qini(exposure) | M1 = RATE-Qini(causal forest) − RATE-Qini(likely voters) |

Both trials share one estimator, one uncertainty method and one multiplicity correction; they
differ in population, features, rankers and clustering unit (§5-§6 below).

## 2. Pre-registration as a code gate, not a document that trusts itself

`plans/preregistration.md` (Criteo) and `plans/prereg-michigan.md` (Michigan) are committed to
git *before* the respective test half is read. `upl/gate.py` enforces this directly:
`require_preregistered(repo_root)` / `require_michigan_preregistered(repo_root)` shell out to
`git status --porcelain` and `git ls-files --error-unmatch` on the plan file and raise
`GateClosed` unless it exists, is tracked, and has no uncommitted changes. So I can't
move my own bar after the fact, because editing the plan file re-closes the gate until the edit is committed.

There is also a structural backstop. The loader of a trial's held-out half has to be named
`load_test_half`, and `tests/acceptance/test_gate.py` statically scans every module in `upl/`:
any module whose source contains that name must also call the matching gate function, or the
acceptance suite fails. So no new code path can read the test half without also wiring
in the gate, because the test reads the source text instead of checking whether the gate happens
to run first in practice.

## 3. Data

**Criteo** (`data/raw/criteo-uplift-v2.1.parquet`, SHA-256 checked against
`data/raw/SHA256SUMS.txt` before use): f0-f11 (anonymous double features), `treatment`,
`visit`, `conversion`, `exposure`. No user ID. 1,259,545 rows (9.0%) are exact full-row
duplicates; the split and the bootstrap are grouped by a hash of the 12 feature columns
(6,175,766 clusters in the training half), not by row, so a duplicated row's twin always lands
on the same side of the split and in the same bootstrap cluster. 79.9% of training-half rows sit
in singleton clusters; the largest cluster observed is under 1,000 rows, so the plan's "evaluate
mega-clusters separately above 1%" trigger is never hit (`mega_excluded_share = 0.0`).

**Michigan** (`data/raw/michigan/social_pressure.dta`, SHA-256 checked against
`data/raw/michigan/sha256.txt`): the public Dataverse file, 344,084 people in 180,002
households, five arms (Control, Civic Duty, Hawthorne, Self, Neighbors). `g2004` is loaded
but is constant ("yes" for everyone by the trial's sample definition) and no learner uses it.
`hh_id` and `cluster` (10,000 geographic blocks, assignment unit) are loaded for splitting and
clustering but are never used as model features or published in any table.

**The split** (`upl/split.py`, `grouped_split`, shared by both trials): shuffle groups (feature
hash for Criteo, `hh_id` for Michigan) with a seeded RNG, then walk the shuffled order assigning
whole groups to the test half until the running row count reaches the target fraction. The
accumulation is deterministic instead of a per-group coin flip, because a Bernoulli(0.5)
assignment only matches 50/50 in expectation, while the accumulation lands within one group's
size of the exact target. Seed
20261222 for both trials.

## 4. Propensity, AIPW, RATE-Qini: the shared estimator

**Propensity.** Criteo: `LogisticRegression` on f0-f11 wrapped in
`CalibratedClassifierCV(method="isotonic", cv=5)`, fit on the training half, clipped at the 1st
and 99th percentiles (clip_lo = 0.845897, clip_hi = 0.875354): the design is 85/15 but almost
flat in the features (treatment AUC 0.509), so AIPW is "effectively regression adjustment" here.
Michigan: a constant e = 0.166494 (the realised Neighbors share of the analysis population):
households were randomised, so the design probability is known and does not need to be
estimated; a per-block realised share is reported as a sensitivity.

**AIPW scores** (`upl/aipw.py`): for outcome y, treatment t, cross-fitted outcome models
mu0/mu1 and propensity e,

```
score_i = (mu1_i - mu0_i) + t_i*(y_i - mu1_i)/e_i - (1 - t_i)*(y_i - mu0_i)/(1 - e_i)
```

This is doubly robust: it is unbiased for the ATE if *either* the outcome models or the
propensity is right, without needing both. `mu0`/`mu1` are cross-fitted with LightGBM inside the test half (5-fold
`sklearn.KFold(shuffle=True)` for Criteo, same scheme for Michigan). The fold assignment does
*not* group by feature hash (Criteo) or household (Michigan): a duplicated row or a housemate
can land in a fold whose nuisance model was fit on its twin. This is a pre-registered choice
(changing it would be a departure), and its effect is checked openly: Criteo's P12 re-runs everything
on deduplicated rows with its own cross-fit and the headline moves from -0.001068 to -0.001141,
same sign, same Holm verdict; Michigan's reported standard errors come from the household
bootstrap, which does respect the grouping, even though the cross-fit inside it does not.

**TOC / RATE-Qini** (`upl/rate.py`): rank all units by a ranker's priority score (ties broken by
original row order: a stable sort, matching `grf::rank_average_treatment_effect`'s convention),
then

```
TOC(k) = mean(AIPW score, top k by priority) - mean(AIPW score, everyone)
RATE-Qini = mean_k[ (k/n) * TOC(k) ]
```

RATE-Qini is the Qini-curve-style area under TOC, weighting larger targeted fractions more
heavily than AUTOC (the plain, unweighted average of TOC) would. The plan fixes `qini`; `autoc`
exists in code and is tested but not used in either readout. RATE-Qini against 0 is exactly the
comparison against random targeting: a random ranking's TOC(k) is 0 in expectation for every k.

**Uncertainty: the cluster bootstrap** (`upl/boot.py`). The textbook approach (draw B index
arrays by resampling clusters with replacement, recompute RATE on each) does not fit in memory
at Criteo's scale (B = 500 index arrays over ~7M rows and ~6M clusters). Instead, `boot_weights`
draws per-cluster multinomial counts from one seeded generator and `weighted_rate` recomputes the
*exact* TOC/RATE value from a fixed sort order plus those counts, via a closed form summed only
over `1..max(weight)` instead of over every row. `tests/unit/test_boot_weighted.py` proves this
is exactly equal to materialising the repeated-row array. Michigan's B = 1,000 runs over
households, with a geographic-block bootstrap reported as a sensitivity only (blocks were the
assignment unit but not the analysis unit, so clustering on them is a conservative check and not
the design).

**Two post hoc uses of the same resamples, on Michigan.** The pre-registered budget curve
publishes one interval per list per budget, so a reader comparing two lists has to combine two
separately published margins, which overstates the comparison's own uncertainty, because it
ignores that both lists are scored on the same households. The post hoc step in `upl.mich` (`python -m upl.mich fixpass`) instead
differences two rankings directly on each of the B resamples before taking percentiles, which
gives a paired interval for "causal forest minus likely voters" that is usually narrower than the two
margins added together. The same resamples also fix a second problem: a single random
permutation's RATE-Qini is noisy (its own interval can exclude zero by chance), so the budget
chart's "random" line is drawn at random targeting's expectation (the trial's own ATE, which a
randomly chosen top-k estimates exactly in expectation) instead of from one random draw. The
single pre-registered draw is still published next to it, labelled as what it is.

**Multiplicity.** Two-sided z-tests on the bootstrap standard error (`upl.stats.z_pvalue`),
Holm-Bonferroni (`upl.stats.holm`) at α = 0.05: over a 9-comparison family for Criteo (P1-P9)
and a 3-comparison family for Michigan (M1-M3). Everything outside the named family (Criteo's
P10-P12, Michigan's budget curve and "who got picked" bars) is reported with a CI but not
Holm-corrected, and is labelled secondary in both pre-registrations.

## 5. The rankers

Six for Criteo (`upl/learners.py::RANKERS`), four for Michigan (`upl/mich.py`), all at library
defaults: LEAN's "zero search, equal budget" cut. No hyperparameter is tuned per ranker or per
scenario.

| ranker | definition | used in |
|---|---|---|
| causal forest | econml `CausalForest` at library defaults, without grf's local centering (econml 0.17.1): the same honest-splitting criterion as R's grf, fitted directly on (X, T, Y) with no residualising step first. The plan calls it "grf", but R's grf package is not installed and is not used; a centred `CausalForestDML` variant (grf-style local centering in front of the same forest) is checked post hoc on Criteo and reported in `results/readout.md` | both |
| T-learner | two LightGBM classifiers, P(y=1 \| x, treated) − P(y=1 \| x, control) | both |
| class transformation | `z = 1{t == y}` fit by LightGBM with inverse-propensity sample weights (1/e treated, 1/(1-e) control), scored as τ̂ = 2p − 1: the IPW re-balances Criteo's 85/15 design back to the 50/50 identity the transform assumes | Criteo only |
| exposure ranker | P(exposed \| x, treated), fit on treated training rows: the "who would see the ad anyway" list a buyer could build without a trial | Criteo only |
| response ranker | P(visit \| x, treated) | Criteo only |
| likely-voter ranker | P(voted \| x, Control), fit on Control training rows only: the "who votes anyway" list a campaign could build without a trial | Michigan only |
| random | a random permutation: the floor every ranker has to clear | both |

The simulation (§6) also scores an `oracle` ranker that uses the *known* effect as the priority,
which gives every measured RATE a ceiling to read it against. There is no oracle on real data,
because the real treatment effect is unobserved by definition.

## 6. Validating the estimator before trusting it: the simulation

`upl/sim.py` generates six scenarios (null, constant effect, smooth heterogeneity, skewed
heterogeneity, exposure-only, exposure+effect) at Criteo-like rates (≈3.83% control visit rate,
85/15 treatment split, ≈3.6% one-sided exposure), with one shared population skeleton per seed
(common random numbers across scenarios: only the outcome model changes) so scenario
differences carry no population noise. Every scenario's mean is calibrated to an exact,
quadrature-derived value (80-node Gauss-Hermite plus bisection) instead of a Monte Carlo
estimate, so the unit tests can check the generated data against a known value instead of
another random draw.

Per-seed standard errors are analytic (an influence-function decomposition of RATE-Qini as a
linear functional of the AIPW scores, conditioning on the fixed ranking: the same convention
`grf::rank_average_treatment_effect` uses) instead of a row bootstrap. Rows are i.i.d. in
simulation, so a cluster bootstrap would degenerate into a (far more expensive) row bootstrap for
the same number.
The analytic form is checked against a 200-resample row bootstrap in `tests/unit/test_sim.py`.

Three pre-registered expectations were checked at n = 20,000 (LEAN's cut) and, for the two
exposure scenarios, re-run at n = 200,000 before either real test half was read:

- S1-null: an uplift learner should not "beat random" (two-sided z-test of RATE-Qini
  against 0, α = 0.05) in more than 2 of 20 seeds when there is no heterogeneity. PASS (2/20).
- S6a: Δ_exp should be negative when only exposure probability varies across users (and the
  treatment effect itself doesn't). Exposure is a far less noisy target than visit uplift, so
  ranking by it should RATE-Qini higher. PASS at both sizes, and more cleanly at the larger one (100% of
  seeds below 0 at n = 200,000, vs 55% at n = 20,000).
- S6b: Δ_exp should be positive when the ad's effect *also* varies with x, giving an uplift
  ranker something real to find that exposure alone cannot see. FAIL at both sizes (5% of
  seeds above 0 at n = 200,000). A bounded bug check (`upl.sim.bugcheck_s6b`) found no bug: the
  oracle ranker (ranking by the *known* effect) beats the fitted exposure ranker on every seed at
  both sizes, so the scenario does leave a real, consistently achievable gap; but the fitted
  causal forest captures only 13.4% of that gap at n = 20,000 and 23.2% at n = 200,000, against
  41.7%/59.2% for the fitted exposure ranker: exposure is an easier estimation problem (one
  binary outcome, two driving features), and its advantage grows over the range a laptop-bound
  simulation can afford. Both real analyses fix a learner's training sample at
  1,000,000 rows, 10-100x larger than the simulation's affordable n/2 (10,000-100,000). So
  S6b's failure is about how much simulation compute was available. Both pre-registrations carry
  it as a named limitation that applies only if either headline result comes out *positive*
  (neither did).

  **The pre-registration's own §6a sentence is wrong, though.** It reads "A negative or null
  Δ_exp is unaffected, because S6a validated the negative direction." In S6b, where the effect
  *does* vary beyond exposure, 95% of seeds at n = 200,000 still give a negative Δ_exp
  [run:r197], about as often as in S6a, where exposure drives everything [run:r195]. A negative
  result is therefore roughly as likely in the world the sentence wants to rule out as in the one
  it wants to confirm, so on its own it cannot tell them apart. I left the committed
  pre-registration file as it was; the correction is in `results/readout.md` and
  `results/criteo_readout.md` instead.

## 7. Design-cost diagnostics (independent of the headline results)

`upl/peeking.py`, `upl/design.py`, `upl/costs.py` and `upl/cuped.py` measure properties of the
*design*, not of the treatment effect, and read no test half (none of these four modules appears
in `tests/acceptance/test_gate.py`'s static scan):

- Peeking inflation: a Monte Carlo null simulation (200,000 draws) of checking a two-sided
  z-test at K equally spaced interim looks. A fixed z = 1.96 boundary at every look inflates the
  true false-positive rate well above the nominal 5%; an O'Brien-Fleming boundary
  (`b_j = C·√(k/j)`, with C calibrated by bisection against the same Monte Carlo null, since no
  group-sequential-design package is an approved dependency) holds it near 5% by construction.
  It is run at both an abstract Gaussian rate and Criteo's real binary visit rate and arm sizes,
  and the two agree to within 0.1pp.
- Sample-size costs: the 85/15-vs-50/50 inflation factor (`0.25 / (p(1−p))`), the minimum
  detectable effect at the real test-half arm sizes, and the "exposure dilution" factor: under
  one-sided-noncompliance logic, how many more users an ITT-only design must screen relative to
  an idealised design that only randomises users who would actually be exposed
  (`1/exposure_rate²`), bootstrapped over the training half's feature-hash clusters.
- CUPED: demonstrated on a simulated pre-period covariate only, because Criteo has no timestamp
  and so no real pre-period to adjust on. Variance reduction equals ρ² in the population; the
  simulated value matches to within Monte Carlo noise at n = 200,000.

## 8. Publishing discipline

`upl/publish.py::check_table` runs before any table is written to `results/` or `docs/assets/`:
it rejects tables with a cell under 100, or a column named `hh_id`, `cluster`, `id`,
`feature_hash` or `yob`. `upl.publish.scan` additionally walks every published file after the
fact, checking JSON keys at any depth, CSV columns, and prose text for an under-floor count
beside a people noun. Michigan's "who got picked" tables are deliberately *marginal* (one trait
at a time: vote-history count, age band, household size) and never a cross of them, because many
cells of the full cross would fall under 100 and be suppressed. The two lowest vote-history
bands of the likely-voter list are both withheld under complementary suppression
(`upl.mich.who_got_picked(..., complementary=True)`). Once one cell of a list's trait table is
under the 100-cell minimum, its smallest remaining cell is withheld too, so neither value can be
recovered by subtracting the published cells from the published list size. The JSON records how
much of each list's share that suppression costs (`published_share_covered`).

## 9. The demo page

`upl/demo.py` builds `docs/index.html` and `docs/assets/*.json` from the committed results files
(`results/michigan/michigan_eval.json`, `results/michigan/fixpass.json`, `results/c1_eval.json`,
`results/criteo_readout.md`, `results/design_costs.md`, `results/experiments.csv`): it computes
no new numbers, only reads and re-labels existing ones, and `python -m upl.demo check` fails if
any of those sources has been re-run without a matching `python -m upl.demo build`. The page is
static (no `fetch()`, no network calls: `docs/assets/bundle.js` duplicates the JSON as an inline
script because browsers block `fetch()` from `file://`) and is published with GitHub Pages from
`docs/`; this repository's tooling builds it but does not publish it.

## 10. Module map

| module | role | reads a test half? |
|---|---|---|
| `upl.data`, `upl.split`, `upl.profile` | load, hash-verify, split, descriptive profile | no |
| `upl.propensity` | Criteo propensity model | no (training half only) |
| `upl.michigan` | Michigan verify / replicate / split | no (whole public file, pre-split) |
| `upl.aipw`, `upl.rate`, `upl.boot`, `upl.stats` | shared estimator primitives | n/a (pure functions) |
| `upl.learners` | the six Criteo rankers, shared LightGBM fitting helper | no |
| `upl.sim`, `upl.simreport` | known-truth simulation and its readout | no (synthetic data) |
| `upl.design`, `upl.peeking`, `upl.costs`, `upl.cuped` | design-cost diagnostics | no |
| `upl.c1` | Criteo fit / score / eval: calls `upl.gate.require_preregistered` | yes |
| `upl.mich` | Michigan run: calls `upl.gate.require_michigan_preregistered` | yes |
| `upl.report` | Criteo outcome-category decision | no (reads `upl.c1`'s already-written output) |
| `upl.demo` | builds the local-only demo page from committed results | no |
| `upl.gate`, `upl.publish`, `upl.experiments` | pre-registration gate, publishing checks, run ledger | n/a |

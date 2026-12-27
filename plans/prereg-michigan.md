# Pre-registration addendum: Michigan 2006 voter-mailer trial ("Who gets the letter?")

_A re-analysis of Gerber, Green & Larimer (2008); heterogeneity in this trial was first shown
by Künzel et al. (2019). One primary election, Michigan, August 2006. Aggregates only; no
individual records are shown or re-hosted. Data: Yale Dataverse doi:10.60600/YU/CGMWNW, CC0._

**Status.** Draft written by task T8 on 2026-07-16, from Farrell's decision D2, planner
decisions P4-P7, and the refined design in
`career-projects/impact-pass-2026-12/fable-judge.md` §2.2. It becomes the pre-registration only
when Farrell commits it to `plans/prereg-michigan.md` (planner decision P3). Until then
`upl.gate.require_michigan_preregistered` raises and nothing in `upl/` may read the Michigan
test half.

**Why a separate file.** Michigan is a separate trial with its own population, comparators and
publishing rules. Two gates let the Criteo analysis proceed if this addendum needs another
round, or the other way round (P3).

**Enforcement.** The loader of the Michigan test half is named `load_test_half`; the locked
acceptance test `tests/acceptance/test_gate.py` scans `upl/` and fails if a module naming it
does not call the gate. The gate checks that this file is tracked by git and clean. The gate is
never bypassed.

**This is an addendum, not a replacement.** Everything the Criteo pre-registration fixes about
the *machinery* — RATE-Qini on AIPW scores, 5-fold cross-fitted nuisance models, stable-tie
ranking, Holm at α = 0.05, two-sided z-tests on bootstrap standard errors, aggregates-only
publishing — applies here unchanged. What this file fixes is the population, the features, the
rankers, the comparisons, the clustering unit, and the secondary outputs.

---

## 1. Population and counts (planner decision P4)

**Primary contrast: the Neighbors letter vs Control.** Verified counts from the public file
(task T3, `results/michigan_profile.md`; run ids r022-r082):

| | people |
|---|---|
| Neighbors (the mailer under study) | **38,201** |
| Control (no letter) | **191,243** |
| **Analysis population (Neighbors + Control)** | **229,444** |
| Whole file, all five arms | 344,084 |
| Households, whole file | 180,002 |

The other three mailers (Civic Duty 38,218; Hawthorne 38,204; Self 38,218) are **not** analysed.
Rejected alternatives, with reasons, are in planner decision P4: a four-arm policy comparison
(Farrell killed the multi-letter policy — subgroup CIs would likely cover zero and the framing
carries risk) and pooling the four letters as "any letter" (mixes interventions nobody could
actually send). The Neighbors letter is chosen because it is the letter with the largest
effect, the one the later heterogeneity literature studies, and the one where targeting is a
real question.

**The split.** 50/50, grouped by household (`hh_id`), seed 20261222, using the same locked
`upl.split.grouped_split` the Criteo analysis uses: **n_train = 114,719**, **n_test = 114,725**
people (r081, r082). Grouping by household keeps housemates, whose outcomes are correlated, on
one side of the split.

**Replication already checked (T3), before this file was written.** Turnout by arm on the whole
public file against Gerber, Green & Larimer (2008):

| arm | this repo | published | diff |
|---|---|---|---|
| Control | 0.29664 | 0.297 | −0.036 pp |
| Civic Duty | 0.31454 | 0.315 | −0.046 pp |
| Hawthorne | 0.32237 | 0.322 | +0.038 pp |
| Self | 0.34515 | 0.345 | +0.015 pp |
| **Neighbors** | **0.37795** | **0.378** | **−0.005 pp** |

All five are inside the 0.2 pp tolerance the work order set. The Neighbors-minus-Control
difference is about **+8.1 pp**, which is the quantity the targeting question is about: is that
8.1 pp spread evenly, or is there a subgroup that gains much more?

## 2. The mailer, described (publishing rule 4)

The Neighbors mailer listed the recent primary-election turnout of the recipient **and of their
neighbours**, and told them an updated list would be sent after the election. It is described
and quoted in these words. It is **not** called "shaming" in Farrell's voice; where that
characterisation is relevant it is attributed to the literature. **The trial did not measure
backlash, annoyance or any other harm, and the page says so.** Wording throughout is
non-partisan: no party, candidate or cause is named or implied.

## 3. Unit, ranking and clustering (planner decision P5)

| Item | Fixed value |
|---|---|
| Unit of analysis | **People.** Turnout is measured per person and the published heterogeneity work on this trial is per person. |
| What is ranked | People, by predicted uplift. |
| Headline units | **Extra votes per 1,000 people targeted.** |
| Bootstrap | **Households** (`hh_id`), the unit of random assignment, **B = 1,000**, resamples shared across rankers so that differences are paired. |
| Sensitivity SE | A second standard error clustered on the 10,000 geographic blocks (`cluster`), reported as a sensitivity only. Blocks were used in assignment but are not the unit; over-clustering widens the CIs without a design reason. |
| Secondary, labelled | Ranking **households** (mean predicted uplift of members) and reporting per 1,000 letters, if cheap. It is closer to the real cost but changes the estimand away from the published analyses, so it is never the headline. |
| Propensity | **Constant e = 0.166494**, the realised Neighbors share in the analysis population (38,201 / 229,444). Households were assigned at random, so the design probability is known and need not be estimated. **Sensitivity:** the realised Neighbors share within each geographic block, in place of the constant. Both are reported if they differ in sign or significance for any of M1-M3. *(This choice is the worker's: neither plan §2 nor D2 settles it. The alternative — fitting a logistic e-hat on the features, as Criteo must — was rejected because it would estimate a quantity the design already fixes, and would add variance for nothing.)* |
| Outcome | `voted` in the August 2006 primary, the trial's own outcome. |

## 4. Features and rankers (planner decision P6)

**Features, fixed (8):** `female`, `age_2006`, `hh_size`, `g2000`, `g2002`, `p2000`, `p2002`,
`p2004`.

- `g2004` is **excluded**: it is constant ("yes" for everyone, by the trial's sample
  definition), so it carries no information. The loader keeps it; no learner uses it.
- `hh_id` and `cluster` are **excluded**: they are identifiers, and publishing rule 2 forbids
  keying anything to them.
- No features are added, transformed or selected after this file is committed.

**Rankers, fixed (4):**

| Ranker | Definition |
|---|---|
| **Causal forest** | `econml.grf.CausalForest` — causal forest (econml's grf implementation, econml 0.17.1), library defaults (planner decision P2). |
| **T-learner** | Two LightGBM classifiers: P(voted \| x, Neighbors) − P(voted \| x, Control), library defaults. |
| **"Likely voters"** | P(voted \| x, **Control**), fit on **Control training rows** only. This is what a campaign does without a trial: mail the people most likely to vote. It is the honest comparator here, exactly as the exposure ranker is for Criteo. |
| **Random** | Random targeting: the floor every learner has to clear. |

## 5. Primary comparisons M1-M3, with Holm

Metric: **RATE-Qini on AIPW scores**, computed on the **test half** (114,725 people),
nuisance models cross-fitted 5-fold inside the test half, standard errors from the **B = 1,000
household bootstrap**, two-sided z-tests, **Holm-Bonferroni at α = 0.05 over the three-test
family M1-M3**.

| # | Comparison | Comparator | Expectation / margin |
|---|---|---|---|
| **M1** | **Headline:** Δ_lv = RATE-Qini(causal forest) − RATE-Qini(likely voters) | "Likely voters" ranker | None (two-sided) |
| **M2** | RATE-Qini(causal forest) ≠ 0 | Random targeting | None (two-sided) |
| **M3** | Δ = RATE-Qini(T-learner) − RATE-Qini(likely voters) | "Likely voters" ranker | None (two-sided) |

Raw and Holm-adjusted p-values are both printed, with the family size (3) named. All three are
reported whatever the signs.

## 6. Secondary outputs, outside Holm

### 6a. The budget curve (the demo's main chart, Farrell's D1/D2)

For each budget **k ∈ {5%, 10%, 15%, 20%, 25%, 30%, 35%, 40%, 45%, 50%}** of the test-half
population, and for each of the three lists (**causal forest**, **likely voters**, **random**):

- **Point estimate:** extra votes per 1,000 people targeted = 1,000 × the mean AIPW score of the
  top-k people under that ranking.
- **Interval:** a **95% percentile confidence interval from the B = 1,000 household bootstrap**
  (P5), with resamples shared across the three lists so the three curves are comparable at each k.
- Reported as a table of 30 rows (10 budgets × 3 lists) and as the slider chart. Every k is
  reported; none is chosen after seeing the curve.

This is outside the Holm family and is described as descriptive: the pre-registered test is
M1-M3.

### 6b. "Who got picked" marginal bars at k = 20% (planner decision P7)

At the single budget **k = 20%**, for each of the three lists, three **marginal** tables — one
per trait, **never a cross of them**:

| Trait | Bands |
|---|---|
| Vote-history count (sum of g2000, g2002, p2000, p2002, p2004) | 0, 1, 2, 3, 4, 5 |
| Age band | 18-29, 30-44, 45-64, 65+ |
| Household size | 1, 2, 3+ |

Each table also carries the whole-population column, so a reader can see how each list departs
from the population. **Every table passes `upl.publish.check_table` before it is written: no
cell under 100, and no column named `hh_id`, `cluster`, `id`, `feature_hash` or `yob`.** The
full allowed cross (age × history × size) was rejected: many cells would fall under 100 and be
suppressed, and the marginals tell the same story (P7).

## 7. What each outcome lets us claim

| Outcome | What it lets us claim | What it does not let us claim |
|---|---|---|
| **Positive** (M1 > 0 after Holm) | In this trial, the uplift model picks people who gain more from the letter than the likely-voter list does, by [X ± Y] extra votes per 1,000 at a 20% budget. | Nothing about any other election, letter, or population; nothing causal about *why*. |
| **Null** (CI covers 0) | **"The likely-voter list is as good."** Targeting on predicted uplift did no better than the list a campaign would build anyway, ruling out gains above [U] extra votes per 1,000. The "who got picked" bars still show the two lists pick visibly different people, which is itself the finding. | That there is no heterogeneity — only that we could not show a *targeting* gain over this comparator at this sample size. |
| **Negative** (M1 < 0 after Holm) | The likely-voter list targets better here, and the uplift model adds noise. Reported in the same words as Criteo's negative case. | - |
| **Near-uniform effect** (M2 ≈ 0 with a tight CI, i.e. +8 pp roughly everywhere) | **"This letter works on nearly everyone, so targeting buys little"** — which is still a decision, and a cheaper one: mail broadly or not at all. | That the effect is exactly constant. |

All four wordings are written here, before the test half is read, so that the one that applies
is quoted rather than composed afterwards. Plan §5's rule holds: the null and negative results
are published in the wording given.

**Never claimed, for this trial:** that any model here should be used to decide who receives
political mail; that the results transfer to another election, jurisdiction or mailer; that
individual people were identified or could be (see rule 3); that the trial measured backlash.

## 8. The six publishing rules (Farrell's D2, binding on every page and table)

1. **Never re-host the individual file.** It is downloaded from Dataverse by DOI
   (doi:10.60600/YU/CGMWNW) with a SHA-256 check (`data/raw/michigan/sha256.txt`); it is never
   committed and never republished.
2. **Aggregates only.** No cell under 100. Never `hh_id`, `cluster`, `yob`, or any id. Nothing
   keyed finer than the marginal bands in §6b. Enforced by `upl.publish.check_table`.
3. **No linkage and no re-identification.** No voter file, no external data, no attempt of any
   kind — and this is stated on the page, not just here.
4. **Non-partisan wording.** The Neighbors mailer is described and quoted, never called
   "shaming" in Farrell's voice; the page says that **backlash was not measured** by this trial.
5. **Not a campaign targeting tool.** The page evaluates a published randomised trial. It is
   not offered as, and must not be presented as, a tool for targeting political mail.
6. **The Canada Learning Bond appears only as one line**, after the Michigan trial has been
   named — "the same decision exists here" — never as an opening, and never in a way that
   suggests the data are Canadian.

**Standing label, on every Michigan number:** "A re-analysis of Gerber, Green & Larimer (2008);
heterogeneity in this trial was first shown by Künzel et al. (2019)."

## 9. Reporting rules fixed in advance

1. **M1, M2 and M3 are all reported**, with raw and Holm-adjusted p-values, whatever the signs.
2. **The whole budget curve (all ten k) is reported**, not the best k.
3. The three "who got picked" tables are published **for all three lists**, including random,
   so the comparison is legible.
4. The simulation limitation recorded in the Criteo pre-registration §6a (S6b: the positive
   direction of a Δ-between-rankers estimand was not demonstrated at the simulation's
   affordable size) **applies to M1 as well**, since M1 is the same kind of paired contrast. If
   M1 comes out positive, that limitation is restated beside it. S1-null and S6a, which did
   pass, support the null and negative readings.
5. **Departures** from this document are listed in the readout under a "Departures" heading,
   with the date and the reason, even when they are improvements.
6. The Criteo verdict is shown **beside** the Michigan verdict, with why the two differ (the
   judge's visitor-flow step 4), each under its own label: Criteo's "subsampled data, not real
   incrementality; features are anonymous" and Michigan's re-analysis label above.

---

_Pre-registration addendum drafted 2026-07-16 (task T8). A re-analysis of Gerber, Green &
Larimer (2008); heterogeneity in this trial was first shown by Künzel et al. (2019). One primary
election, Michigan, August 2006. Aggregates only; no individual records are shown or re-hosted._

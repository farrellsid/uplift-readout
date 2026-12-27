# Readout: two pre-registered randomised trials, one method

_Criteo panel: subsampled data, not real incrementality; features are anonymous. There is no user
ID. Data: Diemert, Betlei, Renaudin & Amini (2018), "A Large Scale Benchmark for Uplift Modeling",
AdKDD & TargetAd workshop, KDD 2018; CC BY-NC-SA 4.0. Michigan panel: a re-analysis of Gerber,
Green & Larimer (2008); heterogeneity in this trial was first shown by Künzel et al. (2019).
Aggregates only; no individual records are shown or re-hosted; the Michigan file is never
re-committed._

Organisations pay to send nudges, and much of that money reaches people who would have acted
anyway. The question both trials below were used to answer is narrow and practical: does a
machine-learning uplift model pick better targets than the obvious list a buyer already has?

Two answers, pointing the same way. On Criteo's public ad trial the obvious list wins outright:
ranking users by how likely they are to see the ad beats all three uplift learners, decisively.
On the 2006 Michigan voter-mailer trial the result is a null: the causal forest's list and a
campaign's own "likely voters" list are not distinguishable at this sample size, although they
pick visibly different people. Neither trial shows the model ahead.

This page is the top-level readout. It states what was fixed in advance, gives every result with
the ledger row it was logged under, says what is never claimed, lists every departure, and ends
with a dated list of the claims this write-up has corrected since its first version. The Criteo
working in full is in `results/criteo_readout.md`; the Michigan numbers are in
`results/michigan/`. Design costs are in `results/design_costs.md` and the simulation validation
in `results/sim_report.md`.

Sections marked **post hoc** were computed after the results were known, to answer
questions the pre-registered runs could not. They are labelled wherever they appear, listed under
Departures, logged under `fx_` metric names, and they change no pre-registered estimate, sign,
interval or wording.

## 1. What was pre-registered

Both pre-registrations are committed files in `plans/`, and both were committed before any model
or comparison used either test half. `upl.gate.require_preregistered` and
`require_michigan_preregistered` enforce that in code, and an acceptance test scans `upl/`
so that every module naming `load_test_half` has to call the gate. Both files are kept exactly
as committed; their SHA-256 hashes and commit date are listed in §10.

**Criteo** (`plans/preregistration.md`): the headline Δ_exp = RATE-Qini(causal forest) minus
RATE-Qini(exposure ranker) on AIPW `visit` scores, over the 6,989,796-row test half [run:r002] of
a 50/50 split grouped by feature-vector hash; cluster bootstrap B = 500; Holm-Bonferroni at
α = 0.05 over a 9-test family (P1-P9); a pooling diagnostic (P10), two secondary budgets (P11)
and a duplicate-robustness re-run (P12). Four outcome categories (positive, null, negative,
mixed) were written down with their exact wording before the test half was touched.

**Michigan** (`plans/prereg-michigan.md`): the headline M1 = RATE-Qini(causal forest) minus
RATE-Qini(likely-voter list) on the Neighbors-versus-Control contrast, over a 114,725-person test
half [run:r521] split by household; household bootstrap B = 1,000 [run:r520] over 59,959
households [run:r523]; Holm-Bonferroni at α = 0.05 over a 3-test family (M1-M3); a ten-point
budget curve and three "who got picked" marginal tables, both outside Holm. Four outcome wordings
were written down the same way, plus the six publishing rules that bind every Michigan table.

Both documents fix the machinery identically: RATE-Qini on AIPW scores, 5-fold cross-fitted
nuisance models inside the test half, stable-tie ranking, two-sided z-tests on bootstrap standard
errors, Holm correction, aggregates-only publishing with `upl.publish.check_table` run before any
table is written.

**One cosmetic fact about those files.** Both still open with a status block describing themselves
as drafts that "become the pre-registration only when" they are committed. That commitment
happened: both files are tracked, clean and unchanged since, which is exactly what the gate
checks on every run. They are kept byte for byte as committed, so that the record of what was
fixed in advance cannot be tidied afterwards.

**"Before the test half was read" is a restatement.** The accurate claim is: both
pre-registrations were committed before any model or comparison used either test half. They were
not committed before any number from either file had been seen. For Criteo, the profile and
propensity diagnostics [run:r004-r021] are training-half facts. For Michigan, the arm-level
turnout replication that the addendum §1 requires was computed on the whole public file, test
half included [run:r026-r030], before the addendum existed; it reproduces the published
Control 29.7% and Neighbors 37.8% turnout and is what established that the file is the right one.
Heterogeneity in this trial is also already published (Künzel et al. 2019). Neither fact
threatens M1, and neither is hidden: the proof the gate gives is about models and comparisons,
not about never having looked.

## 2. Criteo ad trial: the pre-registered outcome is NEGATIVE

**Outcome category: NEGATIVE**, `criteo_outcome_category = -1` [run:r519]. Full working, every
table and every sensitivity: `results/criteo_readout.md`. This section summarises it and does not
re-derive it.

Δ_exp = **-0.001068**, 95% CI [-0.001207, -0.000929], z = -15.05, Holm-adjusted p = 1.63e-50 over
the family of 9 [run:r309-r315]. The learner is **econml CausalForest at library defaults,
without grf's local centering**, and that interval is conditional on one fitted model per learner
(see below).

RATE-Qini by ranker: exposure +0.003096 [run:r292] > response +0.003023 [run:r296] > T-learner
+0.002315 [run:r284] > class transformation +0.002138 [run:r288] > causal forest +0.002028
[run:r280], far above random +0.000070 [run:r300-r303], whose CI covers 0. All three uplift
learners beat random targeting decisively (P4-P6, all Holm-significant) and all three lose
decisively to both the exposure ranker (P1-P3) and the response ranker (P7-P9). At a 10% budget
the causal forest is worth +46.1 extra visits per 1,000 (95% CI 43.9 to 48.3) [run:r419, r421,
r422] against +55.2 (95% CI 53.1 to 57.3) for the exposure ranker [run:r423, r425, r426]: the
model loses by 9.1 per 1,000, 95% CI [7.2, 11.0] behind [run:r427-r430]. Holm changes no verdict
in this family, because every raw p is far below the smallest step's threshold; it is reported
because it was pre-registered. The duplicate re-run (P12) keeps every sign and verdict, the
headline moving to -0.001141 [run:r456]. The pooling diagnostic (P10) came out **immaterial**
[run:r373]: the largest 90% CI endpoint of the nine shifts is 9.4e-06, about 5% of the ±0.000177
margin [run:r372, r399-r403].

The category table has one overlap worth naming. The mixed row's first clause, "learners beat
random but not exposure", is literally satisfied here. Negative was chosen over mixed for three
reasons set out in `results/criteo_readout.md` §1, and because that precedence was decided after
the numbers existed it is listed under Departures below rather than presented as a rule.

**What this category lets us claim.** The pre-registered wording for a negative result, quoted
verbatim because the plan's own reporting rule fixes it in advance:

> The exposure ranker is the better targeting signal here, and the uplift models add noise. This
> is the result simulation S6a predicts when exposure drives all the variation.

**The second sentence of that quote does not follow from this number, and this is the
correction.** A negative Δ_exp is about equally likely whether or not the ad's effect varies
beyond exposure, at the sizes this project's simulation could reach, so it cannot support
"exposure drives all the variation". What the result does license, stated post hoc:

> With library defaults and 1M training rows, these fitted uplift learners rank worse than an
> exposure classifier. Our own simulation shows that, at the sizes we could afford (20k-200k),
> this negative result also appears 95% of the time when the effect does vary beyond exposure
> (S6b), so it cannot tell us whether such variation exists.

"Add noise" in the quoted wording means only that the fitted learners rank worse than the
exposure classifier on the same scores. It is not evidence that there is no variation for a
better-fitted model to find. All three learners beat random targeting, so they did find real
signal, just less of it than the simple rule.

**Five post hoc checks, none of which moves the headline.** They are reported in full
in `results/criteo_readout.md` §5, §6, §10 and §11.

| check | what it found | run ids |
|---|---|---|
| The AIPW ATE against the raw difference in visit rates | +0.007496 against +0.010430, a 28% gap of about 14.2 independent-rows SEs: a real adjustment, not a passed sanity check | r909, r912, r917, r918 |
| Cross-fit folds grouped by the feature hash (`GroupKFold(5)`) | AIPW ATE +0.007501, and a paired Δ_exp shift of -7.2e-07 (SE 4.2e-06): fold leakage is not the explanation; what is left is covariate imbalance between the arms | r935, r958, r959 |
| A flexible LightGBM propensity, 2-fold, folds grouped by the feature hash | AUC 0.5101, e spanning 0.4787 to 0.9935 against the pre-registered 0.846 to 0.875, IPW ATE with no outcome model +0.007461, and a paired Δ_exp shift of -9.9e-06: the adjustment comes from the assignment side and the conclusion does not depend on the propensity version | r978, r979, r980, r990, r1025, r1026 |
| 5 seeded refits on fresh 1,000,000-row training samples | fit-to-fit SD of Δ_exp 5.29e-05, about 0.75 of the bootstrap SE; every refit stays negative; a refit forest's priorities correlate with the original at Spearman 0.2647, so the fitted model is close to a different ranking every time it is fitted | r1038, r1049 |
| The same forest with grf-style local centering (`CausalForestDML`) | RATE-Qini +0.002203 and Δ_exp -0.000892, a paired improvement of +0.000176 (SE 6.8e-05): centering helps, and closes about 16% of the gap to the exposure ranker | r1072, r1076, r1082, r1083 |

Two consequences carry into every sentence on this page. First, the missing local centering is a
labelling and quality point about the configuration that was pre-registered, not the explanation
of the headline. Second, every claim here is about *these fitted learners, at library defaults,
on a 1,000,000-row sample*, not about causal forests or T-learners as methods.

## 3. Michigan voter-mailer trial: the pre-registered outcome is NULL

The trial: in the August 2006 Michigan primary, households were randomly assigned to receive a
letter listing the recent primary turnout of the recipient and of their neighbours, or no letter.
This re-analysis uses the Neighbors arm against Control. Mailing, not receipt, is what was
randomised: everyone assigned the letter was mailed it, and receipt was never measured.

The trial's own effect reproduces: the AIPW ATE on the test half is 0.08445, i.e. **8.4
percentage points, or 84.5 extra votes per 1,000 people mailed** [run:r528], against the
published 37.8% versus 29.7% arm turnout (8.1 pp). Test-half turnout is 31.2% [run:r526].

### 3.1 The three pre-registered tests

| # | comparison | estimate | SE | z | p (raw) | p (Holm, 3) | 95% CI | Holm-significant | run ids |
|---|---|---|---|---|---|---|---|---|---|
| **M1 (headline)** causal forest minus likely voters | -0.002188 | 0.001447 | -1.512 | 0.1304 | 0.2609 | [-0.005023, +0.000647] | No | r546-r552 |
| M2 causal forest, RATE ≠ 0 | +0.002519 | 0.001118 | +2.253 | 0.0243 | 0.0728 | [+0.000328, +0.004710] | No | r554-r560 |
| M3 T-learner minus likely voters | +0.001148 | 0.001408 | +0.815 | 0.4150 | 0.4150 | [-0.001612, +0.003907] | No | r562-r568 |

None of the three reaches Holm significance at α = 0.05. Every interval above is conditional on
one fitted model per learner; §3.4 measures the part they leave out.

Applying the four pre-registered outcome rows in order:

| outcome (addendum §7) | condition | holds? |
|---|---|---|
| Positive | M1 > 0 after Holm | No. M1 is negative |
| **Null** | **the CI covers 0** | **Yes. M1's 95% CI is [-0.005023, +0.000647]** |
| Negative | M1 < 0 after Holm | No. M1 is negative but not Holm-significant (p = 0.2609) |
| Near-uniform | M2 ≈ 0 with a tight CI | No. M2's point estimate is +0.002519, which is not near zero |

**Decision: null.** It is the only row whose condition is literally met.

**Near-uniform is a rejected reading, not a second verdict.** It is named here because it is the
next-most-similar row and because an earlier version of the demo page printed its wording, which
was wrong twice over: near-uniform requires M2 itself to sit near zero with a tight interval, and
M2's point estimate is not near zero; and the sentence that accompanied it set the letter's own
effect per 1,000 mailed beside a RATE-Qini area times 1,000, which are different quantities in
different units. Only one row of the pre-registered table can be the reported outcome, and that
row is null.

### 3.2 The outcome wording, filled

The addendum's null wording, quoted verbatim, with its one slot filled:

> The likely-voter list is as good. Targeting on predicted uplift did no better than the list a
> campaign would build anyway, ruling out gains above **about 11 extra votes per 1,000 at a 20%
> budget**. The "who got picked" bars still show the two lists pick visibly different people,
> which is itself the finding.

[U] is filled from the upper limit of the paired difference at a 20% budget: causal forest minus
likely voters, extra votes per 1,000 people targeted, 95% percentile interval from the same
B = 1,000 household resamples as the pre-registered run. The exact value is **+11.28**
[run:r861]; the point estimate is -8.48 [run:r859] and the interval is [-29.45, +11.28]
[run:r860-r861]. The addendum's positive wording fixes that unit ("extra votes per 1,000 at a 20%
budget"), which is why the 20% row is the one that fills the slot. The paired difference itself
is **post hoc**: the pre-registered budget curve carries only per-list intervals, so
the paired contrast was computed after the test half was read, and it is listed under Departures.

**At a small budget the data cannot rule out large gains.** The same paired interval at a 5%
budget runs from -6.14 to **+82.78** extra votes per 1,000 [run:r848-r849]. A null at 20% is not
a null at every budget; it is a statement about the precision available at this sample size.

### 3.3 The random-targeting check, which failed here

For Criteo, the fitted random ranker's RATE-Qini interval covering 0 is reported as the
diagnostic that validates reading "RATE against 0" as "beats random". On Michigan the same check
**fails**, and earlier versions of this page did not say so.

Michigan's single pre-registered random ordering has RATE-Qini -0.002135 [run:r542], SE 0.001027
[run:r543], 95% CI [-0.004147, -0.000122] [run:r544-r545], which excludes zero.

Post hoc, 500 fresh random orderings were scored over the same AIPW scores: their mean
RATE-Qini is +1.24e-05 [run:r891] and their SD is 0.001071 [run:r892], and the pre-registered
ordering sits at the **2.2nd percentile** of them [run:r890] (the percentage of fresh orderings
whose RATE-Qini is strictly below it). So this is an unlucky draw, not a bug in the estimator.
It still has two consequences.

First, **M2's raw interval excluding zero cannot be read as "the forest's ranking is not pure
noise"**, because a fixed random ordering's interval excludes zero here too. What M2 shows is
weak evidence that the forest's ranking beats random, which did not survive the correction that
was committed to in advance, so it is not claimed.

Second, **one random draw is not what random targeting is worth.** Its expected value is the
trial's own ATE expressed per 1,000 targeted, because a randomly chosen top-k has the
population's mean score at any k. That line is **+84.45 extra votes per 1,000, 95% CI
[74.87, 92.86]** [run:r887-r889], and it is flat across every budget (post hoc). The
single pre-registered draw stays in `results/michigan/budget_curve.csv` and in the evaluation
JSON, labelled as what it is: one random ordering, pre-registered, an unlucky draw. Read against
the expectation rather than against that draw, both real lists' advantage over random targeting
shrinks sharply, and at a 5% budget the likely-voter list (73.4 per 1,000) sits below it
altogether. The §3.5 table carries the draw, so read that column against the +84.45 line and not
on its own.

### 3.4 What the intervals cover: 10 seeded refits (post hoc)

Every interval on this page is conditional on one fitted model per learner. The household
bootstrap resamples the test half with the fitted rankings and the cross-fitted scores held
fixed, so it covers test-half sampling and not the variation from refitting a learner. The
pre-registered design fits each ranker exactly once, so that is what its intervals were always
going to cover. This measures the part they leave out: the three fitted rankers were refitted on
the training half under 10 fresh seeds (20261401 to 20261410) and scored against the same fixed
test-half AIPW scores.

| quantity | pre-registered | refit mean | SD | min | max | run ids |
|---|---|---|---|---|---|---|
| M1, causal forest minus likely voters | -0.002188 | -0.002006 | 2.89e-04 | -0.002310 | -0.001456 | r894-r897 |
| M2, causal forest RATE-Qini | +0.002519 | +0.002700 | 2.89e-04 | +0.002397 | +0.003251 | r898-r901 |
| Paired difference at a 20% budget, per 1,000 | -8.48 | -10.42 | 4.88 | -18.23 | -2.81 | r902-r905 |

M1's and M2's SDs are identical because the likely-voter list is a fixed rule with no seed: it
scores the same every time, so all of M1's refit spread is the forest's. The fit-to-fit SD of M1
is about 0.20 of its bootstrap SE (0.001447), so refit variance does not dominate here. Adding
the two in quadrature, which is a rough combination and not a pre-registered interval, gives
about 0.001475 and |z| about 1.48 instead of 1.51: still a null. Every one of the 10 refits keeps
M1 negative and keeps the 20% paired difference negative, so none of them would have produced a
different verdict. This is the honest answer to "your interval describes one fitted forest, not
the method": for Michigan the answer is measured, and it does not change the reading.

### 3.5 The budget curve, and the paired difference beside it

Extra votes per 1,000 people targeted, 95% percentile intervals from the B = 1,000 household
bootstrap with resamples shared across lists. The first three columns are pre-registered; the
last is the post hoc paired contrast between the first two, computed on the same
resamples, which is the thing M1 is actually about and which the pre-registered table could not
show.

| budget k | causal forest | likely voters | random (one pre-registered ordering) | causal forest minus likely voters (post hoc) |
|---|---|---|---|---|
| 5% | 111.0 [78.4, 144.9] | 73.4 [40.6, 107.8] | 65.4 [34.4, 94.3] | +37.60 [-6.14, +82.78] |
| 10% | 99.1 [74.7, 124.1] | 97.6 [73.6, 122.3] | 47.6 [25.8, 69.1] | +1.50 [-27.67, +35.03] |
| 15% | 102.8 [82.2, 122.9] | 104.8 [84.9, 126.4] | 56.3 [37.8, 74.3] | -1.96 [-30.11, +22.18] |
| 20% | 97.0 [77.6, 115.4] | 105.4 [86.2, 124.2] | 72.7 [56.2, 89.3] | -8.48 [-29.45, +11.28] |
| 25% | 94.4 [78.3, 111.9] | 95.9 [79.1, 112.2] | 70.9 [55.6, 86.3] | -1.43 [-18.82, +15.61] |
| 30% | 93.6 [77.9, 109.8] | 96.4 [80.4, 112.3] | 73.8 [60.3, 88.1] | -2.72 [-18.05, +11.78] |
| 35% | 92.0 [78.1, 106.0] | 96.9 [81.7, 111.1] | 78.5 [65.5, 91.1] | -4.86 [-18.74, +8.26] |
| 40% | 90.0 [76.5, 103.1] | 95.8 [81.5, 109.4] | 78.5 [66.0, 90.4] | -5.79 [-18.36, +5.81] |
| 45% | 89.6 [76.2, 102.5] | 95.0 [81.6, 107.6] | 81.2 [70.4, 93.5] | -5.44 [-17.27, +5.45] |
| 50% | 90.4 [77.9, 102.4] | 96.4 [83.9, 108.9] | 80.2 [68.9, 91.6] | -5.96 [-15.90, +4.58] |

Pre-registered per-list rows: r591-r740 (15 ledger rows per budget, in the order causal forest,
likely voters, random). Paired rows: r847-r886. The expected value of random targeting, which is
the line the third column's single draw is a noisy instance of, is +84.45 [74.87, 92.86]
[run:r887-r889] and is the same at every budget.

Every one of the ten paired intervals covers zero. The two non-random lists sit inside each
other's intervals at every budget from 10% on. At the narrowest budget, 5%, the causal forest's
point estimate is the highest of the three and its interval is about as wide as the likely-voter
list's (66.6 against 67.1 points), and the paired upper limit of +82.78 is the sense in which
this null does not rule out a large gain at a small budget. This is the budget-curve picture of
the same null M1.

### 3.6 Who got picked, at a 20% budget

Marginal tables, one trait at a time, never a cross of traits. Each list has 22,945 people
[run:r741] out of a test half of 114,725.

Vote-history count (the sum of five prior elections), share of each list:

| band | population | causal forest | likely voters |
|---|---|---|---|
| 0 | 6.3% [run:r743] | 1.5% [run:r755] | fewer than 100 (suppressed), or too few to publish separately |
| 1 | 7.6% [run:r745] | 4.8% [run:r757] | fewer than 100 (suppressed), or too few to publish separately |
| 2 | 23.5% [run:r747] | 19.2% [run:r759] | 2.0% [run:r769] |
| 3 | 39.5% [run:r749] | 46.7% [run:r761] | 16.9% [run:r771] |
| 4 | 19.1% [run:r751] | 24.6% [run:r763] | 60.4% [run:r773] |
| 5 | 4.1% [run:r753] | 3.3% [run:r765] | 19.7% [run:r775] |

The two lowest vote-history bands of the likely-voter list are suppressed, and the same label is
used for both on purpose: one of them is under the 100-cell minimum, the other is withheld as its
complement, and which is which is not published. Withholding both rather than one is what stops
either value being recovered by subtracting the published cells from the published list size. That is
complementary suppression, and it is a change from the first version of these tables, which
suppressed only one cell of that list and then printed its value in prose anyway. The
append-only ledger (`results/experiments.csv`) still carries the per-cell counts; the published
tables meet the rule, and the ledger is left as it is because it is append-only and because the
underlying file is public CC0 individual-level data that Dataverse already publishes.

Age band and household size, share of each list:

| band | population | causal forest | likely voters |
|---|---|---|---|
| aged 18-29 | 10.2% [run:r789] | 4.1% [run:r797] | 3.4% [run:r805] |
| aged 30-44 | 23.6% [run:r791] | 24.9% [run:r799] | 15.4% [run:r807] |
| aged 45-64 | 51.7% [run:r793] | 51.3% [run:r801] | 53.5% [run:r809] |
| aged 65+ | 14.5% [run:r795] | 19.7% [run:r803] | 27.7% [run:r811] |
| household of 1 | 13.8% [run:r821] | 17.9% [run:r827] | 14.3% [run:r833] |
| household of 2 | 62.2% [run:r823] | 65.1% [run:r829] | 61.7% [run:r835] |
| household of 3+ | 24.0% [run:r825] | 17.0% [run:r831] | 23.9% [run:r837] |

Described as shares and nothing more: the causal-forest list reaches more of the thin-history
bands and more 30-44 year olds and single-person households than the likely-voter list, which
concentrates on bands 4 and 5 and on people aged 65 and over. What the trial does **not** show
is that the forest's picks were more movable by the letter: that is the claim M1 tested, and M1
is a null. The useful version of this finding is narrower and still worth having: on this trial
you could reach a very different population, including voters with little voting history, at no
measurable cost in votes per 1,000 letters.

### 3.7 Sensitivities

Two pre-registered sensitivity arms move nothing. Replacing the constant design propensity
(0.166494 [run:r525]) with each geographic block's realised Neighbors share leaves M1-M3
unchanged in sign and in Holm verdict [run:r570-r581], with the AIPW ATE moving to 0.08575
[run:r529]. Clustering
the bootstrap on the 9,999 geographic blocks [run:r524] instead of households also leaves every
sign and Holm verdict unchanged [run:r582-r590].

### 3.8 The simulation limitation

The addendum's reporting rules restate the Criteo pre-registration's S6b limitation wherever M1
is reported positive. M1 is not positive, so the mechanical condition is not met
(`mich_s6b_limitation_applies = false` [run:r845]). That field records the rule and nothing more.
The limitation itself does apply to this estimand, for the reason given in §5 below: at the sizes
the simulation could afford, a paired difference between rankings comes out negative in both of
the worlds it was meant to tell apart. For Michigan the practical consequence is small, because
the reported outcome is a null rather than a direction.

## 4. Design costs (full working in `results/design_costs.md`)

Properties of the Criteo trial's *design*, not of either headline result. Neither module reads a
test half, so no gate call was needed. The peeking rows and the CUPED row are known results
reproduced as checks on this project's own simulation code, not findings about Criteo: that
repeated significance testing inflates false positives and a group-sequential boundary controls
them (O'Brien & Fleming 1979), and that CUPED's variance reduction equals ρ² in the population
(Deng et al. 2013), are textbook facts.

| finding | value | run id |
|---|---|---|
| Peeking at 10 looks, no correction, at Criteo's own rates | 19.2% false positives against a nominal 5% | r159 |
| Same looks, O'Brien-Fleming boundary, at Criteo's own rates | 5.1% false positives | r160 |
| The same two in the abstract Gaussian form | 19.3% and 5.2% | r157, r158 |
| 85/15 split against 50/50, same power | needs 1.9612x the users | r161 |
| Minimum detectable visit-rate effect at the real arm sizes | 0.0628 pp | r162 |
| Only 3.6% of "treated" users were exposed [run:r016] | about 770x more users must be screened than in an idealised triggered design | r163 |
| A simulated pre-period covariate at ρ = 0.5, CUPED | cuts variance 24.9%, against a theoretical 25.0% | r166 |

The 770x figure is a model-based approximation, roughly 1/p² with p = 3.6%, and **no confidence
interval is given for it**. It assumes that losing an auction does not itself change the user's
behaviour and that outcome variance is equal in the triggered and the ITT populations, neither of
which this data can test. A bootstrap interval over the exposure rate is logged
[run:r163-r165] but is not published beside the figure, because it captures sampling error in the
3.6% only and would overstate the precision of the approximation.

One unexplained gap is disclosed rather than chased: the O'Brien-Fleming boundary is calibrated
by Monte Carlo to exactly 5% and then measured at 5.2% on a different draw, which is about four
Monte Carlo standard errors apart. Calibration and evaluation do not share draws, so that is
larger than a fresh independent draw would usually give, and no re-run was done.

## 5. Simulation validation (full working in `results/sim_report.md`)

Before either real test half was read, a six-scenario known-truth simulation checked that the
method does not manufacture results it should not, and does produce the signs the pre-registered
expectations commit to.

| expectation | bar | measured | verdict | run ids |
|---|---|---|---|---|
| S1-null: no learner "beats random" too often when there is no heterogeneity | no more than 2 of 20 seeds | 2 of 20 | PASS | r189 |
| S6a: Δ_exp < 0 when only exposure varies | mean < 0 | at n = 200k, mean -0.00155, 100% of seeds below 0 | PASS | r194, r195 |
| S6b: Δ_exp > 0 when the ad's effect also varies | mean > 0 | at n = 200k, mean -0.00105, 5% of seeds above 0 | FAIL | r196, r197 |

S6b's failure was checked for a bug and cleared (`sim_s6b_bugcheck_verdict = 0` [run:r240]) and
is documented as a power limit of the simulation's affordable size: it fits each learner on
10,000 to 100,000 rows against the 1,000,000 of the real Criteo fit.

**This is the limitation that governs the Criteo reading, in both directions.** The
pre-registration's §6a says:

> A negative or null Δ_exp is unaffected, because S6a validated the negative direction.

That sentence is wrong, and it is deliberately left unedited in the committed file. In S6a,
where exposure drives all the variation, 100% of seeds give a negative Δ_exp [run:r195]. In S6b,
where the effect **does** vary beyond exposure, 95% of seeds still give a negative Δ_exp
[run:r197]. A negative result is therefore about as likely in the world §6a wanted to rule out as
in the world it wanted to confirm, so it cannot tell them apart. §6a confuses "the test can come
out negative when exposure drives everything" with "a negative result shows that exposure drives
everything". What S1-null and S6a do support is the narrower claim that the estimator does not
manufacture wins, which is why P4-P6's results are trusted.

Three caveats on the simulation itself, disclosed and not re-run because the bars were
pre-registered. The S1-null bar is weak: if the three learners' tests were independent and
correctly sized, about 2.9 of 20 seeds would be expected to fire anyway, so "no more than 2 of 20"
has little power to catch a mis-sized test. The simulation uses an analytic influence-function
standard error, while the real analyses use the cluster or household bootstrap, so the bootstrap
itself was never validated in simulation. And the six scenarios share one skeleton of random draws
per seed by design, so they are six paired views of the same draws rather than six independent
confirmations.

## 6. What is never claimed

**Criteo:** real-world lift, because the data is subsampled to hide it; anything at the user
level, because there is no user ID; any meaning for individual features, because they are random
projections.

**Michigan:** that any model here should be used to decide who receives political mail; that the
results transfer to another election, jurisdiction or mailer; that individual people were
identified or could be; that the trial measured backlash, annoyance or any other harm. The letter
is described and quoted but is not characterised in this project's own voice, and this page is an
evaluation of a published trial, not a tool for targeting political mail.

**Both trials:** no rows, feature vectors, per-row scores or trained models leave
`data/processed/`. No published Michigan cell under 100; every other published count from 0 to 9
is shown as "<10", because an exact zero is information too. Never `hh_id`, `cluster`, `yob`,
`feature_hash` or any id column, checked by `upl.publish.check_table` before each table is written
and by `python -m upl.publish scan` over the published files. The Michigan individual file is
never re-hosted; it is downloaded from Dataverse by DOI with a hash check. No linkage to any
external data and no re-identification of any kind was attempted.

One disclosure about the Criteo bootstrap: its clusters are feature-vector hashes, and they are
tiny. 79.9% of training-half rows sit in a singleton cluster, 20.1% in clusters of 2 to 10 rows,
0.004% in clusters of 11 to 100 rows, and none in a cluster above 100 rows [run:r007-r011]; the
split groups by the feature hash, so a cluster lies wholly inside one half and the same bound
holds on the test half. The cluster bootstrap is therefore very close to an independent-row
bootstrap. The feature-hash-clustered standard error of the raw difference in
visit rates is 2.23e-04 against 2.07e-04 for independent rows, about 8% wider [run:r910-r911].
Grouping prevents leakage between identical rows; it does not identify users, so intervals could
still be too narrow if a user recurs under different feature vectors. At |z| about 15 the Criteo
headline would need more than a fivefold inflation of its standard error to change sign.

## 7. Departures from either pre-registration

Earlier versions of this page said "None, for either trial". That was wrong. The list:

1. **Negative over mixed, a precedence decided after unblinding (Criteo).** The pre-registration
   gives no precedence between its four categories, and the mixed row's first clause ("learners
   beat random but not exposure") is literally satisfied. The rule that resolves the overlap in
   favour of negative was written after the numbers existed. The argument for it stands and is in
   `results/criteo_readout.md` §1, but it is a judgement, not a pre-registered rule. Had mixed
   been chosen, its wording would have added "Pooling is then 'not shown immaterial'", which the
   pre-registered P10 test contradicts.
2. **The Michigan household-level secondary analysis was not built.** The addendum allows a
   household-level ranking reported per 1,000 letters as a labelled secondary, "if cheap". It is
   a different estimand with its own bootstrap rather than a flag on the existing run, so it was
   not cheap, and it was skipped. It remains the most obvious thing to add next.
3. **[U] is filled from a paired 20% budget difference computed after unblinding.** The unit is
   pre-registered (the addendum's positive wording fixes "extra votes per 1,000 at a 20%
   budget"), but the paired contrast itself was not computed before the test half was read; the
   pre-registered budget table carries only per-list intervals. See §3.2.
4. **Every number labelled "post hoc" is a sensitivity, not a pre-registered result.**
   On Criteo: the grouped cross-fit, the flexible propensity, the 5 seeded refits and the centred
   forest. On Michigan: the paired budget differences, the expected random-targeting line, the
   500 fresh random orderings and the 10 seeded refits. None of them changes a pre-registered
   estimate, sign, interval or verdict. They exist because the earlier write-up made claims the
   pre-registered runs do not support, each of which is listed in §8.
5. **The pre-registration's §6a sentence about negative results was wrong** (§5). The sentence
   stands unedited in the committed file; the correction lives here and in `results/criteo_readout.md` §12, and
   the sentence this result does license is labelled post hoc rather than offered as
   pre-registered.
6. **The "who got picked" tables now use complementary suppression** (§3.6). The first version
   suppressed only one cell of the likely-voter list, which left its value recoverable by
   subtraction from the published list size, and printed the value in prose as well.
7. **Random targeting is now drawn at its expectation on the Michigan budget chart** (§3.3), not
   as the single pre-registered random ordering, which sits at the 2.2nd percentile of 500 fresh
   orderings and makes both real lists look better than they are. The pre-registered draw is
   still published, labelled.
8. **"Before the test half was read" is restated** as "before any model or comparison used either
   test half", with the earlier reads named (§1).

Three things that could be mistaken for Criteo departures and are not (the full argument is in
`results/criteo_readout.md` §13): "grf" was named in advance as econml's port, not R's grf;
P4-P6 test RATE against 0 rather than against the fitted random ranker's realised RATE, as the
pre-registration's own wording specifies; and the separate evaluation of mega-clusters was never
triggered, because no Criteo feature vector exceeds 1,000 rows [run:r003].

One Michigan caveat that is a known weakness rather than a departure: the 5-fold cross-fit inside
the test half uses `KFold(shuffle=True)`, the machinery the Criteo pre-registration fixes and the
addendum adopts unchanged, so it does not group by household and a housemate can sit in the fold
their household-mate's outcome model was fitted on. Grouping the folds would have been a
departure from a committed document and was not taken. The household bootstrap, which is where
the standard errors come from, does group by household. On Criteo the equivalent check was run
as a labelled sensitivity (§2, the grouped cross-fit) and moved nothing.

## 8. Corrections, 2026-08-03

Every claim this write-up has changed since its first version, so a reader who saw the earlier
text can check. The results themselves are unchanged: the Criteo negative and the Michigan null
are the same as they were, with the same numbers. What changed is what was claimed about them.

| # | the earlier claim | the corrected claim | why | where it also appeared |
|---|---|---|---|---|
| 1 | Michigan: "ruling out gains above 0.65 extra votes per 1,000" | "ruling out gains above about 11 extra votes per 1,000 at a 20% budget" (+11.28, r861) | 0.65 was M1's interval upper limit, a RATE-Qini area, multiplied by 1,000. RATE-Qini weights every budget from 0 to 100%; it is not a count of votes per 1,000 people targeted at any single budget. The corrected figure is the paired difference at the budget the addendum's own wording names | README, summary, the demo page |
| 2 | Criteo: "exposure likelihood alone targeted better, as the simulation predicted when only exposure varies", and the §6a reading that a negative result needs no caveat | The pre-registered wording is quoted as committed, and the correction follows it: at the affordable simulation sizes a negative Δ_exp appears in 95% of seeds even when the effect does vary beyond exposure (r197), so it cannot tell the two worlds apart | A negative result validates that the test can come out negative, not that a negative result is diagnostic. The likelihood ratio between the two simulated worlds is about 1 | criteo readout, summary, the demo page |
| 3 | Criteo: AIPW +0.007496, constant-propensity +0.007489 and the raw gap +0.010254 "agree, which is the sanity check" | The test-half raw difference is +0.010430 and the AIPW ATE is +0.007496, a 28% gap of about 14.2 independent-rows SEs (r909, r912, r917, r918). Two labelled sensitivities locate it in covariate imbalance between the arms, not in fold leakage | 14 standard errors apart is not agreement; presenting it as a passed check hid the most important identification fact in the file | criteo readout, summary |
| 4 | Criteo: P10 "shows the result does not depend on the propensity version" | P10 compares two nearly flat propensities and cannot carry that weight; the flexible-propensity run (AUC 0.5101, e spanning 0.4787 to 0.9935) is the version of the check with real spread in it, and it agrees (paired shift -9.9e-06, r1025) | The pre-registered P10 arms span 0.846 to 0.875 against a constant 0.85, so it compares two versions of almost the same number | criteo readout, summary |
| 5 | Both trials: "causal forest", and "econml's grf implementation" in the plan | "econml CausalForest at library defaults, without grf's local centering", wherever the learner is named. A centred `CausalForestDML` variant is reported post hoc | R's grf residualises the outcome and the treatment before splitting; econml's `CausalForest` fitted on (X, T, Y) does not, so the earlier name suggested a quality the configuration did not have | criteo readout, the demo page |
| 6 | Both trials: intervals reported without qualification | Every interval is labelled "conditional on one fitted model", with the refit spread measured on both trials (Criteo SD 5.29e-05, r1038; Michigan M1 SD 2.89e-04, r895) | The bootstrap holds the fitted ranking fixed, so it covers test-half sampling only. Claims about a method need the fit-to-fit variation too | criteo readout, summary |
| 7 | Michigan: the random ranker's failed check was omitted, and M2's raw interval was read as "the causal forest's own ranking is not pure noise" | The random ordering's RATE-Qini -0.002135, 95% CI [-0.004147, -0.000122] (r542-r545) is reported, with its 2.2nd percentile among 500 fresh orderings (r890); the "not pure noise" inference is withdrawn | A fixed random ordering's interval also excludes zero here, so the same reading would license the opposite conclusion | summary, the demo page |
| 8 | Michigan: the budget chart's "random" line was a single pre-registered draw | Random targeting is drawn at its expectation, +84.45 per 1,000, 95% CI [74.87, 92.86] (r887-r889), flat in k; the pre-registered draw is still published, labelled as one unlucky ordering | The expectation is known exactly. The single draw made both real lists look much better than random targeting actually is | the demo page |
| 9 | Michigan: a likely-voter cell in the lowest vote-history bands was labelled suppressed and then had its value printed beside that label, in a table whose remaining cells summed to the published list size | The two lowest vote-history bands of that list are suppressed, with neither value printed and neither recoverable (§3.6) | Printing a suppressed value defeats the suppression, and suppressing exactly one cell leaves it recoverable by subtraction | summary, the demo data files |
| 10 | Michigan: the evaluation JSON published `e_block_min` and `e_block_max` | Both keys are removed from the published JSON | Each was a single geographic block's mailed share, a ratio whose numerator and denominator are both counts the publishing rules would mask, on a forbidden identifier dimension | the Michigan evaluation JSON |
| 11 | "Departures: None, for either trial" | The eight-item list in §7 | Three real departures (the category precedence, the unbuilt household secondary, the post hoc [U] fill) and five further disclosures existed, and were argued for in other sections instead of being listed where a reader looks for them | summary |
| 12 | "Both pre-registrations were committed before either test half was read" | "before any model or comparison used either test half", with the earlier reads named (§1) | Michigan's whole-file turnout replication, which includes the test half's outcomes, was computed before the addendum existed. The addendum discloses it; this page did not | summary, README |
| 13 | Michigan is "a second, independently audited randomised trial" | "a second, published randomised trial with a public replication archive" | Nothing supports "independently audited". The trial is peer-reviewed and widely re-analysed, which is the claim that is true and is at least as strong | an early summary bullet, now removed |
| 14 | Criteo: "about 8e-06 against a margin of 1.8e-04, i.e. under 5% of it" | "the largest 90% CI endpoint is 9.4e-06, about 5% of the ±0.000177 margin" (r372, r399-r403) | The earlier figure was the largest point shift, not the largest interval endpoint; the verdict (immaterial) is unchanged | criteo readout, summary |
| 15 | Design costs: "in simulation at its rates, ... from 5% to 19.3%, ... held them at 5.2%" | At Criteo's own rates the figures are 19.2% and 5.1% (r159, r160); 19.3% and 5.2% are the abstract Gaussian form (r157, r158) | The phrase "at its rates" named one simulation while quoting the other | summary, an early summary bullet |
| 16 | Design costs: "about 771.5x more users, 95% CI [765.1, 778.2]" | "about 770x, a model-based approximation, roughly 1/p² with p = 3.6%", with no interval and both assumptions stated | The interval covers sampling error in the 3.6% only, and publishing it beside what is essentially 1/p² presents arithmetic as a measurement | design costs, summary, an early summary bullet |
| 17 | Michigan: at a 5% budget "the causal forest's CI is widest" | "about as wide as the likely-voter list's" (66.6 against 67.1 points) | The two interval widths are within a point of each other, and the forest's is the narrower | - |
| 18 | Michigan: the 50% causal-forest interval "[78.0, 102.4]" | [77.9, 102.4] (r727) | Rounding error in the lower limit | - |
| 19 | Citations: Holm p cited as r309; the Michigan block sensitivities cited as r529 with no run for the block bootstrap; the ledger described as "r001-r519 (Criteo + design + sim) and r520-r845 (Michigan)" | r309-r315; r570-r581 and r582-r590; the span in §10 | r309 is the estimate, not the adjusted p-value; r529 is the AIPW ATE under the block propensity, not the comparison flags; and the Michigan profile and split runs sit at r022-r082, inside the "Criteo" span | summary |
| 20 | Criteo: "46.1 ± 2.2 extra visits per 1,000 users" | "46.1 extra visits per 1,000 (95% CI 43.9 to 48.3)" (r419, r421, r422) | The 2.2 was the interval's half-width, which reads as a standard error. The interval is the thing that was computed, so it is the thing that is printed | criteo readout, summary, an early summary bullet |
| 21 | §8 of this page was three promotional bullets | §9, "In three lines", plain prose | A technical readout is the wrong place for promotional framing, and all three bullets carried at least one of errors 1, 2, 13, 15, 16 and 20 above | summary |
| 22 | This page used internal pipeline identifiers, named the person who committed the pre-registrations, and cited paths outside the repository | None of those appear | They are internal bookkeeping and tell a reader nothing about the analysis | summary, HOW-IT-WORKS |

Two claims that were checked and **not** changed, with the reason. The Holm correction does no
work on Criteo, where every raw p-value is far below the smallest step's threshold; it is
reported anyway because it was pre-registered, and dropping it after seeing the p-values would be
the departure. And the Criteo negative wording "the uplift models add noise" is harsher than the
numbers deserve, since all three learners beat random targeting; it is published as committed,
because the plan's own rule is that a negative result is published in the wording written for it,
and the correction follows it in the next sentence.

## 9. In three lines

Two public randomised trials, one pre-registered test, the same answer twice: an uplift model did
not beat the list a buyer already has. On Criteo's ad trial, ranking users by how likely they were
to see the ad beat all three uplift learners (Δ_exp -0.001068, 95% CI [-0.001207, -0.000929],
r309-r315); at a 10% budget the causal forest returned 46.1 extra visits per 1,000 against 55.2
for the exposure list.

On the Michigan voter-mailer trial the model and a "likely voters" list were indistinguishable
(M1 -0.002188, 95% CI [-0.005023, +0.000647], r546-r552), ruling out a gain above about 11 extra
votes per 1,000 at a 20% mailing budget but not ruling out a large gain at a 5% budget. The two
lists still picked visibly different people, so on this trial you could reach a very different
population at no measurable cost in votes.

The parts worth keeping are the method rather than the verdicts: the comparisons, the bars and
the exact outcome wordings were committed to a file before the held-out data was read and enforced
by a gate in code; the method was checked first on simulations with known answers, and the
simulation check that failed is reported as a failure and limits what the Criteo result can mean;
and every claim in this write-up that the numbers did not support has been corrected in §8 rather
than quietly dropped.

## 10. Provenance

- Pre-registrations: `plans/preregistration.md` (Criteo, SHA-256
  `97b501aa3ae3b7651e75909a5ba072ca6e9e40415857f4dfb624865b0ad68cd6`) and
  `plans/prereg-michigan.md` (Michigan addendum, SHA-256
  `4a631bbaa7a84b4cf8f9af123a3a3a3406b8d44c69d05bb6e9b14815159854f1`), both written before
  any model or comparison used either test half. Both are
  unchanged since. The full development history, with timestamps, is kept privately and is
  available on request.
- Criteo evaluation: `results/c1_eval.json` (B = 500, seed 20261222); full working
  `results/criteo_readout.md`. Post hoc files: `results/sens_crossfit.json`,
  `results/sens_propensity.json`, `results/refit_c1.json`, `results/refit_c1_centred.json`.
- Michigan evaluation: `results/michigan/michigan_eval.json` and `results/michigan/*.csv`
  (B = 1,000, seed 20261222). Post hoc files: `results/michigan/fixpass.json`,
  `results/michigan/budget_paired.csv`, `results/michigan/refit.json`.
- Design costs: `results/design_costs.md`. Simulation: `results/sim_report.md`.
- Demo page: `docs/index.html`.
- Ledger: `results/experiments.csv`, append-only. r001-r519 cover Criteo, the design costs, the
  simulation and the Michigan profile and split runs at r022-r082, ending with the Criteo
  category decision at r519. r520-r845 are the pre-registered Michigan run. The post hoc
  rows are r846-r892 (Michigan paired budgets, expected random line, 500 random
  orderings), r893-r905 (Michigan refits), r906-r963 (Criteo grouped cross-fit), r964-r1030
  (Criteo flexible propensity), r1031-r1068 (Criteo refits) and r1069-r1083 (Criteo centred
  forest).
- Per-row artefacts (scores, models, samples) stay under `data/processed/` and are never
  published.

_Criteo: subsampled data, not real incrementality; features are anonymous. Diemert, Betlei,
Renaudin & Amini (2018), "A Large Scale Benchmark for Uplift Modeling", AdKDD & TargetAd workshop,
KDD 2018; CC BY-NC-SA 4.0. Michigan: a re-analysis of Gerber, Green & Larimer (2008);
heterogeneity in this trial was first shown by Künzel et al. (2019); Yale Dataverse
doi:10.60600/YU/CGMWNW, CC0. Aggregates only._

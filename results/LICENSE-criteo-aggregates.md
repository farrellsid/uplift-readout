# Licence: Criteo-derived aggregates

This notice covers every Criteo-derived number, table and figure under `results/` and `docs/`
(including `docs/assets/*.json`) — RATE-Qini values, AIPW scores aggregated to a statistic,
budget-curve points, run-ledger rows, and any chart built from them. It does not cover the code
in `upl/`, which is MIT-licensed (see the root [`LICENSE`](../LICENSE)).

## Source and citation

These aggregates are derived from the Criteo Uplift Prediction Dataset v2.1:

> Eustache Diemert, Artem Betlei, Christophe Renaudin & Massih-Reza Amini (2018), "A Large Scale
> Benchmark for Uplift Modeling", AdKDD & TargetAd workshop, KDD 2018.

No raw Criteo rows, feature vectors, per-row scores or trained models are published anywhere in
this repository. Every number here is an aggregate (a mean, a rate, a test statistic, a bootstrap
interval) computed over the full test half or a named subset of it, and the data is subsampled by
Criteo before release, so it does not carry real-world incrementality (stated wherever a Criteo
number appears).

## Licence terms

The source dataset is released under **CC BY-NC-SA 4.0** (Creative Commons
Attribution-NonCommercial-ShareAlike 4.0 International:
<https://creativecommons.org/licenses/by-nc-sa/4.0/>). Derived aggregates in this repository
carry the same licence:

- **Attribution** — cite Diemert, Betlei, Renaudin & Amini (2018) as above when reusing a number,
  a table or a figure from this project's Criteo analysis.
- **NonCommercial** — not for commercial use.
- **ShareAlike** — if you remix, transform or build on these aggregates, distribute your
  contributions under the same licence.

Treating this portfolio's use of the dataset as non-commercial is a judgement call made by this
project's author, not a legal determination.

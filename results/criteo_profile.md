# Criteo profile (A0)

_Criteo panel: subsampled data, not real incrementality; features are anonymous. Diemert, Betlei, Renaudin & Amini (2018), "A Large Scale Benchmark for Uplift Modeling", AdKDD & TargetAd workshop, KDD 2018; CC BY-NC-SA 4.0._

Aggregates only; no rows, feature vectors, or per-row scores. Everything beyond the two row counts below is computed on the training half of the 50/50 grouped split (seed 20261222), never the pre-registered test half.

| metric | value |
|---|---|
| criteo_rows | 13979592 |
| criteo_dup_rows | 1259545 |
| n_clusters | 6175766 |
| cluster_size_share_1 | 0.7986307468773052 |
| cluster_size_share_2_10 | 0.2013296239260774 |
| cluster_size_share_11_100 | 3.962919661746924e-05 |
| cluster_size_share_101_1000 | 0.0 |
| cluster_size_share_gt1000 | 0.0 |
| arm_spanning_share | 0.028842737888708867 |
| treat_share | 0.8500385418973601 |
| visit_rate_t | 0.048579034993291366 |
| visit_rate_c | 0.03832474718565159 |
| exposure_rate_t | 0.03600211121725543 |

# Michigan profile: verify + replicate published turnout

_A re-analysis of Gerber, Green & Larimer (2008); heterogeneity in this trial was first shown by Kunzel et al. (2019)._

Six publishing rules: the individual file is never re-hosted (downloaded from Dataverse by DOI with a hash check); aggregates only, no cell under 100, never hh_id/cluster/yob or any id; no linkage or re-identification is attempted, stated here; non-partisan wording, the Neighbors mailer is described and quoted but never called "shaming", and backlash from it was not measured by this trial; this page evaluates a published trial and is not a campaign targeting tool; the Canada Learning Bond appears only as one line after naming Michigan, elsewhere on the site.

Aggregates only; no individual rows. Turnout and balance are computed on the whole public file (all five arms) -- this is a check against Gerber, Green & Larimer's already-published numbers, not a read of any held-out test half.

## Row and household counts

| metric | value |
|---|---|
| michigan_rows | 344084 |
| michigan_n_hh | 180002 |
| n_neighbors | 38201 |
| n_control | 191243 |

## Turnout per arm, vs the paper

| metric | value |
|---|---|
| turnout_control | 0.2966 |
| turnout_civic | 0.3145 |
| turnout_hawthorne | 0.3224 |
| turnout_self | 0.3452 |
| turnout_neighbors | 0.3779 |

Published (Table, Gerber et al. 2008): control 0.297, civic 0.315, hawthorne 0.322, self 0.345, neighbors 0.378. Replication tolerance: 0.2 pp.

| metric | value (pp) |
|---|---|
| turnout_diff_pp_control | -0.0362 |
| turnout_diff_pp_civic | -0.0462 |
| turnout_diff_pp_hawthorne | +0.0375 |
| turnout_diff_pp_self | +0.0151 |
| turnout_diff_pp_neighbors | -0.0052 |

## Balance by arm (HISTORY columns, age, household size, sex)

| arm | n | g2000 | g2002 | p2000 | p2002 | p2004 | age_2006 | hh_size | female |
|---|---|---|---|---|---|---|---|---|---|
| Civic Duty | 38218 | 0.8417 | 0.8111 | 0.2536 | 0.3888 | 0.3994 | 49.6590 | 2.1891 | 0.5002 |
| Control | 191243 | 0.8434 | 0.8109 | 0.2519 | 0.3894 | 0.4003 | 49.8135 | 2.1837 | 0.4989 |
| Hawthorne | 38204 | 0.8444 | 0.8130 | 0.2504 | 0.3943 | 0.4032 | 49.7048 | 2.1801 | 0.4990 |
| Neighbors | 38201 | 0.8417 | 0.8113 | 0.2512 | 0.3866 | 0.4067 | 49.8529 | 2.1878 | 0.5001 |
| Self | 38218 | 0.8404 | 0.8115 | 0.2511 | 0.3919 | 0.4025 | 49.7925 | 2.1808 | 0.4996 |

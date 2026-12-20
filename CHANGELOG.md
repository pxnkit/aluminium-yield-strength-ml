# Changelog

## Benchmark results and reproducibility

- Published the fixed splits, per-row predictions and scores for 589 evaluations across three model families.
- Added independent replay, CPU refits, supplementary PCA and learning-curve scripts, compact-model diagnostics and a paper-to-output guide.
- Kept the original benchmark and public input hashes unchanged. Documented analyses that cannot be rerun from this deposit alone.
- Verified that all 118,926 saved prediction rows matched the fresh refit on the pinned setup.

## 0.1.0 — 2026-09-11

- Curated the 1,154-row local source table, 1,045-row modeling tables and historical group-aware split manifest with explicit attribution and data-contract documentation.
- Added matched comparisons of eight regression algorithms, two-algorithm input ablations and three CatBoost input-representation arms over 25 group-disjoint development resamples.
- Added a transparent historical compact-model reproduction and corrected net aggregation of one-hot processing SHAP contributions.
- Exported every development prediction, resample assignment, metric summary, protocol, package version and verification result.
- Added processing, composition, proxy-group, correlation, PCA, missing-variable and outlier audit tables.
- Added publication-style data-generated figures, a Colab entry notebook, automated tests and GitHub Actions verification.
- Documented that proxy groups are not independent alloy identities, the historical holdout is not external validation, and no calibrated uncertainty or descriptor accuracy advantage is established.

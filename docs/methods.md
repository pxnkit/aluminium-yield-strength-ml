# Evaluation protocol

## Prediction task

Estimate reported experimental yield strength in MPa from a supplied numerical input representation and a broad processing category. Fitting uses unweighted reported rows. This is not a mechanistic strengthening law or a prediction of ideal crystal strength.

## Partitions and resampling

The historical seed-55 manifest is an input artifact and is checked before fitting. It assigns 434/54/55 descriptor–processing groups to training/validation/holdout (838/103/104 rows). Reusing the manifest avoids accidentally changing the estimand through a different split implementation.

Within the 838-row training block, `GroupShuffleSplit(test_size=0.20)` is applied separately with seeds 200–224. Twenty percent refers to the **number of proxy groups**, not an exact row fraction. Each of the 25 held-out group sets is different, and all configurations use identical assignments. This is repeated group-aware holdout resampling, not 25 independent experiments or repeated five-fold CV. The saved validation and historical holdout records are excluded from these comparisons.

The full release evaluates 14 unique configurations over these splits (350 fits): eight full-input algorithms, four additional single-block ablations and two additional composition-representation arms. The previously used compact CatBoost recipe is then reproduced separately; it is not reselected using the new model ranking or holdout.

## Models and inputs

| Algorithm | Role | Fixed main settings |
|---|---|---|
| Training-target mean | Non-informative reference | Constant training mean |
| Ridge | Regularized linear reference | alpha = 1 |
| Elastic Net | Mixed L1/L2 regularization | alpha = 0.1; L1 ratio = 0.5; max iterations = 10,000 |
| Random Forest | Bagged nonlinear trees | 300 trees; minimum leaf size = 2 |
| Extra Trees | Randomized split thresholds | 300 trees; minimum leaf size = 2 |
| Histogram Gradient Boosting | Histogram-based sequential trees | 300 iterations; learning rate = 0.05 |
| XGBoost | Regularized gradient boosting | 300 trees; depth = 4; learning rate = 0.05; row/column subsampling = 0.8; histogram method |
| CatBoost | Alternative boosted-tree implementation | 300 iterations; depth = 6; learning rate = 0.05 |

Estimator random seeds are 42 where applicable. CPU worker counts are one. The protocol JSON contains all estimator parameters and library versions. Neural networks, GANs and the earlier exploratory 17-model runs are not part of this release's verified comparison.

For fidelity to the implemented experiments, numerical inputs are standardized for **all** algorithms, and processing is one-hot encoded with unknown categories mapped to all-zero indicators. This also applies to CatBoost: **native categorical processing is not used here**. Scaling is not generally necessary for tree methods, but retaining it reproduces the existing calculation. Transformers are fitted separately on each resample's training rows. Missing processing labels are rejected; unseen-label counts are exported.

## Controlled experiments

1. **Algorithm benchmark:** all 51 descriptors plus processing, eight algorithms.
2. **Input ablation:** CatBoost and Ridge each receive descriptors only, processing only or both. The algorithm settings and grouping definition are unchanged. Six configurations, with full-input fits shared with the benchmark.
3. **Representation comparison:** CatBoost receives 25 atomic concentrations plus processing, 51 descriptors plus processing, or all 76 numerical inputs plus processing. There is no tuning or descriptor selection inside these comparisons.

Removing processing does not change the grouping definition. Consequently, a descriptor-only evaluation can still see the same numerical vector in training and evaluation under different processing labels. The ablation tests input information under fixed condition-aware splits; it is not a new-composition generalization test.

## Metrics and variability

For measured values y and predictions p:

- R² = 1 − sum((y − p)²) / sum((y − mean(y))²).
- RMSE = sqrt(mean((y − p)²)), in MPa.
- MAE = mean(abs(y − p)), in MPa.

Row-level metrics weight each reported record equally. Group-level metrics first average measured and predicted values within each held-out proxy group and then weight each group equally. They answer different prediction questions and are not interchangeable.

Development tables report the arithmetic mean and sample standard deviation across resamples (ddof = 1). Because resamples overlap, these standard deviations are **not** confidence intervals and must not be used to assert significance by treating repeats as independent. A better average rank does not establish superiority in other datasets.

## Historical compact model and interpretation

The supplied 12-descriptor list plus processing is fitted on the historical 838-row training block. Predictions on the 103-row validation and 104-row holdout blocks reproduce the earlier model. The holdout was examined during corrections and is an internal, post-development check, not an untouched final test.

CatBoost's native Tree SHAP implementation explains this same fitted compact model on the validation rows. Signed SHAP contributions of all one-hot processing indicators are summed per row **before** taking the mean absolute value. This yields a net processing-block importance; summing already-absolute indicator importances answers a different question. Attributions sum with the base value to each prediction, and the script verifies that identity.

No valid external coverage guarantee is claimed or generated. Legacy conformal intervals and distance flags are not included as certified uncertainty measures.

## Dataset characterization

Descriptive exports include processing summaries, proxy-group target scatter, repeated-composition counts across processing classes, Pearson element–YS correlations, descriptor Pearson/Spearman matrices, standardized descriptor PCA, missing-field inventory and per-processing 1.5-IQR flags. Statistical outliers are retained; an unusual reported value is not automatically a bad measurement. Whole-dataset exploratory calculations are not fed into model fitting or feature selection.

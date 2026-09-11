# Release results

All tables below are generated from `results/release`, not transcribed from a manuscript.

## Matched algorithm comparison

All 51 descriptors plus one-hot processing; 25 group-aware development resamples.

| Algorithm | Row R², mean ± SD | RMSE (MPa), mean ± SD | MAE (MPa), mean ± SD |
|---|---:|---:|---:|
| CatBoost | 0.864 ± 0.023 | 54.9 ± 4.8 | 41.3 ± 3.9 |
| ExtraTrees | 0.864 ± 0.020 | 55.0 ± 3.8 | 40.1 ± 3.2 |
| XGBoost | 0.853 ± 0.023 | 57.1 ± 5.0 | 42.1 ± 4.0 |
| HistGradientBoosting | 0.833 ± 0.033 | 60.8 ± 5.7 | 44.9 ± 4.6 |
| RandomForest | 0.822 ± 0.032 | 62.9 ± 6.1 | 46.4 ± 4.2 |
| Ridge | 0.819 ± 0.029 | 63.4 ± 5.1 | 48.7 ± 4.0 |
| ElasticNet | 0.787 ± 0.035 | 68.8 ± 6.4 | 53.4 ± 5.2 |
| Mean | -0.032 ± 0.040 | 152.2 ± 10.7 | 127.6 ± 9.0 |

This is a fresh comparison using the packaged environment and shared seed-55 training block. Its ranking does not reselect the historical compact model or establish statistical superiority. Resample SD is descriptive, not an independent-experiment confidence interval.

## Input ablation

![Matched input ablation](../figures/input_ablation.png)

Each point is the mean over 25 overlapping resamples; error bars are one sample SD. Panel (a) weights reported rows equally. Panel (b) averages targets and predictions inside each proxy group before evaluating and weights groups equally. The grouping definition is unchanged across input blocks. No independent-repeat confidence interval is implied.

## Representation comparison

CatBoost; all arms include processing. Primary equal-group evaluation:

| Numerical inputs | Group-mean R², mean ± SD | RMSE (MPa), mean ± SD |
|---|---:|---:|
| 25 atomic concentrations | 0.901 ± 0.022 | 50.2 ± 5.6 |
| 51 descriptors | 0.901 ± 0.023 | 50.3 ± 5.1 |
| All 76 numerical inputs | 0.900 ± 0.022 | 50.3 ± 5.3 |

The mean errors are similar. These values do not demonstrate that the supplied descriptors improve prediction over concentrations or establish equivalence.

## Historical internal holdout

![Internal holdout parity](../figures/internal_holdout.png)

Each point represents the measured and predicted mean for one of 55 descriptor–processing proxy groups. The dashed line indicates equality, not a fitted regression. The already examined holdout is not independent external validation; no prediction interval or certified domain flag is shown.

## Compact-model SHAP

![Validation SHAP](../figures/validation_shap.png)

Mean absolute Tree SHAP values on 103 validation rows for the historical 12-descriptor CatBoost model. Processing is the mean absolute net signed contribution across its one-hot indicators. The numerical feature names match the supplied dataset. Attributions explain the fitted predictions and do not establish causal mechanisms.

## Numerical evidence

- [Release summary](../results/release/summary.csv)
- [Per-resample metrics](../results/release/per_resample_metrics.csv)
- [Predictions](../results/release/predictions.csv)
- [Resample assignments](../results/release/resample_assignments.csv)
- [Protocol and versions](../results/release/protocol.json)
- [Verification report](../results/release/verification.json)
- [Dataset audit](../results/dataset_audit/audit.json)

See [limitations](limitations.md) for the scope of these checks.

# Results

## Benchmark

All matched input comparisons use the same processing feature. **C** is elemental concentrations, **D** is all 51 descriptors, and **C+D** combines them. The 589 fits cover 62 fixed splits, including group-aware resamples, composition-disjoint folds, composition clusters, element-out tests, high-strength stress tests and the fixed internal holdout.

| File | Contents |
|---|---|
| [metrics.csv](benchmarks/metrics.csv) | Row-level and group-mean R², RMSE and MAE for every fit |
| [predictions.csv.gz](benchmarks/predictions.csv.gz) | 118,926 predictions keyed by protocol, split, model, input set and source row |
| [splits.json](benchmarks/splits.json) | Exact train and test row assignments |
| [input_hashes.json](benchmarks/input_hashes.json) | SHA-256 hashes of the experimental inputs |
| [reference_environment.json](benchmarks/reference_environment.json) | Python and package versions used for the reference run |

### Strict element-out test

Training rows have zero reported content of the tested element. Test rows contain more than 0.05 at.% of that element. Values are CatBoost row MAE in MPa.

| Held-out element | Concentrations | Descriptors |
|---|---:|---:|
| Cu | 109.1 | 88.9 |
| Zn | 88.5 | 85.5 |
| Li | 154.7 | 121.4 |
| Mn | 55.1 | 72.4 |

The Li error decreased, but the descriptor model still had R² = −0.100. Improving on the baseline does not necessarily mean reliable prediction.

## Diagnostics and interpretation

- [Holdout subgroup errors](analysis/holdout_subgroup_errors.csv): bias and MAE by measured strength and processing class.
- [Learning curves](analysis/learning_curve_summary.csv): results as the number of training compositions changes while evaluation folds stay fixed.
- [Measured trends and SHAP](analysis/measured_vs_shap.csv): compares strength associations and model attributions within processing classes.
- [Phase-feature controls](analysis/paired_differences.csv), [Ridge slopes](analysis/ridge_slopes.csv), and [processing contrasts](analysis/processing_contrast_summary.csv): supporting reference tables.
- [Compact-model outputs](release/) and [dataset audit](dataset_audit/): input ablations, internal holdout, SHAP and descriptive checks.

![PCA of descriptors and alloying-element concentrations](../figures/pca_comparison.png)

The first two PCs explain **48.03%** of descriptor variance and **19.40%** of solute concentration variance. These percentages describe variation in the inputs, not accuracy.

See the [reproducibility guide](../docs/reproducibility.md) for commands, aggregation rules and which results can be regenerated from the public data.

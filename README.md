# Interpretable yield-strength prediction in lean aluminium alloys

**Group-aware machine learning, processing ablations and descriptor comparisons for experimental aluminium-alloy data.**

[![Reproducibility checks](https://github.com/pxnkit/aluminium-yield-strength-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/pxnkit/aluminium-yield-strength-ml/actions/workflows/tests.yml)

Yield strength depends on both alloy chemistry and processing history. This research repository examines how much predictive information these inputs provide, compares linear and tree-based regressors under matched data partitions, and makes the underlying predictions available for inspection.

The analysis uses **1,045 reported measurements from 341 compositions**, 51 supplied descriptors and nine processing classes. Repeated input representations are kept together using 543 descriptor–processing proxy groups. These groups reduce a specific route of data overlap; they are not confirmed independent alloy identities.

## Reproduce the revised paper

**Main result:** descriptors and elemental concentrations gave comparable accuracy in the represented alloy space. With processing included in both models, the 51 descriptors reduced error on Cu, Zn and Li in the strict element-out tests across all three ensembles, and increased error for Mn. The absolute errors for Li remained large. These tests show where the representation helped, not which strengthening mechanism caused the changes.

| Evaluation | Paper result |
|---|---|
| 25 matched group-aware resamples, CatBoost | Mean row R²: 0.862 concentrations, 0.864 descriptors, 0.862 combined |
| 5 composition-disjoint folds, CatBoost | Mean row R²: 0.868 concentrations, 0.876 descriptors, 0.881 combined |
| Strict element-out, CatBoost | Row MAE, concentrations → descriptors (MPa): Cu 109.1 → 88.9; Zn 88.5 → 85.5; Li 154.7 → 121.4; Mn 55.1 → 72.4 |
| Fixed compact model, internal holdout | 55 groups: R² 0.812, RMSE 65.2 MPa, MAE 43.9 MPa |
| Supplementary PCA | PC1 + PC2 explain 19.40% of solute concentration variance and 48.03% of descriptor variance |

Use Python 3.12. After installing [requirements.txt](requirements.txt), run these from the repository root:

```bash
# Check all 589 saved runs without retraining.
python scripts/reproduce_revision.py verify

# Refit five representative runs, then compare against the archive.
python scripts/reproduce_revision.py refit --scope smoke --output outputs/paper_smoke

# Refit the entire revision benchmark on the saved splits.
python scripts/reproduce_revision.py refit --workers 4 --output outputs/paper_refit

# Rebuild the supplementary PCA and learning curves.
python scripts/reproduce_pca.py
python scripts/reproduce_learning.py --workers 4
```

See the [paper reproduction guide](docs/paper_reproduction.md) for a result-to-file map, expected outputs, weighting definitions, and what cannot be reproduced from the public deposit alone. The older benchmark and release files below remain available for comparison.

![Supplementary PCA comparison: descriptors on the left, concentrations on the right, with a shared measured yield-strength colour scale](figures/paper_pca_comparison.png)

## Original benchmark and ablation results

| Matched input ablation | CatBoost R² | Ridge R² |
|---|---:|---:|
| Descriptors only | 0.567 ± 0.087 | 0.567 ± 0.070 |
| Processing only | 0.511 ± 0.075 | 0.511 ± 0.075 |
| Descriptors + processing | 0.864 ± 0.023 | 0.819 ± 0.029 |

Values are **row-level mean ± sample SD across 25 overlapping group-disjoint development resamples**, not confidence intervals. All six configurations use identical split assignments within the 838-row training block. The combined inputs outperform either single block in both algorithms; this is a predictive comparison, not a decomposition of physical strengthening mechanisms.

![Matched CatBoost and Ridge input ablation](figures/input_ablation.png)

The historical compact CatBoost model gives **group-mean R² = 0.812, RMSE = 65.2 MPa and MAE = 43.9 MPa** on 55 held-out proxy groups (104 rows). Its row-level R² is 0.848. The holdout was examined during development and corrections, so these are **internal holdout checks—not untouched or external validation**.

![Measured versus predicted group-mean yield strength](figures/internal_holdout.png)

The original release reports a net processing-block SHAP magnitude of 47.1 MPa. The paper reports 74.2 MPa when the mean absolute magnitudes of the nine processing indicators are summed instead. Both are computed from the same validation predictions. Neither measures a physical strengthening contribution.

Read the [complete release results](docs/results.md), [methods](docs/methods.md) and [limitations](docs/limitations.md) together. The current model-ranking table is generated from this release's matched resamples rather than copied from an earlier manuscript benchmark.

## What is included

- **Eight regression algorithms:** training-mean reference, Ridge, Elastic Net, Random Forest, Extra Trees, Histogram Gradient Boosting, XGBoost and CatBoost.
- **Six matched input-ablation configurations** for CatBoost and Ridge.
- **Three CatBoost representation comparisons:** atomic concentrations, descriptors, and both, each with processing.
- **Dataset characterization:** processing distributions, repeated-composition and proxy-group summaries, target scatter, correlations, PCA and outlier flags.
- **Historical compact-model reproduction**, per-record predictions and additive Tree SHAP outputs.
- **Reproducibility evidence:** input hashes, complete resample assignments, per-run predictions, metrics, environment versions and independent arithmetic checks.

There are 14 unique development configurations after shared full-input fits are counted once: **350 development fits**, followed by one historical compact-model fit. There is no new holdout-based model selection or hyperparameter optimization.

## Quick start

Use Python 3.12 in a fresh environment. The release was tested on CPU; a GPU or institutional cluster is not required.

```bash
git clone https://github.com/pxnkit/aluminium-yield-strength-ml.git
cd aluminium-yield-strength-ml
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then:

```bash
python -m pip install -r requirements.txt

# Fast input-contract and preprocessing tests.
python -m unittest discover -s tests -v

# Check published metrics directly against the saved predictions.
python scripts/verify_results.py results/release

# Refit all development configurations and reproduce the historical holdout.
python scripts/run_experiments.py --experiment all --output outputs/reproduction
python scripts/verify_results.py outputs/reproduction

# Recreate descriptive dataset tables and result figures.
python scripts/audit_dataset.py --output outputs/dataset_audit
python scripts/make_figures.py --results outputs/reproduction --output outputs/figures
```

For a short fitting check, use `--experiment ablation --repeats 2 --output outputs/smoke`. This does not reproduce a 25-resample result. Individual experiments are `benchmark`, `ablation`, `representation` and `holdout`. Outputs go to a new directory; the scripts refuse to overwrite an existing run.

The benchmark uses the same preprocessing recipe across algorithms, including **one-hot processing for CatBoost**, not native categorical input. The fixed processing encoder and scaler are fitted inside each training split. See [the full implementation contract](docs/methods.md).

A [Colab entry notebook](notebooks/reproduce_in_colab.ipynb) runs the same scripts. Its cells are provided without invented execution outputs; the tested local environment and verification record are documented in [reproduction.md](docs/reproduction.md).

## Repository layout

```text
data/                  Source-derived data, supplied descriptors and split manifest
scripts/               Training, dataset audit, numerical checks and plotting
tests/                 Fast tests for metrics, grouping and preprocessing
notebooks/             Colab entry point using the same scripts
results/release/       Matched development runs and historical holdout reproduction
results/dataset_audit/ Descriptive statistics and row/group audit tables
results/reference/     Earlier numerical outputs used for reproduction checks
figures/               Data-generated PNG and SVG result figures
docs/                  Methods, results, limitations and BibTeX references
.github/workflows/     Automated verification and a small fitting smoke test
```

## Data, attribution and use

Experimental measurements originate from **Ninad Bhat, Amanda Barnard and Nick Birbilis**, *Aluminium alloy dataset for supervised learning*, Mendeley Data, version 1 (2023), [DOI: 10.17632/b6br4yk6r3.1](https://doi.org/10.17632/b6br4yk6r3.1), published under CC BY 4.0. The [data contract](data/README.md) identifies the local source and processed derivatives.

The newly packaged software is MIT-licensed. **Data and co-developed descriptors have separate terms**; the code license does not relicense them. See [DATA_LICENSE.md](DATA_LICENSE.md). No private correspondence, unpublished manuscript PDF, commercial datasheet, credential, or superseded correction archive is included.

The supplied descriptor table makes the regression experiments runnable. It does not make the upstream first-principles/CALPHAD descriptor-generation pipeline independently reproducible. This release makes no claim of a new regression algorithm, validated extrapolation, or a universal materials law.

Maintainer: **Pankit Brahmkhatri**. Project collaborator and repository administrator: **[Lukas Volkmer](https://github.com/lvolkmer)**. See [CONTRIBUTORS.md](CONTRIBUTORS.md) for the contribution record. Use [CITATION.cff](CITATION.cff) for this software and cite the experimental dataset separately. Scientific questions and reproducible issues can be raised through the repository's Issues tab.

Release history is recorded in [CHANGELOG.md](CHANGELOG.md).

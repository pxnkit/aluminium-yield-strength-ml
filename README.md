# Aluminium yield-strength prediction

**Group-aware machine learning, processing ablations and descriptor comparisons for experimental aluminium-alloy data.**

[![Reproducibility checks](https://github.com/pxnkit/aluminium-yield-strength-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/pxnkit/aluminium-yield-strength-ml/actions/workflows/tests.yml)

Yield strength depends on both alloy chemistry and processing history. This research repository examines how much predictive information these inputs provide, compares linear and tree-based regressors under matched data partitions, and makes the underlying predictions available for inspection.

The analysis uses **1,045 reported measurements, 51 supplied descriptors and nine processing classes**. Repeated input representations are kept together using 543 descriptor–processing proxy groups. These groups reduce a specific route of data overlap; they are not confirmed independent alloy identities.

## Main findings

| Matched input ablation | CatBoost R² | Ridge R² |
|---|---:|---:|
| Descriptors only | 0.567 ± 0.087 | 0.567 ± 0.070 |
| Processing only | 0.511 ± 0.075 | 0.511 ± 0.075 |
| Descriptors + processing | 0.864 ± 0.023 | 0.819 ± 0.029 |

Values are **row-level mean ± sample SD across 25 overlapping group-disjoint development resamples**, not confidence intervals. All six configurations use identical split assignments within the 838-row training block. The combined inputs outperform either single block in both algorithms; this is a predictive comparison, not a decomposition of physical strengthening mechanisms.

![Matched CatBoost and Ridge input ablation](figures/input_ablation.png)

The historical compact CatBoost model gives **group-mean R² = 0.812, RMSE = 65.2 MPa and MAE = 43.9 MPa** on 55 held-out proxy groups (104 rows). Its row-level R² is 0.848. The holdout was examined during development and corrections, so these are **internal holdout checks—not untouched or external validation**.

![Measured versus predicted group-mean yield strength](figures/internal_holdout.png)

The controlled representation comparison finds similar development performance for elemental concentrations, supplied physical descriptors, and their combination. It does **not** demonstrate an accuracy advantage from adding the physical descriptors. The net processing-block SHAP magnitude is about 47.1 MPa, followed by valence-electron-concentration variance at 38.3 MPa; these explain the fitted model, not causal strengthening contributions.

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

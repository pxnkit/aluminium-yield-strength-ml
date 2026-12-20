# Interpretable yield-strength prediction in lean aluminium alloys

[![Tests](https://github.com/pxnkit/aluminium-yield-strength-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/pxnkit/aluminium-yield-strength-ml/actions/workflows/tests.yml)

**When do physical descriptors help predict yield strength beyond elemental concentrations?** This repository contains the code, data and predictions used to answer that question on 1,045 measurements from 341 lean aluminium alloy compositions. Each matched comparison gives both models the same processing information.

[Results](results/README.md) · [Reproduce the experiments](docs/reproducibility.md) · [Data](data/README.md) · [Citation](CITATION.cff)

## Results

Concentrations and descriptors gave comparable accuracy in the represented alloy space. In strict element-out tests, descriptors lowered error for Cu, Zn and Li across CatBoost, Extra Trees and XGBoost, but raised it for Mn. The absolute errors for Li remained large. This is evidence of element-dependent transfer, not proof of a strengthening mechanism.

| CatBoost evaluation | Concentrations | Descriptors | Combined |
|---|---:|---:|---:|
| 25 group-disjoint resamples, mean row R² | 0.862 | 0.864 | 0.862 |
| Five composition-disjoint folds, mean row R² | 0.868 | 0.876 | 0.881 |

On the separate internal holdout of **55 descriptor–processing groups** (104 rows), the fixed 12-descriptor CatBoost model achieved **R² 0.812, RMSE 65.2 MPa and MAE 43.9 MPa** at group level. See the [experiment index](results/README.md) for per-element results, split definitions and the archived files.

![Measured versus predicted group-mean yield strength on the internal holdout](figures/internal_holdout.png)

## Run the benchmark

Use **Python 3.12** on a CPU. From a clone of this repository, create and activate a virtual environment, then run:

```bash
python -m pip install -r requirements.txt
python scripts/benchmark.py verify
python scripts/benchmark.py refit --scope smoke --output outputs/smoke
```

The first command after installation checks all **589** saved runs without fitting models. The second fits five models from scratch. To refit every benchmark job on the deposited splits:

```bash
python scripts/benchmark.py refit --workers 4 --output outputs/benchmark_refit
```

All **118,926 saved prediction rows** matched in the full reference refit on the pinned setup. Different operating systems and numerical libraries can produce small deviations, which the runner reports. The [reproducibility guide](docs/reproducibility.md) includes setup, figure commands and the mapping from paper results to output files.

## Repository layout

| Path | Contents |
|---|---|
| [`data/`](data/README.md) | Source-derived measurements, atomic concentrations, numerical descriptors and the internal holdout assignment |
| [`scripts/`](scripts) | Model fitting, metric verification, diagnostics, figures and learning curves |
| [`results/benchmarks/`](results/benchmarks) | Fixed splits, predictions, metrics and input hashes for the 589-fit benchmark |
| [`results/analysis/`](results/analysis) | Learning curves, subgroup errors and interpretation tables |
| [`results/release/`](results/release) | Development benchmark, input ablations and compact-model outputs |
| [`figures/`](figures) | Plots, including holdout parity and the supplementary PCA |
| [`tests/`](tests) | Automated checks for grouping, preprocessing and metrics |

The numerical descriptor table is included. The upstream DFT/CALPHAD workflow is not. The [reproducibility guide](docs/reproducibility.md) distinguishes results that can be rerun here from reference-only analyses. The internal holdout is not external validation.

## Citation and licence

Use [CITATION.cff](CITATION.cff) for the software. Cite the experimental dataset separately: Bhat, Barnard and Birbilis (2023), [*Aluminium alloy dataset for supervised learning*](https://doi.org/10.17632/b6br4yk6r3.1). The software is MIT-licensed. Measurements and co-developed descriptors have separate terms in [DATA_LICENSE.md](DATA_LICENSE.md). See [CONTRIBUTORS.md](CONTRIBUTORS.md) for contributions and [CHANGELOG.md](CHANGELOG.md) for release history.

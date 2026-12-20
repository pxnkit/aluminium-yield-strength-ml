# Reproducing the revised manuscript

This guide refers to the December revision of *Interpretable yield strength prediction in lean Al alloys from atomistic descriptors*. It documents the analysis release, not a journal publication or an acceptance claim. This deposit starts from the numerical descriptor matrix used by the paper.

## Install

```bash
git clone https://github.com/pxnkit/aluminium-yield-strength-ml.git
cd aluminium-yield-strength-ml
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Or, on Windows PowerShell, use: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Use CPython 3.12 and a CPU. Use `--workers 1` on a small computer or increase it to the number of CPU workers you can allocate. Each fit uses one thread. The full benchmark and full learning curves are separate workloads. First run the saved-prediction verification, then a small refit.

## What reproduces what?

| Paper result or check | Command / reference |
|---|---|
| Matched inputs (Table 5): concentrations, descriptors and both, with identical processing and splits | `reproduce_revision.py verify` or `refit`; see `matched_summary.csv`. Use the mean **row-level fold** R², not the pooled R². |
| Strict zero and threshold element-out comparisons | Same command; see `element_out.csv`. Strict training uses zero reported content, threshold training permits values at or below 0.05 at.%, and both test above 0.05 at.%. |
| Entire composition clusters and full composition folds | Same command; see `pooled_predictions_metrics.csv`. The cluster results quoted in the manuscript use pooled row-level scores. |
| High-strength stress test | Same command; filter `metrics.csv` to `protocol=high_YS`, `split=q90`, and `inputs=D_P` for the paper comparison. Other cutoff and composition-purged results are sensitivities. |
| Fixed 12-descriptor CatBoost internal holdout, training/validation predictions, SHAP | `python scripts/run_experiments.py --experiment holdout --output outputs/paper_holdout`; check [release outputs](../results/release/). Row and group results describe different units. |
| Descriptors vs processing ablation | `python scripts/run_experiments.py --experiment ablation --output outputs/paper_ablation`; this is not a comparison with raw concentrations. |
| Supplementary PCA | `python scripts/reproduce_pca.py`; writes scores, variance tables and a side-by-side plot. Scaling and PCA are descriptive fits on all records. Yield strength is used only for colouring. |
| Supplementary learning curves | `python scripts/reproduce_learning.py --workers 4`; 20, 40, 60, 80 and 100% of each outer training fold's compositions, with three fixed subset orders below 100%. The five test folds remain fixed. `--smoke` runs CatBoost at 100% only. |
| Subgroup errors, prediction interval, domain flag and processing SHAP totals | `python scripts/reproduce_diagnostics.py` recomputes these from the validation and holdout archive. The interval is an internal row diagnostic, not a coverage guarantee for new groups. |
| Phase-vs-generic comparisons, Ridge slopes and held-out interpretation | [Reference tables](../results/paper_revision/) are supplied for inspection. The revision runner does not refit these distinct interpretation analyses. |
| Retrospective literature pilot | Reported reference: on **the same 13 records**, compact CatBoost MAE 115.1 MPa vs concentration CatBoost MAE 94.9 MPa. Concentration-only results on 17 rows are a different comparison. Four binary Al–Li records lack complete phase descriptors. |
| Virtual binary sweeps and upstream descriptor generation | Not part of the end-to-end public reproduction. The supplied tables contain the already computed descriptors for the 1,045 training/evaluation records, not a licensed or validated upstream pipeline for new alloys. |

## Compare a run to the paper

```bash
python scripts/reproduce_revision.py verify --output outputs/paper_verify
python scripts/reproduce_revision.py refit --scope smoke --output outputs/paper_smoke
python scripts/reproduce_revision.py refit --workers 4 --output outputs/paper_refit
```

The archive contains [62 split assignments](../results/paper_revision/splits.json), keyed by protocol and split. Each split is expanded into model/input jobs. [metrics.csv](../results/paper_revision/metrics.csv) contains **589 evaluated model/input jobs**. The saved row-level predictions are in [predictions.csv.gz](../results/paper_revision/predictions.csv.gz). These rows index the supplied, unmodified public data; they are not new independent measurements.

- **Verify** checks the input hashes, test membership and target alignment, then recomputes all six row/group metrics per job. It fails if the archive exceeds the specified tolerances.
- **Refit** trains from scratch on the frozen row assignments. It writes predictions, metrics and `absolute_metric_differences.csv`. An exact refit is not guaranteed across operating systems or numerical libraries. Do not treat archive verification as a new model fit.
- **Paper Table 5** averages R² across folds; a score computed on all pooled out-of-fold predictions instead can differ. The fold SD describes the spread of the chosen splits, not an independent-experiment confidence interval.
- **Grouping:** descriptor–processing groups keep duplicate model inputs together, while composition folds group atomic-percent vectors rounded to six decimal places regardless of processing. Neither proves study-source independence. Group-mean MAE scores averaged targets and predictions; composition-balanced row MAE averages absolute errors within composition first.
- **Selection:** the internal holdout uses the published fixed 12 descriptors. In the compact resampling arm, SHAP ranking and correlation screening are redone using training rows only. The older eight-model benchmark, the new three-model baseline comparison and these compact checks are different protocols.

For SHAP, the two documented aggregations are `mean(sum(abs(SHAP indicators)))` (74.2 MPa) and `mean(abs(sum(SHAP indicators)))` (47.1 MPa). The second permits cancellation. The descriptors' value here is to make model associations inspectable in physical terms, not to infer causation or guarantee higher accuracy.

## Data and scope

The runtime and exact SHA-256 values for the reference inputs are in [reference_environment.json](../results/paper_revision/reference_environment.json) and [input_hashes.json](../results/paper_revision/input_hashes.json). See [DATA_LICENSE.md](../DATA_LICENSE.md) for data attribution and reuse. The three literature sources are [Li et al.](https://doi.org/10.3390/met14050506), [Guo et al.](https://doi.org/10.3390/app14072949) and [Yang et al.](https://doi.org/10.3390/coatings16030339). Their complete curated inputs and the upstream property files are not included here. Do not treat the pilot as a prospective external validation. This release intentionally does not include unrelated later exploratory feature sets or private drafts.

# Reproduction record

The release was fitted locally using Python 3.12 on Windows, single-worker CPU estimators and the package versions recorded in `results/release/protocol.json`. The 350 development fits required approximately eight minutes on this machine; runtime is hardware-dependent. No GPU run or HPC allocation is implied by this release record.

Checks performed before publication:

- Alignment of targets and cleaned processing between the filtered source table and modeling tables.
- Reconstruction of all 543 proxy-group IDs and verification of historical partition membership.
- 25 distinct held-out group sets, shared by all 14 development configurations.
- Complete per-record predictions and independent recomputation of R², RMSE and MAE, at row and group levels.
- Reproduction of all six earlier CatBoost/Ridge ablation summaries and all three CatBoost representation comparisons.
- Reproduction of historical validation and holdout point predictions.
- Additivity of validation SHAP values and correct net aggregation of processing indicators.
- Unit tests for metrics, grouping, preprocessing fit boundaries, input ablations and float32-to-float64 group aggregation.

XGBoost returns float32 predictions. Group averaging is explicitly performed in float64; during packaging the derived metric tables were recalculated from the unchanged saved predictions to make this convention consistent. This sub-micro-MPa numerical distinction does not alter the reported rounded results. `scripts/recompute_metrics.py` makes that arithmetic step independently repeatable without model fitting.

The [verification report](../results/release/verification.json) gives the numerical check outcome. The GitHub Actions badge separately reports the status of remote checks, which also perform a small fresh fit. A passing check establishes software/numerical consistency within this contract, not independent source validation, descriptor-generation correctness, or experimental accuracy.

Input SHA-256 hashes are stored in the run protocol and dataset audit. To reproduce without changing the released artifacts, use a fresh `outputs/` directory as shown in the README.

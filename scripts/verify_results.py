"""Verify exported predictions, split membership, aggregates and reference results."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_experiments import ROOT, load_data, write_json


def both_metrics(y, prediction, groups):
    """Independent arithmetic: do not call the training script's metric helper."""
    table = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(prediction, float), "g": np.asarray(groups)})
    output = {}
    for level, rows in (("row", table), ("group", table.groupby("g")[["y", "p"]].mean())):
        truth, pred = rows.y.to_numpy(), rows.p.to_numpy()
        error = truth - pred
        output[f"{level}_R2"] = 1 - np.dot(error, error) / np.sum((truth - truth.mean()) ** 2)
        output[f"{level}_RMSE_MPa"] = np.sqrt(np.dot(error, error) / len(error))
        output[f"{level}_MAE_MPa"] = np.sum(np.abs(error)) / len(error)
    return output


def verify(directory):
    _, target, groups, partitions, _, _ = load_data(ROOT / "data")
    protocol = json.loads((directory / "protocol.json").read_text())
    for name, expected in protocol["data_sha256"].items():
        assert hashlib.sha256((ROOT / "data" / name).read_bytes()).hexdigest() == expected
    errors = []
    counts = {}
    if (directory / "predictions.csv").exists():
        scores = pd.read_csv(directory / "per_resample_metrics.csv")
        predictions = pd.read_csv(directory / "predictions.csv")
        assignments = pd.read_csv(directory / "resample_assignments.csv")
        summary = pd.read_csv(directory / "summary.csv")
        seeds = protocol["seeds"]
        expected_configs = {(c["model"], c["input_set"]) for c in protocol["configs"]}
        assert set(assignments.seed) == set(seeds)
        assert len(scores) == len(seeds) * len(expected_configs)
        assert not scores.duplicated(["seed", "model", "input_set"]).any()
        assert not scores.warnings.fillna("").ne("").any(), "Review fitting warnings before release."
        signatures = set()
        for seed, rows in assignments.groupby("seed"):
            assert set(rows.role) == {"fit", "evaluate"}
            assert set(rows.row_index) == set(partitions["train"])
            assert not rows.row_index.duplicated().any()
            np.testing.assert_array_equal(rows.group_id, groups[rows.row_index])
            fit = rows.loc[rows.role.eq("fit")]
            check = rows.loc[rows.role.eq("evaluate")]
            assert set(fit.group_id).isdisjoint(check.group_id)
            signatures.add(tuple(sorted(check.group_id.unique())))
            actual = scores.loc[scores.seed.eq(seed)]
            assert set(zip(actual.model, actual.input_set)) == expected_configs
        assert len(signatures) == len(seeds)
        assert set(predictions.seed) == set(seeds)
        assert set(zip(predictions.model, predictions.input_set)) == expected_configs
        assert predictions.groupby(["seed", "model", "input_set"]).ngroups == len(scores)
        for (seed, model, arm), rows in predictions.groupby(["seed", "model", "input_set"]):
            expected = assignments.loc[assignments.seed.eq(seed) & assignments.role.eq("evaluate")]
            assert not rows.row_index.duplicated().any()
            assert set(rows.row_index) == set(expected.row_index)
            np.testing.assert_array_equal(rows.group_id, groups[rows.row_index])
            np.testing.assert_allclose(rows.y_true_MPa, target[rows.row_index], atol=1e-9, rtol=0)
            stored = scores.loc[scores.seed.eq(seed) & scores.model.eq(model) & scores.input_set.eq(arm)].iloc[0]
            assert stored.n_eval_rows == len(rows) and stored.n_eval_groups == rows.group_id.nunique()
            for key, value in both_metrics(rows.y_true_MPa, rows.y_pred_MPa, rows.group_id).items():
                errors.append(abs(value - stored[key]))
        assert len(summary) == 2 * len(expected_configs)
        for _, row in summary.iterrows():
            subset = scores.loc[scores.model.eq(row.model) & scores.input_set.eq(row.input_set)]
            assert row.n_resamples == len(seeds)
            for metric in ("R2", "RMSE_MPa", "MAE_MPa"):
                values = subset[f"{row.evaluation_level}_{metric}"]
                errors += [abs(values.mean() - row[f"{metric}_mean"]),
                           abs(values.std(ddof=1) - row[f"{metric}_SD"])]
        counts = {"model_fits": len(scores), "distinct_group_partitions": len(signatures)}
        # Compare the independently packaged implementation with earlier 25-resample outputs.
        if len(seeds) == 25:
            previous = pd.read_csv(ROOT / "results/reference/ablation_summary.csv")
            for _, row in previous.iterrows():
                match = summary.loc[summary.model.eq(row.model) & summary.input_set.eq(row.input_set)
                                    & summary.evaluation_level.eq(row.evaluation_level)]
                if len(match):
                    for metric in ("R2", "RMSE_MPa", "MAE_MPa"):
                        for suffix in ("mean", "SD"):
                            errors.append(abs(match.iloc[0][f"{metric}_{suffix}"] - row[f"{metric}_{suffix}"]))
            prior = pd.read_csv(ROOT / "results/reference/input_comparison_summary.csv").set_index("arm")
            names = {"concentrations_and_processing": "concentrations_processing",
                     "descriptors_and_processing": "descriptors_processing", "combined_and_processing": "combined_processing"}
            for arm, old in names.items():
                match = summary.loc[summary.model.eq("CatBoost") & summary.input_set.eq(arm)]
                for _, row in match.iterrows():
                    for metric, historical in (("R2", "R2"), ("RMSE_MPa", "RMSE"), ("MAE_MPa", "MAE")):
                        for suffix, historical_suffix in (("mean", "mean"), ("SD", "std")):
                            errors.append(abs(row[f"{metric}_{suffix}"] - prior.loc[old, f"{row.evaluation_level}_{historical}_{historical_suffix}"]))
    if (directory / "holdout_metrics.csv").exists():
        saved = pd.read_csv(directory / "holdout_metrics.csv").set_index("partition")
        for label, part in (("holdout", "test"), ("validation", "val")):
            rows = pd.read_csv(directory / f"{label}_predictions.csv").sort_values("row_index")
            assert set(rows.row_index) == set(partitions[part])
            np.testing.assert_array_equal(rows.group_id, groups[rows.row_index])
            np.testing.assert_allclose(rows.y_true_MPa, target[rows.row_index], atol=1e-9, rtol=0)
            for key, value in both_metrics(rows.y_true_MPa, rows.y_pred_MPa, rows.group_id).items():
                errors.append(abs(value - saved.loc[label, key]))
            reference = pd.read_csv(ROOT / "results/reference" / f"{label}_reproduction.csv").sort_values("row_index")
            np.testing.assert_array_equal(rows.row_index, reference.row_index)
            errors.append(float(np.max(np.abs(rows.y_pred_MPa.to_numpy() - reference.replica_prediction.to_numpy()))))
        shap = pd.read_csv(directory / "validation_shap.csv").set_index("row_index")
        prediction = pd.read_csv(directory / "validation_predictions.csv").set_index("row_index")
        np.testing.assert_allclose(shap.sum(axis=1), prediction.loc[shap.index, "y_pred_MPa"], atol=1e-6, rtol=0)
        cat = [name for name in shap.columns if name.startswith("cat__")]
        net_importance = float(shap[cat].sum(axis=1).abs().mean())
        importance = pd.read_csv(directory / "shap_importance.csv").set_index("feature")
        errors.append(abs(net_importance - importance.loc["Processing (net across indicators)", "mean_abs_SHAP_MPa"]))
    assert errors and max(errors) < 1e-7, f"Metric/reference mismatch: {max(errors)}"
    result = {"status": "PASS", **counts, "max_numeric_difference": max(errors),
              "scope": "Arithmetic, data alignment, proxy-group separation and reference reproduction; not external validation or measurement certification."}
    write_json(directory / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)

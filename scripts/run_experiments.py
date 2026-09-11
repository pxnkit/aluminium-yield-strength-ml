"""Reproducible development comparisons and a historical holdout reproduction.

Run from the repository root: python scripts/run_experiments.py --help
No experiment selects a new model using the historical holdout.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time
import warnings

# Prevent nested CPU parallelism. Each estimator also uses a single worker.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
COMPACT = ["VEC_var", "AS_deltaAl", "EN_deltaAl", "ASD", "VEC_deltaAl", "EN_var",
           "s_avg2", "d_avg2", "m2_min", "d_avg", "d_var", "WLARGE"]
CAT_PARAMETERS = dict(iterations=300, depth=6, learning_rate=0.05, random_seed=42,
                      thread_count=1, verbose=False, allow_writing_files=False)


def clean_processing(values):
    if values.isna().any():
        raise ValueError("Missing processing labels require an explicit handling policy.")
    return (values.astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
            .replace({"Strain Harderned (Hard)": "Strain hardened",
                      "Strain Hardened (Hard)": "Strain hardened"}))


def group_ids(descriptors, processing):
    """Historical six-decimal proxy grouping, not an alloy-identity identifier."""
    return pd.factorize(descriptors.round(6).astype(str).agg("|".join, axis=1)
                        + "||" + processing)[0]


def metrics(y, prediction):
    y, prediction = np.asarray(y, float), np.asarray(prediction, float)
    if y.shape != prediction.shape or not np.isfinite(y).all() or not np.isfinite(prediction).all():
        raise ValueError("Metrics require aligned finite targets and predictions.")
    denominator = np.sum((y - y.mean()) ** 2)
    error = y - prediction
    return {"R2": float(1 - np.sum(error ** 2) / denominator) if denominator > 0 else None,
            "RMSE_MPa": float(np.sqrt(np.mean(error ** 2))),
            "MAE_MPa": float(np.mean(np.abs(error)))}


def both_metrics(y, prediction, groups):
    # XGBoost returns float32; promote before averaging to avoid rounded group means.
    y, prediction = np.asarray(y, dtype=np.float64), np.asarray(prediction, dtype=np.float64)
    means = pd.DataFrame({"group": groups, "y": y, "p": prediction}).groupby("group")[["y", "p"]].mean()
    return {**{"row_" + key: value for key, value in metrics(y, prediction).items()},
            **{"group_" + key: value for key, value in metrics(means.y, means.p).items()}}


def load_data(directory):
    desc = pd.read_csv(directory / "descriptors_with_target.csv")
    atomic = pd.read_csv(directory / "readyatomicdataset.csv")
    manifest = pd.read_csv(directory / "split_manifest_seed55.csv").sort_values("row_index").reset_index(drop=True)
    numerical = desc.drop(columns="y")
    processing = clean_processing(atomic.Processing)
    target = desc.y.to_numpy(float)
    groups = group_ids(numerical, processing)
    assert len(desc) == len(atomic) == len(manifest) == 1045
    assert numerical.shape[1] == 51 and np.isfinite(numerical.to_numpy()).all()
    assert np.array_equal(manifest.row_index, np.arange(len(desc)))
    np.testing.assert_allclose(target, atomic["Yield Strength (MPa)"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(target, manifest.y, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(groups, manifest.group_id)
    np.testing.assert_array_equal(processing, manifest.processing)
    assert len(set(groups)) == 543 and processing.nunique() == 9
    assert set(manifest.partition) == {"train", "val", "test"}
    partitions = {name: np.flatnonzero(manifest.partition.eq(name)) for name in ("train", "val", "test")}
    assert [len(partitions[name]) for name in partitions] == [838, 103, 104]
    for name, expected in zip(partitions, [434, 54, 55]):
        assert len(set(groups[partitions[name]])) == expected
        for other in partitions:
            if other != name:
                assert set(groups[partitions[name]]).isdisjoint(groups[partitions[other]])
    elements = [column for column in atomic if column not in ("Processing", "Yield Strength (MPa)")]
    assert len(elements) == 25
    np.testing.assert_allclose(atomic[elements].sum(axis=1), 100, atol=1e-6, rtol=0)
    frame = numerical.copy()
    frame["Processing"] = processing.to_numpy()
    for element in elements:
        frame["conc_" + element] = atomic[element].to_numpy()
    return frame, target, groups, partitions, list(numerical), ["conc_" + element for element in elements]


def estimator(name):
    if name == "CatBoost":
        return CatBoostRegressor(**CAT_PARAMETERS)
    if name == "Ridge":
        return Ridge(alpha=1.0)
    if name == "ElasticNet":
        return ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000)
    if name == "Mean":
        return DummyRegressor(strategy="mean")
    if name in ("RandomForest", "ExtraTrees"):
        cls = RandomForestRegressor if name == "RandomForest" else ExtraTreesRegressor
        return cls(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=1)
    if name == "HistGradientBoosting":
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=42)
    if name == "XGBoost":
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                            subsample=0.8, colsample_bytree=0.8, random_state=42,
                            verbosity=0, n_jobs=1, tree_method="hist")
    raise ValueError(f"Unknown algorithm: {name}")


def make_pipeline(name, numerical, processing=True):
    transforms = []
    if numerical:
        # Scaling is retained for all algorithms to reproduce the implemented recipe.
        transforms.append(("num", StandardScaler(), numerical))
    if processing:
        transforms.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Processing"]))
    if not transforms:
        raise ValueError("At least one input block must be supplied.")
    return Pipeline([("pre", ColumnTransformer(transforms)), ("model", estimator(name))])


def configuration_list(experiment, descriptors, concentrations):
    configurations = []
    if experiment in ("benchmark", "all"):
        configurations += [(name, "descriptors_and_processing", descriptors, True)
                           for name in ("Mean", "Ridge", "ElasticNet", "RandomForest", "ExtraTrees",
                                        "HistGradientBoosting", "XGBoost", "CatBoost")]
    if experiment in ("ablation", "all"):
        for name in ("CatBoost", "Ridge"):
            configurations += [(name, "descriptors_only", descriptors, False),
                               (name, "processing_only", [], True),
                               (name, "descriptors_and_processing", descriptors, True)]
    if experiment in ("representation", "all"):
        configurations += [("CatBoost", "concentrations_and_processing", concentrations, True),
                           ("CatBoost", "descriptors_and_processing", descriptors, True),
                           ("CatBoost", "combined_and_processing", concentrations + descriptors, True)]
    unique = {}
    for configuration in configurations:
        unique[configuration[:2]] = configuration
    return list(unique.values())


def write_json(path, content):
    def serializable(value):
        if isinstance(value, dict):
            return {key: serializable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [serializable(item) for item in value]
        if isinstance(value, float) and not np.isfinite(value):
            return str(value)  # e.g. XGBoost's missing=nan parameter, not a result.
        return value
    path.write_text(json.dumps(serializable(content), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def reproduce_holdout(frame, y, groups, partitions, destination):
    """Reproduce an already examined holdout; this is not a new validation."""
    pipeline = make_pipeline("CatBoost", COMPACT).fit(frame.iloc[partitions["train"]], y[partitions["train"]])
    records = []
    for label, partition in (("validation", "val"), ("holdout", "test")):
        idx = partitions[partition]
        prediction = pipeline.predict(frame.iloc[idx])
        pd.DataFrame({"row_index": idx, "group_id": groups[idx], "y_true_MPa": y[idx],
                      "y_pred_MPa": prediction}).to_csv(destination / f"{label}_predictions.csv", index=False)
        records.append({"partition": label, "n_rows": len(idx), "n_groups": len(set(groups[idx])),
                        **both_metrics(y[idx], prediction, groups[idx])})
    pd.DataFrame(records).to_csv(destination / "holdout_metrics.csv", index=False)
    idx = partitions["val"]
    encoded = pipeline.named_steps["pre"].transform(frame.iloc[idx])
    feature_names = list(pipeline.named_steps["pre"].get_feature_names_out())
    shap = pipeline.named_steps["model"].get_feature_importance(Pool(encoded), type="ShapValues")
    np.testing.assert_allclose(shap.sum(axis=1), pipeline.predict(frame.iloc[idx]), atol=1e-6, rtol=0)
    processing = np.array([name.startswith("cat__") for name in feature_names])
    values = [{"feature": name.removeprefix("num__"), "mean_abs_SHAP_MPa": float(np.mean(np.abs(shap[:, j])))}
              for j, name in enumerate(feature_names) if name.startswith("num__")]
    # Signed one-hot contributions must be combined BEFORE taking absolute values.
    values.append({"feature": "Processing (net across indicators)",
                   "mean_abs_SHAP_MPa": float(np.mean(np.abs(shap[:, :-1][:, processing].sum(axis=1))))})
    pd.DataFrame(values).sort_values("mean_abs_SHAP_MPa", ascending=False).to_csv(destination / "shap_importance.csv", index=False)
    pd.DataFrame(shap, columns=feature_names + ["base_value"]).assign(row_index=idx).to_csv(destination / "validation_shap.csv", index=False)


def run(args):
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError("Output directory must be empty; choose a new --output to preserve earlier results.")
    frame, y, groups, partitions, descriptors, concentrations = load_data(args.data_dir)
    configurations = configuration_list(args.experiment, descriptors, concentrations)
    seeds = list(range(200, 200 + args.repeats))
    inputs = ("al_data.csv", "descriptors_with_target.csv", "readyatomicdataset.csv", "split_manifest_seed55.csv")
    protocol = {"experiment": args.experiment, "seeds": seeds,
                "data_sha256": {name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest() for name in inputs},
                "versions": {name: importlib.metadata.version(name) for name in
                             ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "xgboost", "matplotlib")},
                "python": platform.python_version(), "platform": platform.system(),
                "resampling": "GroupShuffleSplit(test_size=0.20), seed-55 train block only; repeats overlap",
                "grouping": "51 descriptors rounded to six decimals + cleaned processing; proxies, not alloy identities",
                "preprocessing": "Train-fitted StandardScaler and one-hot processing for all algorithms, including CatBoost",
                "weighting": "Unweighted fitting; row metrics and equal-weighted group-mean evaluation",
                "selection": "No tuning or feature selection in the development comparisons",
                "configs": [{"model": name, "input_set": arm, "numerical": cols, "processing": process,
                             "parameters": estimator(name).get_params()} for name, arm, cols, process in configurations],
                "holdout": "Historical reproduction only; already examined during development",
                "compact_columns": COMPACT, "compact_parameters": CAT_PARAMETERS}
    write_json(destination / "protocol.json", protocol)
    if args.experiment == "holdout":
        reproduce_holdout(frame, y, groups, partitions, destination)
        return
    train = partitions["train"]
    scores, predictions, assignments, signatures = [], [], [], set()
    started = time.monotonic()
    for seed in seeds:
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed).split(train, groups=groups[train]))
        fit, check = train[a], train[b]
        assert set(groups[fit]).isdisjoint(groups[check])
        signatures.add(tuple(sorted(set(groups[check]))))
        for role, indices in (("fit", fit), ("evaluate", check)):
            assignments.extend({"seed": seed, "row_index": int(i), "group_id": int(groups[i]), "role": role} for i in indices)
        for name, arm, columns, processing in configurations:
            pipeline = make_pipeline(name, columns, processing)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pipeline.fit(frame.iloc[fit], y[fit])
                prediction = pipeline.predict(frame.iloc[check])
            scores.append({"seed": seed, "model": name, "input_set": arm,
                           "n_fit_rows": len(fit), "n_eval_rows": len(check), "n_eval_groups": len(set(groups[check])),
                           "n_unseen_processing_rows": int((~frame.iloc[check].Processing.isin(frame.iloc[fit].Processing)).sum()),
                           "warnings": " | ".join(str(item.message) for item in caught),
                           **both_metrics(y[check], prediction, groups[check])})
            predictions.extend({"seed": seed, "model": name, "input_set": arm, "row_index": int(i),
                                "group_id": int(groups[i]), "y_true_MPa": float(y[i]), "y_pred_MPa": float(p)}
                               for i, p in zip(check, prediction))
        pd.DataFrame(scores).to_csv(destination / "per_resample_metrics.csv", index=False)
        print(f"Resample {seed - 199}/{args.repeats}: {len(scores)} fits, {time.monotonic() - started:.1f} s", flush=True)
    assert len(signatures) == len(seeds)
    pd.DataFrame(predictions).to_csv(destination / "predictions.csv", index=False)
    pd.DataFrame(assignments).to_csv(destination / "resample_assignments.csv", index=False)
    scores = pd.DataFrame(scores)
    summary = []
    for (name, arm), rows in scores.groupby(["model", "input_set"], sort=False):
        for level in ("row", "group"):
            record = {"model": name, "input_set": arm, "evaluation_level": level, "n_resamples": len(rows)}
            for metric in ("R2", "RMSE_MPa", "MAE_MPa"):
                values = rows[f"{level}_{metric}"]
                record[f"{metric}_mean"] = values.mean()
                record[f"{metric}_SD"] = values.std(ddof=1)
            summary.append(record)
    pd.DataFrame(summary).to_csv(destination / "summary.csv", index=False)
    if args.experiment == "all":
        reproduce_holdout(frame, y, groups, partitions, destination)
    print("Complete. Run scripts/verify_results.py on this output directory.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["all", "benchmark", "ablation", "representation", "holdout"], default="all")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "run")
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if not 2 <= args.repeats <= 25:
        parser.error("--repeats must be between 2 (smoke test) and 25 (reported comparison)")
    run(args)

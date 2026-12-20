"""Replay or refit the paper-revision benchmarks on the archived splits."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from catboost import Pool
from joblib import Parallel, delayed

from run_experiments import COMPACT, both_metrics, load_data, make_pipeline

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results" / "paper_revision"
KEYS = ["protocol", "split", "model", "inputs"]
ARMS = ("C_P", "D_P", "CD_P")


def jobs_for(splits):
    for spec in splits:
        for model in ("CatBoost", "ExtraTrees", "XGBoost"):
            for arm in ARMS:
                yield spec, model, arm
        if spec["protocol"] in ("current_groups_25", "composition_5fold"):
            yield spec, "CatBoost", "compact_selected"
        if spec["protocol"] == "internal_holdout":
            yield spec, "CatBoost", "compact_fixed"


def select_compact(frame, target, train, descriptors):
    subset = frame.iloc[train]
    pipe = make_pipeline("CatBoost", descriptors).fit(subset, target[train])
    encoded = pipe["pre"].transform(subset)
    shap = pipe["model"].get_feature_importance(Pool(encoded), type="ShapValues")[:, :-1]
    names = list(pipe["pre"].get_feature_names_out())
    rank = pd.Series({c: np.abs(shap[:, names.index("num__" + c)]).mean()
                      for c in descriptors}).sort_values(ascending=False)
    corr = subset[descriptors].corr().abs()
    chosen = []
    for name in rank.index:
        if all(corr.loc[name, old] <= 0.95 for old in chosen):
            chosen.append(name)
        if len(chosen) == 12:
            break
    return chosen


def fit(job, frame, target, arms, descriptors):
    spec, model, arm = job
    train, test = spec["train"], spec["test"]
    cols = (select_compact(frame, target, train, descriptors)
            if arm == "compact_selected" else arms[arm])
    pipe = make_pipeline(model, cols).fit(frame.iloc[train], target[train])
    return pd.DataFrame({
        "protocol": spec["protocol"], "split": spec["split"], "model": model,
        "inputs": arm, "row_index": test, "y_true_MPa": target[test],
        "y_pred_MPa": pipe.predict(frame.iloc[test]),
    })


def inventory(data):
    hashes = json.loads((REFERENCE / "input_hashes.json").read_text())
    for name, expected in hashes.items():
        actual = hashlib.sha256((data / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Paper input differs from archived input: {name}")
    frame, target, groups, partitions, descriptors, concentrations = load_data(data)
    comp = pd.factorize(frame[concentrations].round(6).astype(str).agg("|".join, axis=1))[0]
    if len(set(comp)) != 341:
        raise ValueError("Unexpected composition inventory")
    splits = json.loads((REFERENCE / "splits.json").read_text())
    for spec in splits:
        protocol, train, test = spec["protocol"], spec["train"], spec["test"]
        if (not train or not test or len(set(train + test)) != len(train) + len(test)
                or min(train + test) < 0 or max(train + test) >= len(frame)):
            raise ValueError(f"Invalid rows: {protocol} / {spec['split']}")
        if protocol == "composition_5fold" and set(comp[train]) & set(comp[test]):
            raise ValueError("Composition overlap")
        if protocol in ("current_groups_25", "internal_holdout") and set(groups[train]) & set(groups[test]):
            raise ValueError("Descriptor-processing group overlap")
        if protocol == "current_groups_25" and not set(train + test) <= set(partitions["train"]):
            raise ValueError("Resample outside the development set")
        if protocol.startswith("element_"):
            x = frame["conc_" + spec["split"]].to_numpy()
            threshold = 0 if protocol == "element_strict_zero" else 0.05
            if np.any(x[train] > threshold) or not np.array_equal(np.sort(test), np.flatnonzero(x > 0.05)):
                raise ValueError("Element split does not match the stated threshold")
    return frame, target, groups, descriptors, concentrations, splits


def evaluate(predictions, jobs, target, groups):
    by_key = dict(tuple(predictions.groupby(KEYS, sort=False)))
    scores = []
    for spec, model, arm in jobs:
        key = (spec["protocol"], spec["split"], model, arm)
        test = np.asarray(spec["test"])
        part = by_key.pop(key).set_index("row_index")
        if not part.index.is_unique or set(part.index) != set(test):
            raise ValueError(f"Wrong prediction membership: {key}")
        part = part.loc[test]
        np.testing.assert_allclose(part["y_true_MPa"], target[test], rtol=0, atol=1e-10)
        if not np.isfinite(part["y_pred_MPa"]).all():
            raise ValueError(f"Nonfinite prediction: {key}")
        scores.append(dict(zip(KEYS, key), n_test=len(test),
                           **both_metrics(target[test], part["y_pred_MPa"].to_numpy(), groups[test])))
    if by_key:
        raise ValueError("Unexpected prediction blocks")
    return pd.DataFrame(scores)


def summarize(scores, predictions, groups, output):
    metrics = [c for c in scores if c.startswith(("row_", "group_"))]
    matched = scores[scores["protocol"].isin(["current_groups_25", "composition_5fold"])]
    summaries = matched.groupby(["protocol", "model", "inputs"])[metrics].agg(["mean", "std"])
    summaries.columns = ["_".join(pair) for pair in summaries.columns]
    summaries.to_csv(output / "matched_summary.csv")
    pooled = []
    for (protocol, model, arm), frame in predictions[
            predictions["protocol"].isin(["composition_5fold", "cluster_8fold"])].groupby(
                ["protocol", "model", "inputs"]):
        pooled.append(dict(protocol=protocol, model=model, inputs=arm, n_rows=len(frame),
                           **both_metrics(frame.y_true_MPa.to_numpy(), frame.y_pred_MPa.to_numpy(),
                                          groups[frame.row_index.to_numpy()])))
    pd.DataFrame(pooled).to_csv(output / "pooled_predictions_metrics.csv", index=False)
    scores[scores.protocol.str.startswith("element_")].to_csv(output / "element_out.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["verify", "refit"])
    parser.add_argument("--scope", choices=["smoke", "all"], default="all")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "paper_revision")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    frame, target, groups, desc, conc, splits = inventory(args.data)
    jobs = list(jobs_for(splits))
    if args.scope == "smoke":
        jobs = [j for j in jobs if j[1] == "CatBoost" and (
            (j[0]["protocol"] == "internal_holdout" and j[2] == "compact_fixed") or
            (j[0]["protocol"] == "element_strict_zero" and j[0]["split"] in ("Cu", "Li")
             and j[2] in ("C_P", "D_P")))]
    reference = pd.read_csv(REFERENCE / "metrics.csv", dtype={"split": str}).set_index(KEYS)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode == "verify":
        archive = pd.read_csv(REFERENCE / "predictions.csv.gz", dtype={"split": str})
        wanted = pd.MultiIndex.from_tuples(
            [(s["protocol"], s["split"], m, a) for s, m, a in jobs], names=KEYS)
        predictions = archive[archive.set_index(KEYS).index.isin(wanted)] if args.scope == "smoke" else archive
    else:
        arms = dict(C_P=conc, D_P=desc, CD_P=conc + desc, compact_fixed=COMPACT)
        predictions = pd.concat(Parallel(n_jobs=args.workers)(
            delayed(fit)(job, frame, target, arms, desc) for job in jobs), ignore_index=True)
        predictions.to_csv(args.output / "predictions.csv.gz", index=False,
                           compression={"method": "gzip", "mtime": 0})
    scores = evaluate(predictions, jobs, target, groups)
    compared = scores.set_index(KEYS)
    metrics = [c for c in scores if c.startswith(("row_", "group_"))]
    expected = reference.loc[compared.index]
    np.testing.assert_array_equal(compared["n_test"], expected["n_test"])
    delta = (compared[metrics] - expected[metrics]).abs()
    delta.to_csv(args.output / "absolute_metric_differences.csv")
    scores.to_csv(args.output / "metrics.csv", index=False)
    summarize(scores, predictions, groups, args.output)
    # Refits report deviations; their numerical identity depends on the platform.
    print(f"{args.mode}: {len(scores)} runs; maximum absolute metric differences:")
    print(delta.max().to_string())
    if args.mode == "verify":
        for col in metrics:
            np.testing.assert_allclose(compared[col], expected[col], rtol=0,
                                       atol=1e-8 if col.endswith("_R2") else 1e-6)
        print("PASS: archive membership, targets, and all metric tolerances")


if __name__ == "__main__":
    main()

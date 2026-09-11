"""Recalculate score tables from saved predictions, without refitting any model.

This explicitly overwrites only the two derived metric/summary CSVs in the
specified result directory. Prediction and split files are never changed.
"""
import argparse
from pathlib import Path
import pandas as pd
from run_experiments import both_metrics


def recompute(directory):
    predictions = pd.read_csv(directory / "predictions.csv")
    scores = pd.read_csv(directory / "per_resample_metrics.csv").set_index(["seed", "model", "input_set"])
    for key, rows in predictions.groupby(["seed", "model", "input_set"]):
        for metric, value in both_metrics(rows.y_true_MPa, rows.y_pred_MPa, rows.group_id).items():
            scores.loc[key, metric] = value
    scores = scores.reset_index()
    summaries = []
    for (model, arm), rows in scores.groupby(["model", "input_set"], sort=False):
        for level in ("row", "group"):
            record = {"model": model, "input_set": arm, "evaluation_level": level, "n_resamples": len(rows)}
            for metric in ("R2", "RMSE_MPa", "MAE_MPa"):
                values = rows[f"{level}_{metric}"]
                record[f"{metric}_mean"] = values.mean()
                record[f"{metric}_SD"] = values.std(ddof=1)
            summaries.append(record)
    scores.to_csv(directory / "per_resample_metrics.csv", index=False)
    pd.DataFrame(summaries).to_csv(directory / "summary.csv", index=False)
    print("Score tables recomputed from unchanged saved predictions, with float64 group aggregation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    recompute(parser.parse_args().directory)

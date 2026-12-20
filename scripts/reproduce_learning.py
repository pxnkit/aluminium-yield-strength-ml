"""Refit the paper SI learning curves on fixed composition-disjoint folds."""
import argparse
from pathlib import Path

from benchmark import ROOT, inventory
from run_experiments import make_pipeline, metrics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed


def calculate(model, arm, frac, seed, fold, cols, frame, y, comp):
    train, test = np.asarray(fold["train"]), np.asarray(fold["test"])
    unique = np.unique(comp[train])
    if frac < 100:
        perm = np.random.default_rng(seed + 100 * int(fold["split"])).permutation(unique)
        train = train[np.isin(comp[train], perm[:max(2, int(np.ceil(len(unique) * frac / 100)))])]
    prediction = make_pipeline(model, cols).fit(frame.iloc[train], y[train]).predict(frame.iloc[test])
    return pd.DataFrame(dict(model=model, arm=arm, fraction=frac, subseed=seed,
                             composition_id=comp[test], n_train=len(train),
                             n_train_compositions=len(set(comp[train])), y=y[test], prediction=prediction))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Only CatBoost at 100%%")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "paper_learning")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    frame, y, _, desc, conc, splits = inventory(ROOT / "data")
    comp = pd.factorize(frame[conc].round(6).astype(str).agg("|".join, axis=1))[0]
    jobs = []
    for fold in [s for s in splits if s["protocol"] == "composition_5fold"]:
        for model in (["CatBoost"] if args.smoke else ["CatBoost", "ExtraTrees", "XGBoost"]):
            for arm, cols in dict(C=conc, D=desc, CD=conc + desc).items():
                for frac in ([100] if args.smoke else [20, 40, 60, 80, 100]):
                    for seed in ([-1] if frac == 100 else [1101, 1102, 1103]):
                        jobs.append((model, arm, frac, seed, fold, cols))
    parts = Parallel(n_jobs=args.workers)(delayed(calculate)(*job, frame, y, comp) for job in jobs)
    predictions = pd.concat(parts, keys=range(len(parts)), names=["fit", "row"]).reset_index()
    predictions["ae"] = (predictions.prediction - predictions.y).abs()
    rows = []
    for (model, arm, frac), part in predictions.groupby(["model", "arm", "fraction"]):
        averaged = part.groupby(["subseed", "composition_id"]).ae.mean().groupby("composition_id").mean()
        rng = np.random.default_rng(881)
        errors = averaged.to_numpy()
        lo, hi = np.quantile(errors[rng.integers(0, len(errors), (2000, len(errors)))].mean(axis=1), [.025, .975])
        seeds = [metrics(s.y, s.prediction) for _, s in part.groupby("subseed")]
        fits = part.drop_duplicates("fit")
        rows.append(dict(model=model, arm=arm, fraction=frac, balanced_MAE=averaged.mean(),
                         ci_low=lo, ci_high=hi, row_MAE=np.mean([s["MAE_MPa"] for s in seeds]),
                         row_R2=np.mean([s["R2"] for s in seeds]), train_compositions_mean=fits.n_train_compositions.mean(),
                         train_rows_mean=fits.n_train.mean(), n_subset_orders=len(seeds)))
    keys = ["model", "arm", "fraction"]
    table = pd.DataFrame(rows).set_index(keys)
    baseline = pd.read_csv(ROOT / "results" / "analysis" / "learning_curve_summary.csv").set_index(keys).loc[table.index]
    args.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output / "learning_curve_summary.csv")
    (table - baseline).to_csv(args.output / "delta_from_reference.csv")
    fig, axes = plt.subplots(1, len(table.index.unique("model")), squeeze=False,
                             figsize=(10, 3.5), layout="constrained")
    for ax, (model, part) in zip(axes.ravel(), table.reset_index().groupby("model")):
        for arm, values in part.groupby("arm"):
            ax.plot(values.fraction, values.balanced_MAE, marker="o", label=arm)
        ax.set(title=model, xlabel="Training compositions (%)", ylabel="Composition-balanced MAE (MPa)")
        ax.legend()
    fig.savefig(args.output / "learning_curves.png", dpi=200)
    print(f"{len(jobs)} fits; max absolute row MAE difference versus reference: "
          f"{(table.row_MAE - baseline.row_MAE).abs().max():.6g} MPa")


if __name__ == "__main__":
    main()

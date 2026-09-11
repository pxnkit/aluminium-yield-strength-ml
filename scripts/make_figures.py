"""Create figures and a results page directly from numerical release artifacts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from run_experiments import ROOT


def main(results, destination, report):
    destination.mkdir(parents=True, exist_ok=True)
    # Optional exact Latin Modern font; fall back without silently claiming it is installed.
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = "Latin Modern Roman" if "Latin Modern Roman" in available else "DejaVu Serif"
    plt.rcParams.update({"font.family": family, "font.size": 11, "axes.labelsize": 12,
                         "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "svg.fonttype": "none", "pdf.fonttype": 42, "axes.titleweight": "normal"})
    summary = pd.read_csv(results / "summary.csv")
    colors = {"CatBoost": "#A95538", "Ridge": "#347BA2"}
    inputs = ["descriptors_only", "processing_only", "descriptors_and_processing"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), layout="constrained")
    for ax, level, panel in zip(axes, ("row", "group"), ("a", "b")):
        for offset, model in zip((-0.08, 0.08), ("CatBoost", "Ridge")):
            rows = summary.loc[summary.model.eq(model) & summary.evaluation_level.eq(level)].set_index("input_set").loc[inputs]
            ax.errorbar(np.arange(3) + offset, rows.R2_mean, yerr=rows.R2_SD, fmt="o", capsize=4,
                        markersize=6, color=colors[model], label=model, elinewidth=1.2)
        ax.set_xticks(range(3), ["Descriptors\nonly", "Processing\nonly", "Both"])
        ax.set_ylim(0.3, 1.0)
        ax.set_ylabel("Held-out " + ("row" if level == "row" else "group-mean") + r" $R^2$")
        ax.set_title(f"({panel}) " + ("Reported measurements" if level == "row" else "Equal-weighted proxy groups"), loc="left", pad=12)
        ax.legend(frameon=False, loc="upper left")
    fig.get_layout_engine().set(h_pad=0.12, w_pad=0.18)
    for extension in ("png", "svg"):
        fig.savefig(destination / f"input_ablation.{extension}", dpi=300)
    plt.close(fig)

    rows = pd.read_csv(results / "holdout_predictions.csv")
    means = rows.groupby("group_id")[["y_true_MPa", "y_pred_MPa"]].mean()
    holdout = pd.read_csv(results / "holdout_metrics.csv").set_index("partition").loc["holdout"]
    fig, ax = plt.subplots(figsize=(5.5, 5.1), layout="constrained")
    ax.plot([0, 700], [0, 700], "--", color="#777777", linewidth=1.1, label="Ideal agreement")
    ax.scatter(means.y_true_MPa, means.y_pred_MPa, s=30, color="#347BA2", alpha=0.85, edgecolors="none")
    ax.set(xlim=(0, 700), ylim=(0, 700), xlabel="Measured group-mean yield strength (MPa)",
           ylabel="Predicted group-mean yield strength (MPa)", aspect="equal")
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.97, 0.05, f"$R^2$ = {holdout.group_R2:.3f}\nRMSE = {holdout.group_RMSE_MPa:.1f} MPa\n"
            f"MAE = {holdout.group_MAE_MPa:.1f} MPa\n55 proxy groups", transform=ax.transAxes, ha="right", va="bottom")
    for extension in ("png", "svg"):
        fig.savefig(destination / f"internal_holdout.{extension}", dpi=300)
    plt.close(fig)

    importance = pd.read_csv(results / "shap_importance.csv").sort_values("mean_abs_SHAP_MPa")
    importance["label"] = importance.feature.replace({"Processing (net across indicators)": "Processing (net)"})
    fig, ax = plt.subplots(figsize=(7.1, 5.0), layout="constrained")
    shades = ["#A95538" if name.startswith("Processing") else "#347BA2" for name in importance.feature]
    ax.hlines(np.arange(len(importance)), 0, importance.mean_abs_SHAP_MPa, colors=shades, linewidth=1.2)
    ax.scatter(importance.mean_abs_SHAP_MPa, np.arange(len(importance)), color=shades, s=24)
    for j, value in enumerate(importance.mean_abs_SHAP_MPa):
        ax.text(value + 0.6, j, f"{value:.1f}", va="center", fontsize=10)
    ax.set_yticks(np.arange(len(importance)), importance.label)
    ax.set(xlim=(0, 55), xlabel="Mean absolute SHAP value (MPa)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for extension in ("png", "svg"):
        fig.savefig(destination / f"validation_shap.{extension}", dpi=300)
    plt.close(fig)

    benchmark = summary.loc[summary.input_set.eq("descriptors_and_processing") & summary.evaluation_level.eq("row")].sort_values("R2_mean", ascending=False)
    lines = ["# Release results", "", "All tables below are generated from `results/release`, not transcribed from a manuscript.", "",
             "## Matched algorithm comparison", "", "All 51 descriptors plus one-hot processing; 25 group-aware development resamples.", "",
             "| Algorithm | Row R², mean ± SD | RMSE (MPa), mean ± SD | MAE (MPa), mean ± SD |",
             "|---|---:|---:|---:|"]
    for _, r in benchmark.iterrows():
        lines.append(f"| {r.model} | {r.R2_mean:.3f} ± {r.R2_SD:.3f} | {r.RMSE_MPa_mean:.1f} ± {r.RMSE_MPa_SD:.1f} | {r.MAE_MPa_mean:.1f} ± {r.MAE_MPa_SD:.1f} |")
    lines += ["", "This is a fresh comparison using the packaged environment and shared seed-55 training block. Its ranking does not reselect the historical compact model or establish statistical superiority. Resample SD is descriptive, not an independent-experiment confidence interval.", "",
              "## Input ablation", "", "![Matched input ablation](../figures/input_ablation.png)", "",
              "Each point is the mean over 25 overlapping resamples; error bars are one sample SD. Panel (a) weights reported rows equally. Panel (b) averages targets and predictions inside each proxy group before evaluating and weights groups equally. The grouping definition is unchanged across input blocks. No independent-repeat confidence interval is implied.", "",
              "## Representation comparison", "", "CatBoost; all arms include processing. Primary equal-group evaluation:", "",
              "| Numerical inputs | Group-mean R², mean ± SD | RMSE (MPa), mean ± SD |", "|---|---:|---:|"]
    labels = {"concentrations_and_processing": "25 atomic concentrations", "descriptors_and_processing": "51 descriptors", "combined_and_processing": "All 76 numerical inputs"}
    for arm, label in labels.items():
        r = summary.loc[summary.model.eq("CatBoost") & summary.input_set.eq(arm) & summary.evaluation_level.eq("group")].iloc[0]
        lines.append(f"| {label} | {r.R2_mean:.3f} ± {r.R2_SD:.3f} | {r.RMSE_MPa_mean:.1f} ± {r.RMSE_MPa_SD:.1f} |")
    lines += ["", "The mean errors are similar. These values do not demonstrate that the supplied descriptors improve prediction over concentrations or establish equivalence.", "",
              "## Historical internal holdout", "", "![Internal holdout parity](../figures/internal_holdout.png)", "",
              "Each point represents the measured and predicted mean for one of 55 descriptor–processing proxy groups. The dashed line indicates equality, not a fitted regression. The already examined holdout is not independent external validation; no prediction interval or certified domain flag is shown.", "",
              "## Compact-model SHAP", "", "![Validation SHAP](../figures/validation_shap.png)", "",
              "Mean absolute Tree SHAP values on 103 validation rows for the historical 12-descriptor CatBoost model. Processing is the mean absolute net signed contribution across its one-hot indicators. The numerical feature names match the supplied dataset. Attributions explain the fitted predictions and do not establish causal mechanisms.", "",
              "## Numerical evidence", "", "- [Release summary](../results/release/summary.csv)", "- [Per-resample metrics](../results/release/per_resample_metrics.csv)",
              "- [Predictions](../results/release/predictions.csv)", "- [Resample assignments](../results/release/resample_assignments.csv)",
              "- [Protocol and versions](../results/release/protocol.json)", "- [Verification report](../results/release/verification.json)",
              "- [Dataset audit](../results/dataset_audit/audit.json)", "", "See [limitations](limitations.md) for the scope of these checks.", ""]
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text("\n".join(lines), encoding="utf-8")
    print(f"Figures written to {destination}; font: {family}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results/release")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/figures")
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    main(args.results, args.output, args.report)

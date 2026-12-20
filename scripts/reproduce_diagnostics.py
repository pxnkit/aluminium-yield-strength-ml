"""Recompute compact holdout subgroup errors, interval, domain and SHAP summaries."""
import argparse
from pathlib import Path

from reproduce_revision import ROOT, inventory
from run_experiments import COMPACT

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "paper_diagnostics")
    args = parser.parse_args()
    frame, y, groups, _, _, splits = inventory(ROOT / "data")
    release = ROOT / "results" / "release"
    holdout = pd.read_csv(release / "holdout_predictions.csv")
    val = pd.read_csv(release / "validation_predictions.csv").set_index("row_index")
    train = next(s["train"] for s in splits if s["protocol"] == "internal_holdout")
    test = holdout.row_index.to_numpy()
    err = holdout.y_pred_MPa.to_numpy() - y[test]
    np.testing.assert_allclose(holdout.y_true_MPa, y[test], rtol=0, atol=1e-10)
    validated = np.sort((val.y_pred_MPa - val.y_true_MPa).abs().to_numpy())
    quantile = float(validated[int(np.ceil((len(val) + 1) * 0.9)) - 1])
    scaler = StandardScaler().fit(frame.iloc[train][COMPACT])
    train_x, test_x = scaler.transform(frame.iloc[train][COMPACT]), scaler.transform(frame.iloc[test][COMPACT])
    knn = NearestNeighbors(n_neighbors=5).fit(train_x)
    # Request six for training against itself (one distance is a self-match).
    dist = knn.kneighbors(train_x, n_neighbors=6)[0][:, 1:].mean(axis=1)
    threshold = np.quantile(dist, 0.95)
    flagged = knn.kneighbors(test_x)[0].mean(axis=1) > threshold
    shap = pd.read_csv(release / "validation_shap.csv").set_index("row_index")
    values = shap.filter(regex=r"^(num__|cat__)")
    np.testing.assert_allclose(shap.base_value + values.sum(axis=1), val.loc[shap.index, "y_pred_MPa"],
                               rtol=0, atol=1e-6)
    processing = values.filter(regex=r"^cat__")
    summed, net = processing.abs().mean().sum(), processing.sum(axis=1).abs().mean()
    np.testing.assert_allclose([summed, net, quantile], [74.2, 47.1, 86.9], rtol=0, atol=0.05)
    assert int(flagged.sum()) == 5 and int((np.abs(err) <= quantile).sum()) == 94
    labels = ["YS < 150", "150 <= YS < 300", "300 <= YS < 450", "YS >= 450"]
    strata = dict(YS_bin=pd.cut(y[test], [-np.inf, 150, 300, 450, np.inf], labels=labels, right=False),
                  processing=frame.iloc[test].Processing.to_numpy(), domain=np.where(flagged, "flagged", "other"))
    rows = []
    for dim, stratum in strata.items():
        for value in pd.unique(stratum):
            mask = stratum == value
            rows.append(dict(dimension=dim, subset=value, n_test_rows=int(mask.sum()),
                             n_test_groups=len(set(groups[test[mask]])), MAE_MPa=np.abs(err[mask]).mean(),
                             mean_bias_MPa=err[mask].mean()))
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "subgroup_errors.csv", index=False)
    pd.DataFrame([dict(processing_sum_abs_MPa=summed, processing_net_MPa=net, interval_half_width_MPa=quantile,
                       covered_rows=int((np.abs(err) <= quantile).sum()), total_rows=len(test),
                       domain_threshold=threshold, flagged_rows=int(flagged.sum()))]).to_csv(
        args.output / "diagnostics.csv", index=False)
    print(f"Processing SHAP (sum, net): {summed:.3f}, {net:.3f} MPa; "
          f"interval: ±{quantile:.2f} MPa; flagged rows: {flagged.sum()}/{len(test)}.")


if __name__ == "__main__":
    main()

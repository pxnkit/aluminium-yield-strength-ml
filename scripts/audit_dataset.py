"""Descriptive dataset analysis; does not feed whole-dataset statistics into fitting."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from run_experiments import ROOT, clean_processing, load_data, write_json


def audit(destination):
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise FileExistsError("Use a new output directory to preserve previous analyses.")
    frame, y, groups, partitions, descriptors, elements = load_data(ROOT / "data")
    raw = pd.read_csv(ROOT / "data/al_data.csv")
    retained = raw.loc[raw["Yield Strength (MPa)"].notna()].reset_index(drop=True)
    assert len(raw) == 1154 and len(retained) == 1045
    np.testing.assert_allclose(retained["Yield Strength (MPa)"], y, atol=1e-9, rtol=0)
    np.testing.assert_array_equal(clean_processing(retained.Processing), frame.Processing)
    atomic = pd.read_csv(ROOT / "data/readyatomicdataset.csv")
    composition = atomic[[element.removeprefix("conc_") for element in elements]]
    composition_ids = pd.factorize(composition.round(6).astype(str).agg("|".join, axis=1))[0]
    rows = pd.DataFrame({"row_index": np.arange(len(y)), "group_id": groups,
                         "composition_id": composition_ids, "processing": frame.Processing, "YS_MPa": y})
    summary = rows.groupby("processing").YS_MPa.agg(n="count", mean_MPa="mean", SD_MPa="std",
                                                    median_MPa="median", min_MPa="min", max_MPa="max")
    summary.to_csv(destination / "processing_summary.csv")
    grouped = rows.groupby("group_id").agg(n_rows=("YS_MPa", "size"), mean_YS_MPa=("YS_MPa", "mean"),
                 SD_YS_MPa=("YS_MPa", "std"), min_YS_MPa=("YS_MPa", "min"), max_YS_MPa=("YS_MPa", "max"),
                 processing=("processing", "first"))
    grouped["range_YS_MPa"] = grouped.max_YS_MPa - grouped.min_YS_MPa
    grouped.to_csv(destination / "descriptor_processing_groups.csv")
    comp = rows.groupby("composition_id").agg(n_rows=("YS_MPa", "size"), n_processing=("processing", "nunique"),
                 mean_YS_MPa=("YS_MPa", "mean"), min_YS_MPa=("YS_MPa", "min"), max_YS_MPa=("YS_MPa", "max"))
    comp.to_csv(destination / "composition_groups.csv")
    rows.to_csv(destination / "row_group_mapping.csv", index=False)
    corr = []
    for col in composition:
        corr.append({"element": col, "Pearson_r_with_YS": composition[col].corr(pd.Series(y)) if composition[col].nunique() > 1 else np.nan,
                     "n": len(y), "concentration_unit": "atomic percent", "zeros_included": True})
    pd.DataFrame(corr).to_csv(destination / "element_YS_correlations.csv", index=False)
    frame[descriptors].corr().to_csv(destination / "descriptor_Pearson_correlations.csv")
    frame[descriptors].corr(method="spearman").to_csv(destination / "descriptor_Spearman_correlations.csv")
    pca = PCA().fit(StandardScaler().fit_transform(frame[descriptors]))
    pd.DataFrame({"component": np.arange(1, len(descriptors) + 1),
                  "explained_variance_fraction": pca.explained_variance_ratio_,
                  "cumulative_fraction": np.cumsum(pca.explained_variance_ratio_)}).to_csv(destination / "descriptor_PCA.csv", index=False)
    quartiles = rows.groupby("processing").YS_MPa.quantile([0.25, 0.75]).unstack()
    outlier = rows.copy()
    outlier["lower_fence_MPa"] = outlier.processing.map(quartiles[0.25] - 1.5 * (quartiles[0.75] - quartiles[0.25]))
    outlier["upper_fence_MPa"] = outlier.processing.map(quartiles[0.75] + 1.5 * (quartiles[0.75] - quartiles[0.25]))
    outlier["flag_1p5_IQR"] = (outlier.YS_MPa < outlier.lower_fence_MPa) | (outlier.YS_MPa > outlier.upper_fence_MPa)
    outlier.to_csv(destination / "outlier_flags.csv", index=False)
    missing = raw.isna().sum().rename("missing_rows").to_frame()
    missing["included_as_ML_predictor"] = False
    missing.loc["Processing", "included_as_ML_predictor"] = True
    missing["note"] = "Raw field; elemental data are separately supplied as atomic percentages."
    missing.loc["Yield Strength (MPa)", "note"] = "Target, never a predictor."
    missing.loc["Tensile Strength (MPa)", "note"] = "Excluded predictor: may be unavailable at prediction time and act as a target proxy."
    missing.to_csv(destination / "raw_variable_inventory.csv")
    write_json(destination / "audit.json", {
        "source_rows": len(raw), "missing_YS_excluded": len(raw) - len(retained),
        "retained_targets_and_processing_match_in_order": True,
        "rows": len(y), "descriptors": len(descriptors), "proxy_groups": len(set(groups)),
        "rows_in_repeated_proxy_groups": int(pd.Series(groups).duplicated(keep=False).sum()),
        "processing_classes": int(frame.Processing.nunique()), "YS_range_MPa": [float(y.min()), float(y.max())],
        "composition_groups_with_multiple_processing_classes": int(comp.n_processing.gt(1).sum()),
        "composition_grouping_precision": "Six decimal places in atomic percent; not alloy identity",
        "outlier_flags_not_removed": int(outlier.flag_1p5_IQR.sum()),
        "partition_rows": {key: len(value) for key, value in partitions.items()},
        "dataset_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / "data").glob("*.csv")},
        "scope": "Descriptive row-weighted summaries. Correlations are not causal; PCA is unsupervised and not used in the predictive pipeline. Original measurements and descriptor derivations are not independently certified."
    })
    print("Dataset audit complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/dataset_audit")
    audit(parser.parse_args().output)

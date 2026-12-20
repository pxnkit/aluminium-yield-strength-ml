"""Recompute the supplementary two-panel PCA from the deposited inputs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from reproduce_revision import ROOT, inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "paper_pca")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame, y, _, desc, conc, _ = inventory(ROOT / "data")
    solutes = [name for name in conc if name != "conc_Al" and frame[name].nunique() > 1]
    fig, axes = plt.subplots(1, 2, layout="constrained", figsize=(10, 4))
    for ax, columns, label, name, expected in zip(
        axes, [desc, solutes], ["(a) Descriptors", "(b) Alloying-element concentrations"],
        ["descriptors", "concentrations"], [48.03, 19.40],
    ):
        model = PCA(svd_solver="full")
        x = model.fit_transform(StandardScaler().fit_transform(frame[columns]))
        ratio = model.explained_variance_ratio_
        np.testing.assert_allclose(100 * ratio[:2].sum(), expected, rtol=0, atol=0.005)
        pd.DataFrame({"component": np.arange(1, 1 + len(ratio)), "variance_ratio": ratio,
                      "cumulative_ratio": ratio.cumsum()}).to_csv(args.output / f"{name}_variance.csv", index=False)
        pd.DataFrame({"row_index": np.arange(len(y)), "PC1": x[:, 0], "PC2": x[:, 1],
                      "measured_yield_strength_MPa": y}).to_csv(args.output / f"{name}_scores.csv", index=False)
        order = np.random.default_rng(42).permutation(len(y))
        scatter = ax.scatter(x[order, 0], x[order, 1], c=y[order], vmin=y.min(), vmax=y.max(),
                             cmap="viridis", s=13, alpha=0.76)
        ax.set(title=label, xlabel=f"PC1 ({ratio[0]:.1%})", ylabel=f"PC2 ({ratio[1]:.1%})")
        print(f"{name}: first two PCs explain {100 * ratio[:2].sum():.2f}%")
    fig.colorbar(scatter, ax=axes, label="Measured yield strength (MPa)")
    fig.savefig(args.output / "pca_comparison.png", dpi=250)


if __name__ == "__main__":
    main()

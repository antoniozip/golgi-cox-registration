"""Figure 6: case - control in the smaller-arbor angle and the lateral share, every cortical area, below L1, both hemispheres.

One column per model, one row per area; bar = bootstrap 95 % interval, filled = raw exact p < 0.05, pale = area with weak
sampling or a wrong pia reference (script 48). SSp-hl (script 42) is the top row for reference.
Run from neurites/: uv run python ../analysis-output/regions/49_fig6_cortex_branches.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

import methods_fig_common as C

HERE = Path(__file__).resolve().parent
MODELS = ("MIA", "SNL", "BTZ")
READOUTS = [("theta_smaller", "smaller-arbor angle (°)"), ("f_lateral", "lateral share of length")]


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    C.setup()
    C.OUT = HERE / "figures"
    X, K = _load("cortex_47", "47_lateral_branches_cortex.py"), _load("checks_48", "48_cortex_branch_checks.py")
    hl = pd.read_csv(HERE / "lateral_branch_tests.csv").query("family == 'primary'").assign(region="SSp-hl")
    Z = pd.concat([hl, pd.read_csv(HERE / "lateral_branches_cortex_tests.csv").query("family == 'main'")])
    Z = Z[(Z.band == "below L1") & (Z["mode"] == "both hemispheres")]
    order = ["SSp-hl", *X.AREAS.values()]
    fig, axes = plt.subplots(2, 3, figsize=(C.FULL_W, 9.6), sharey=True, sharex="row")
    for i, (metric, label) in enumerate(READOUTS):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            d = Z[(Z.metric == metric) & (Z.model == model)].set_index("region")
            for y, region in enumerate(order):
                z, c = d.loc[region], C.MUTED if region in K.WEAK else C.INK
                if pd.isna(z.p):
                    ax.text(0, y, "too few animals", fontsize=5.5, color=C.MUTED, ha="center", va="center",
                            bbox={"fc": "white", "ec": "none", "pad": 0.5})
                    continue
                ax.plot([z.ci_lo, z.ci_hi], [y, y], color=c, lw=1.1)
                ax.plot(z["diff"], y, "o", ms=4, mec=c, mfc=c if z.p < 0.05 else "white", zorder=3)
            ax.axvline(0, color=C.MUTED, lw=0.7, ls="--", zorder=1)
            ax.axhline(0.5, color=C.MUTED, lw=0.5)
            ax.set_yticks(range(len(order)), order, fontsize=6.3)
            ax.set_ylim(len(order) - 0.4, -0.6)
            ax.set_title(model, loc="center")
            ax.set_xlabel(f"case − control,\n{label}")
    for ax, k in zip(axes.ravel(), "abcdef", strict=True):
        C.panel(ax, k, x=-0.06)
    fig.tight_layout()
    C.save(fig, "fig6_cortex_branches")


if __name__ == "__main__":
    main()

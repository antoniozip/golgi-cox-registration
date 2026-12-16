"""Figure 5: case vs control on the two primary branch readouts in SSp-hl (animal = unit), from script 41/42 output.

Columns: lateral share of skeleton length and angle of the smaller arbors. Rows 1-2: animal means (>= 20 neurons) below L1
and in L5+L6, bar = group mean, dashed = random directions. Row 3: case - control with the bootstrap 95 % interval for
both hemispheres and for left - right, in both bands; filled = raw exact p < 0.05.
Run from neurites/: uv run python ../analysis-output/regions/44_fig5_lateral_branches.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import methods_fig_common as C

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("lbt", HERE / "42_lateral_branch_tests.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
READOUTS = [("f_lateral", "lateral share of length", 4 / 9, "random: 0.44"),
            ("theta_smaller", "angle of smaller arbors (°)", 45.0, "random: 45°")]
BOTH, LR = "both hemispheres", "left - right"
CONTRASTS = [(BOTH, "below L1", "both, below L1"), (BOTH, "deep L5+L6", "both, L5+L6"),
             (LR, "below L1", "L − R, below L1"), (LR, "deep L5+L6", "L − R, L5+L6")]


def animal_panel(ax, R: pd.DataFrame, Z: pd.DataFrame, band: str, col: str, label: str, ref: float, ref_label: str) -> None:
    lo, hi = T.BANDS[band]
    d = R[(R.rel_depth >= lo) & (R.rel_depth < hi)]
    rng = np.random.default_rng(0)
    for k, m in enumerate(T.MODELS):
        A = T.animal_means(d[d.model == m], col)
        for r, x0, c in (("control", -0.17, C.CTRL), ("case", 0.17, C.CASE)):
            v = A[A.role == r].v.to_numpy()
            ax.scatter(k + x0 + rng.uniform(-0.06, 0.06, len(v)), v, s=14, color=c, alpha=0.8, lw=0, zorder=3, label=r if k == 0 else None)
            ax.hlines(v.mean(), k + x0 - 0.14, k + x0 + 0.14, color=c, lw=2, zorder=4)
        z = Z[(Z.model == m) & (Z.band == band) & (Z.metric == col) & (Z["mode"] == BOTH)].iloc[0]
        ax.text(k, 0.99, f"p = {z.p:.3f}\nadj. {z.p_bh:.2f}", transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=6.3)
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, max(y1, ref) + 0.28 * (y1 - y0))
    ax.axhline(ref, color=C.MUTED, lw=0.7, ls="--", zorder=1)
    ax.text(2.48, ref, ref_label, fontsize=6, color=C.MUTED, ha="right", va="bottom")
    ax.set_xlim(-0.5, 2.5)
    n = [Z[(Z.model == m) & (Z.band == band) & (Z.metric == col) & (Z["mode"] == BOTH)].iloc[0] for m in T.MODELS]
    ax.set_xticks(range(3), [f"{m}\n{int(z.n_ctrl)} vs {int(z.n_case)}" for m, z in zip(T.MODELS, n, strict=True)])
    ax.set_ylabel(label)
    ax.set_title(band.replace("deep ", ""), loc="center")


def contrast_panel(ax, Z: pd.DataFrame, col: str, label: str) -> None:
    ticks, names = [], []
    for k, m in enumerate(T.MODELS):
        for j, (mode, band, name) in enumerate(CONTRASTS):
            z = Z[(Z.model == m) & (Z.band == band) & (Z.metric == col) & (Z["mode"] == mode)].iloc[0]
            y = k * 5 + j
            ax.plot([z.ci_lo, z.ci_hi], [y, y], color=C.INK, lw=1.1)
            ax.plot(z["diff"], y, "o", ms=4.5, mec=C.INK, mfc=C.INK if z.p < 0.05 else "white", zorder=3)
            ticks.append(y)
            names.append(name)
        ax.text(1.0, k * 5 + 1.5, m, transform=ax.get_yaxis_transform(), fontsize=7.5, fontweight="bold", va="center", ha="left")
    ax.axvline(0, color=C.MUTED, lw=0.7, ls="--", zorder=1)
    ax.set_yticks(ticks, names, fontsize=6.3)
    ax.invert_yaxis()
    ax.set_xlabel(f"case − control, {label}")


def main() -> None:
    C.setup()
    C.OUT = HERE / "figures"
    R = pd.read_csv(HERE / "lateral_branches.csv").query("parcel_id == 423")
    Z = pd.read_csv(HERE / "lateral_branch_tests.csv").query("family == 'primary'")
    fig, axes = plt.subplots(3, 2, figsize=(C.FULL_W, 8.4), gridspec_kw={"height_ratios": [1, 1, 1.35]})
    for j, (col, label, ref, ref_label) in enumerate(READOUTS):
        for i, band in enumerate(T.BANDS):
            animal_panel(axes[i, j], R, Z, band, col, label, ref, ref_label)
        contrast_panel(axes[2, j], Z, col, label)
    for ax, k in zip(axes.ravel(), "abcdef", strict=True):
        C.panel(ax, k, x=-0.12)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout()
    C.save(fig, "fig5_lateral_branches")


if __name__ == "__main__":
    main()

"""Methods figure M6: the unit of replication and the test, shown on the primary endpoint in MIA.

(a) nesting of neurons in sections in animals in arms, with the variance shares of the mixed model;
(b) the primary endpoint per animal (SSp-hl L5+L6, left minus right theta); (c) the exact
permutation distribution of the case - control difference over all relabellings of the animals.
Needs /tmp/rel_depth_hemi.pkl (script 6). Run from neurites/:
    uv run python ../analysis-output/regions/36_methods_fig_statistics.py
"""
from __future__ import annotations

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import methods_fig_common as C
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions

MODEL = "MIA"


def endpoint() -> pd.DataFrame:
    """Per-animal D = mean theta left - right, SSp-hl, relative depth >= 0.5 (as script 10, Figure 2)."""
    T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
    R = pd.read_pickle("/tmp/rel_depth_hemi.pkl")
    R["animal"] = R.section.str.split("_").str[0]
    R["model"] = R.animal.map(lambda a: T[a]["model"]); R["role"] = R.animal.map(lambda a: T[a]["role"])
    q = R[(R.parcel_id == 423) & R.thick_um.between(1200, 2600) & R.orient_dev_deg.notna()
          & ~R.near_boundary.astype(bool) & (R.rel_depth >= .5) & (R.dx_um.abs() > 50)].copy()
    q["side"] = np.where(q.dx_um < 0, "L", "R")
    g = q.groupby(["model", "role", "animal", "side"]).orient_dev_deg.agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= 20]
    w = g.pivot_table(index=["model", "role", "animal"], columns="side", values="mean").dropna()
    w["D"] = w.L - w.R
    return w.reset_index()


def nesting(ax) -> None:
    ax.set_xlim(0, 10); ax.set_ylim(-0.75, 4.4); ax.axis("off")
    levels = [(4.0, "arm", "case or control"), (2.85, "animals", "5–7 per arm"),
              (1.7, "sections", "≈ 8–12 per animal"), (0.55, "neurons", "≈ 1,200 per animal and cell")]
    for y, name, note in levels:
        ax.text(0.0, y, name, fontsize=7.5, fontweight="bold", va="center")
        ax.text(0.0, y - 0.32, note, fontsize=6.2, color=C.MUTED, va="center")
    rng = np.random.default_rng(2)
    arm = (7.3, 4.0)
    ax.plot(*arm, "s", ms=8, color=C.CTRL)
    for _i, xa in enumerate([5.9, 7.3, 8.7]):
        ax.plot([arm[0], xa], [arm[1] - 0.15, 2.85 + 0.15], color=GRAY, lw=0.7)
        ax.plot(xa, 2.85, "o", ms=6.5, color=C.CTRL, mfc="white", mew=1.4)
        for xs in (xa - 0.4, xa, xa + 0.4):
            ax.plot([xa, xs], [2.7, 1.85], color=GRAY, lw=0.6)
            ax.plot(xs, 1.7, "D", ms=3.2, color=C.MUTED)
            ax.scatter(xs + rng.normal(0, 0.1, 14), 0.55 + rng.normal(0, 0.18, 14), s=1.5, color=C.MUTED,
                       linewidths=0)
            ax.plot([xs, xs], [1.58, 0.85], color=GRAY, lw=0.4)
    ax.text(9.4, 2.85, "…", fontsize=9, va="center")
    shares = [("animal", 0.02), ("section", 0.09), ("neuron", 0.89)]
    ax.text(0.0, -0.2, "variance (mixed model): " + ", ".join(f"{n} {s:.0%}" for n, s in shares[::-1][:2]) + ",",
            fontsize=6.3, va="center", color=C.INK)
    ax.text(0.0, -0.5, f"{shares[0][0]} {shares[0][1]:.0%}; each test uses one mean per animal", fontsize=6.3,
            va="center", color=C.INK)
    ax.set_title("Unit of replication: the animal")


GRAY = "#aab4be"


def per_animal(ax, w: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    m = w[w.model == MODEL]
    ctrl, case = m[m.role == "control"].D.to_numpy(), m[m.role == "case"].D.to_numpy()
    rng = np.random.default_rng(1)
    for i, (v, col) in enumerate([(ctrl, C.CTRL), (case, C.CASE)]):
        ax.scatter(i + rng.uniform(-.12, .12, len(v)), v, s=16, color=col, zorder=3, linewidths=0)
        ax.hlines(v.mean(), i - .28, i + .28, color=C.INK, lw=1.6)
    ax.axhline(0, color=GRAY, lw=0.7, ls=":")
    ax.set_xticks([0, 1], [f"control\n(n={len(ctrl)})", f"case\n(n={len(case)})"])
    ax.set_xlim(-.6, 1.6)
    ax.set_ylabel("θ left − right (°)")
    ax.set_title(f"Per animal ({MODEL})", loc="center")
    return ctrl, case


def permutation(ax, ctrl: np.ndarray, case: np.ndarray) -> None:
    v = np.r_[ctrl, case]
    n, k = len(v), len(case)
    obs = case.mean() - ctrl.mean()
    tot = v.sum()
    diffs = np.array([(v[list(c)].sum() / k) - (tot - v[list(c)].sum()) / (n - k) for c in combinations(range(n), k)])
    p = np.mean(np.abs(diffs) >= abs(obs) - 1e-12)
    bins = np.linspace(diffs.min(), diffs.max(), 41)
    ext = np.abs(diffs) >= abs(obs) - 1e-12
    ax.hist(diffs[~ext], bins, color=GRAY, rwidth=0.9, label="less extreme")
    ax.hist(diffs[ext], bins, color=C.MUTED, rwidth=0.9, label=f"as or more extreme: {ext.sum():,}")
    ax.axvline(obs, color=C.INK, lw=1.2)
    top = np.histogram(diffs, bins)[0].max()
    ax.set_ylim(0, top * 1.55)
    ax.text(obs - 0.3, top * 0.75, f"observed\n{obs:+.1f}°", fontsize=6.5, va="center", ha="right",
            bbox={"fc": "white", "ec": "none", "pad": 0.8, "alpha": 0.9})
    ax.set_xlabel("case − control difference (°)")
    ax.set_ylabel("relabellings")
    ax.set_title("Exact permutation test", loc="center")
    ax.legend(frameon=False, fontsize=6.2, loc="upper right", handlelength=1.0)
    ax.text(0.98, 0.76, f"{len(diffs):,} relabellings\ntwo-sided p = {p:.2f}", transform=ax.transAxes,
            fontsize=6.5, ha="right", va="top")
    print(f"{MODEL}: obs {obs:+.2f}, p {p:.3f}, {len(diffs)} relabellings")


def main() -> None:
    C.setup()
    w = endpoint()
    fig = plt.figure(figsize=(C.FULL_W, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.5, 0.72, 1.2], wspace=0.5)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, i]) for i in range(3))
    nesting(ax_a)
    ctrl, case = per_animal(ax_b, w)
    permutation(ax_c, ctrl, case)
    C.panel(ax_a, "a", x=-0.03); C.panel(ax_b, "b", x=-0.3); C.panel(ax_c, "c", x=-0.2)
    C.save(fig, "m6_statistics")


if __name__ == "__main__":
    main()

"""Methods figure M1: the pipeline from scan to test, with what survives each step.

A flow chart of six steps; each box lists the settings that matter and the count after the step,
and points to the figure that shows it. Counts are the archive numbers of the methods report.
Run from neurites/:  uv run python ../analysis-output/regions/37_methods_fig_pipeline.py
"""
from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import methods_fig_common as C

STEPS = [
    ("1  Scan", "Golgi-Cox, 100 µm coronal whole-brain sections. CZI mosaics: 20 focal planes 5 µm apart, "
     "0.35 µm/px; read at 0.69 µm/px.", "1,736 sections, 326 slides, 41 animals", "–"),
    ("2  Registration", "AP level = slide prior + 0.1 mm per section. Rigid → affine → B-spline, "
     "each kept only if it improves the fit. Gate: tissue Dice ≥ 0.80.",
     "1,238 registered → 1,161 pass", "M2"),
    ("3  Segmentation", "1 mm tiles (+300 µm halo). Somata: 3D dark blobs, 12–70 µm. Neurites: ridge filter "
     "per plane. Neurite voxels join the soma they reach through the 3D mask (≤ 300 µm).",
     "1,160 sections · 39 animals", "M3"),
    ("4  Arbor axis", "Skeleton of the neuron's own label within 100 µm of the soma; principal axis "
     "(doubled-angle mean). θ = axial angle to the pia normal, 0–90°.",
     "checked by eye: median error 9.8°", "M4, M5"),
    ("5  Reference frame", "Pia = tissue edge near the atlas surface + interhemispheric midline. "
     "Relative depth d_pia / (d_pia + d_nc); fixed layer proxies; side of the midline (±50 µm out).",
     "thickness check keeps 62 % of\ncortical neurons", "M4"),
    ("6  Statistics", "Mean θ per animal and cell (≥ 20 neurons). Exact permutation test, "
     "case vs control; left − right only as case − control. BH within model × family.",
     "MIA 6/7 · SNL 5/5 · BTZ 7/7 animals; 1,426 tests", "M6"),
]
BOX_W, BOX_H, GAP_X, GAP_Y = 2.15, 1.72, 0.37, 0.5
FILL, BAND = "#f3f5f7", "#e3e8ee"


def box(ax, x: float, y: float, title: str, body: str, count: str, fig_ref: str) -> None:
    ax.add_patch(FancyBboxPatch((x, y), BOX_W, BOX_H, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=FILL, ec=C.GRID, lw=0.8))
    ax.add_patch(FancyBboxPatch((x, y), BOX_W, 0.42, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=BAND, ec="none"))
    ax.text(x + 0.08, y + BOX_H - 0.1, title, fontsize=7.6, fontweight="bold", va="top", color=C.INK)
    ax.text(x + 0.08, y + BOX_H - 0.34, "\n".join(textwrap.wrap(body, 35)), fontsize=6.0, va="top",
            color=C.INK, linespacing=1.25)
    ax.text(x + 0.08, y + 0.21, "\n".join(textwrap.wrap(count, 33)) if "\n" not in count else count, fontsize=6.0,
            va="center", color=C.INK, fontweight="bold", linespacing=1.15)
    if fig_ref != "–":
        ax.text(x + BOX_W - 0.06, y + BOX_H - 0.1, f"Fig. {fig_ref}", fontsize=6.2, va="top", ha="right",
                color=C.MUTED)


def arrow(ax, p0, p1, conn: str = "arc3") -> None:
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=9, lw=1.0, color=C.MUTED,
                                 connectionstyle=conn, shrinkA=2, shrinkB=2))


def main() -> None:
    C.setup()
    W = 3 * BOX_W + 2 * GAP_X
    H = 2 * BOX_H + GAP_Y
    fig, ax = plt.subplots(figsize=(C.FULL_W, C.FULL_W * (H + 0.1) / (W + 0.1)))
    ax.set_xlim(-0.05, W + 0.05); ax.set_ylim(-0.05, H + 0.05); ax.axis("off")
    pos = []
    for i, step in enumerate(STEPS):
        row, col = divmod(i, 3)
        x, y = col * (BOX_W + GAP_X), (1 - row) * (BOX_H + GAP_Y)
        box(ax, x, y, *step)
        pos.append((x, y))
    for i in (0, 1, 3, 4):
        x, y = pos[i]
        arrow(ax, (x + BOX_W, y + BOX_H / 2), (x + BOX_W + GAP_X, y + BOX_H / 2))
    x2, y2 = pos[2]; x3, y3 = pos[3]
    ym = y2 - GAP_Y / 2
    ax.plot([x2 + BOX_W / 2, x2 + BOX_W / 2, x3 + BOX_W / 2], [y2 - 0.02, ym, ym], color=C.MUTED, lw=1.0)
    arrow(ax, (x3 + BOX_W / 2, ym), (x3 + BOX_W / 2, y3 + BOX_H))
    C.save(fig, "m1_pipeline")


if __name__ == "__main__":
    main()

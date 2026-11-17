"""Methods figure M2: registration of a section to the Waxholm atlas, and the registration gate.

(a) the section image used for registration; (b) the warped WHS parcels on it, analysed regions
filled and named; (c) tissue Dice of every registered section with the 0.80 gate; (d) which
registration stage produced the saved transform.
Run from neurites/:  uv run python ../analysis-output/regions/32_methods_fig_registration.py
"""
from __future__ import annotations

import glob

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage
from skimage.segmentation import find_boundaries

import methods_fig_common as C

ROOT = C.HERE.parents[1]
TIFF_UM = 0.347 * 20                      # scene pixel x 20 (TIFF export)
GROUPS = [                                 # analysed regions shown, WHS ids, colour (validated set)
    ("SSp-hl", [423], "#6250d6"),
    ("other SSp, SSs", [417, 420, 425, 429, 418, 422], "#e87ba4"),
    ("M1, M2", [408, 406], "#1baf7a"),
    ("ACA", [411, 10], "#eda100"),
    ("hippocampus", [98, 97, 95, 96], "#008300"),
]
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]


def section_panels(ax_a, ax_b) -> None:
    img = tifffile.imread(next((ROOT / "slices").rglob(f"{C.EXAMPLE}.tif"))).astype(np.float32)
    lab = tifffile.imread(ROOT / "v4" / "parcels" / f"{C.EXAMPLE}_labels.tif")
    lab = ndimage.zoom(lab, (img.shape[0] / lab.shape[0], img.shape[1] / lab.shape[1]), order=0)
    mask = tifffile.imread(ROOT / "masks_v2" / f"{C.EXAMPLE}_mask.tif") > 0
    mask = ndimage.zoom(mask.astype(np.uint8), (img.shape[0] / mask.shape[0], img.shape[1] / mask.shape[1]), order=0) > 0
    mask = ndimage.binary_dilation(ndimage.binary_fill_holes(mask), iterations=3)
    ys, xs = np.nonzero(mask)
    pad = 25
    sl = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
    g = C.stretch(img[sl], 0.5, 99.8)
    g[~mask[sl]] = 1.0                                  # white outside the tissue
    lab = np.where(mask[sl], lab[sl], 0)
    for ax in (ax_a, ax_b):
        ax.imshow(g, cmap="gray", interpolation="lanczos")
        C.image_axis(ax)
    rgba = np.zeros(lab.shape + (4,), np.float32)
    for _name, ids, col in GROUPS:
        m = np.isin(lab, ids)
        rgba[m] = list(plt.matplotlib.colors.to_rgb(col)) + [0.5]
    edges = ndimage.binary_dilation(find_boundaries(lab, mode="inner") & (lab > 0))
    rgba[edges] = [1, 1, 1, 0.75]
    ax_b.imshow(rgba, interpolation="nearest")
    handles = [plt.matplotlib.patches.Patch(fc=col, alpha=0.6, label=name) for name, ids, col in GROUPS
               if np.isin(lab, ids).sum() > 50]                    # only regions present in this section
    ax_b.legend(handles=handles, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                handlelength=1.2, columnspacing=1.0, fontsize=6.5)
    C.scale_bar(ax_a, 1000 / TIFF_UM, "1 mm")
    ax_a.set_title(f"Section image (TIFF export, {TIFF_UM:.1f} µm/px)")
    ax_b.set_title("WHS parcels after registration (analysed regions filled)")


def gate_panels(ax_c, ax_d) -> None:
    g = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(C.HERE.parent / "waves" / "*_registration_gate.csv")))])
    g = g.drop_duplicates("name", keep="last")
    bins = np.arange(0.40, 1.001, 0.02)
    ok = g.dice >= 0.80
    ax_c.hist(g.dice[ok], bins, color=C.MUTED, label=f"pass (≥ 0.80): {ok.sum():,}", rwidth=0.9)
    ax_c.hist(g.dice[~ok], bins, color="#b2321f", label=f"fail: {(~ok).sum():,}", rwidth=0.9)
    ax_c.axvline(0.80, color=C.INK, lw=0.8, ls="--")
    ax_c.set_xlabel("tissue Dice, warped atlas vs section mask")
    ax_c.set_ylabel("sections")
    ax_c.set_title(f"Registration gate, all {len(g):,} registered sections")
    ax_c.legend(frameon=False, loc="upper left")
    ex = g.set_index("name").loc[C.EXAMPLE, "dice"]
    top = np.histogram(g.dice, bins)[0][np.searchsorted(bins, ex) - 1]
    ax_c.annotate("example section", xy=(ex, top + 4), xytext=(ex - 0.2, top + 25), fontsize=7, color=C.INK,
                  arrowprops={"arrowstyle": "->", "lw": 0.6, "color": C.INK})
    order = ["rigid", "affine", "elastic"]
    n = g.final_stage.value_counts().reindex(order)
    rate = g.groupby("final_stage").dice.apply(lambda d: (d >= 0.8).mean()).reindex(order)
    y = np.arange(len(order))
    ax_d.barh(y, n.to_numpy(), color=C.MUTED, height=0.6)
    for yi, (k, v) in zip(y, n.items(), strict=True):
        ax_d.text(v + 12, yi, f"{v:,}  ({rate[k]:.0%} pass)", va="center", fontsize=7, color=C.INK)
    ax_d.set_yticks(y, ["rigid / similarity", "affine", "B-spline elastic"])
    ax_d.invert_yaxis()
    ax_d.set_xlim(0, n.max() * 1.45)
    ax_d.set_xlabel("sections")
    ax_d.set_title("Last stage that improved the fit (kept)")


def main() -> None:
    C.setup()
    fig = plt.figure(figsize=(C.FULL_W, 5.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.35, wspace=0.12)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    sub = gs[1, :].subgridspec(1, 2, wspace=0.45)
    ax_c, ax_d = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])
    section_panels(ax_a, ax_b)
    gate_panels(ax_c, ax_d)
    for ax, k in zip((ax_a, ax_b, ax_c, ax_d), "abcd", strict=True):
        C.panel(ax, k)
    C.save(fig, "m2_registration")


if __name__ == "__main__":
    main()

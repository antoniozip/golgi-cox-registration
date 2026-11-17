"""Methods figure M5: blind review of the arbor-axis estimate (validation of the main readout).

(a-c) three reviewed SSp-hl neurons, one per rating, with the axis drawn by the rater and the
estimate; (d) cumulative distribution of the axial difference per stratum against chance (two
random axes: uniform on 0-90 deg); (e) ratings per stratum.
Run from neurites/:  uv run python ../analysis-output/regions/35_methods_fig_validation.py
"""
from __future__ import annotations

import json

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import methods_fig_common as C

REV = C.HERE / "axis_review"
NEUR = C.HERE.parents[1] / "v4" / "neurites"
TILE_UM = 0.3465 / 0.5
CROP_R = int(round(120 / TILE_UM))
STRATA = ["SSp-hl", "PL/ILA/ACA", "CA1", "CA3", "DG"]
SCOL = dict(zip(STRATA, ["#6250d6", "#e87ba4", "#1baf7a", "#eda100", "#008300"], strict=True))   # validated set (M2)
RATING = {1: ("Good", "#59636e"), 2: ("Acceptable", "#aab4be"), 3: ("Wrong", "#b2321f")}
HALO = [pe.withStroke(linewidth=2.4, foreground="white")]


def load() -> pd.DataFrame:
    s = pd.DataFrame(json.load(open(REV / "axis_review_scores.json"))["items"])
    m = pd.DataFrame(json.load(open(REV / "items_meta.json")))
    return s.merge(m[["id", "section", "tile_iy", "tile_ix", "soma_id", "stratum"]], on="id")


def crop_item(r) -> tuple[np.ndarray, np.ndarray]:
    z = np.load(NEUR / r.section / "qa" / f"tile_{int(r.tile_iy):02d}_{int(r.tile_ix):02d}.npz")
    lab, gray, (y0, x0), sc = z["labels"], z["gray_min"], z["origin"], float(z["scale"])
    n = pd.read_csv(NEUR / f"{r.section}_neurons.csv", usecols=["tile_iy", "tile_ix", "soma_id", "scene_y", "scene_x"])
    q = n[(n.tile_iy == r.tile_iy) & (n.tile_ix == r.tile_ix) & (n.soma_id == r.soma_id)].iloc[0]
    py, px = int(round((q.scene_y - y0) * sc)), int(round((q.scene_x - x0) * sc))
    pad = lambda a, f: np.pad(a, CROP_R, constant_values=f)[py:py + 2 * CROP_R, px:px + 2 * CROP_R]  # noqa: E731
    return pad(gray, int(np.median(gray))), pad(lab, 0) == int(r.soma_id)


def axis_line(ax, deg: float, half: float, **kw) -> None:
    phi = np.radians(deg)
    c = CROP_R
    ax.plot([c - half * np.sin(phi), c + half * np.sin(phi)], [c - half * np.cos(phi), c + half * np.cos(phi)], **kw)


def examples(axs, D: pd.DataFrame) -> None:
    q = D[(D.stratum == "SSp-hl") & (D.status == "axis")]
    for ax, rating in zip(axs, (1, 2, 3), strict=True):
        g = q[q.rating == rating]
        r = g.iloc[(g.err_deg - g.err_deg.median()).abs().argsort().iloc[0]]     # typical item of the rating
        gray, own = crop_item(r)
        ax.imshow(0.3 + 0.7 * C.stretch(gray), cmap="gray", vmin=0, vmax=1)
        ov = np.zeros(own.shape + (4,)); ov[own] = list(plt.matplotlib.colors.to_rgb("#eda100")) + [0.45]
        ax.imshow(ov)
        half = 100 / TILE_UM
        axis_line(ax, r.user_deg, half, color="white", lw=3.6, solid_capstyle="round")
        axis_line(ax, r.user_deg, half, color=C.INK, lw=1.6, ls=(0, (3, 2)))
        axis_line(ax, r.est_deg, half * 0.9, color="#2c5fa8", lw=2.2, solid_capstyle="round")
        name, _ = RATING[rating]
        ax.set_title(f"{name}: difference {r.err_deg:.0f}°", loc="center")
        C.image_axis(ax)
    C.scale_bar(axs[0], 50 / TILE_UM, "50 µm", color="white")
    h = [plt.matplotlib.lines.Line2D([], [], color=C.INK, lw=1.6, ls=(0, (3, 2)), label="drawn by the rater (first)"),
         plt.matplotlib.lines.Line2D([], [], color="#2c5fa8", lw=2.2, label="estimate (revealed after)")]
    axs[1].legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False, fontsize=6.5)


def ecdf(ax, D: pd.DataFrame) -> None:
    q = D[D.status == "axis"]
    ax.plot([0, 90], [0, 1], color=C.MUTED, lw=1.0, ls=":")
    ax.text(62, 0.62, "chance\n(random axes)", fontsize=6.5, color=C.MUTED, rotation=0, ha="left", va="top")
    ls = {s: "-" if s in ("SSp-hl", "PL/ILA/ACA") else (0, (4, 1.5)) for s in STRATA}   # cortex solid, hippocampus dashed
    for s in STRATA:
        e = np.sort(q[q.stratum == s].err_deg.to_numpy())
        ax.step(np.r_[0, e, 90], np.r_[0, np.arange(1, len(e) + 1) / len(e), 1], where="post", color=SCOL[s],
                lw=1.6, ls=ls[s])
    ax.axvline(20, color=GRIDC, lw=0.6); ax.text(20.5, 0.03, "20°", fontsize=6, color=C.MUTED)
    ax.set_xlim(0, 90); ax.set_ylim(0, 1.0); ax.set_xticks([0, 15, 30, 45, 60, 75, 90])
    ax.set_xlabel("axial difference, drawn vs estimated axis (°)")
    ax.set_ylabel("share of neurons")
    ax.legend(handles=[plt.matplotlib.lines.Line2D([], [], color=SCOL[s], lw=1.6, ls=ls[s],
                                                   label=f"{s} (n={(q.stratum == s).sum()})") for s in STRATA],
              frameon=False, loc="lower right", fontsize=6.5)
    ax.set_title(f"Agreement with drawn axes ({len(q)} neurons)")


GRIDC = "#c9d1d9"


def ratings(ax, D: pd.DataFrame) -> None:
    q = D[D.rating.notna()]
    y = np.arange(len(STRATA))
    left = np.zeros(len(STRATA))
    for k in (1, 2, 3):
        name, col = RATING[k]
        share = np.array([(q[q.stratum == s].rating == k).mean() for s in STRATA])
        ax.barh(y, share, left=left, color=col, height=0.62, edgecolor="white", linewidth=1.0, label=name)
        for yi, (l, w) in enumerate(zip(left, share, strict=True)):
            if w >= 0.08:
                ax.text(l + w / 2, yi, f"{w:.0%}", ha="center", va="center", fontsize=6.3,
                        color="white" if k != 2 else C.INK)
        left += share
    ax.set_yticks(y, [f"{s} ({(q.stratum == s).sum()})" for s in STRATA])
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.18), fontsize=6.5)
    ax.set_title("Rating of the estimate")
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)


def main() -> None:
    C.setup()
    D = load()
    fig = plt.figure(figsize=(C.FULL_W, 5.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], hspace=0.42, wspace=0.08)
    axs = [fig.add_subplot(gs[0, i]) for i in range(3)]
    sub = gs[1, :].subgridspec(1, 2, width_ratios=[1.15, 1], wspace=0.55)
    ax_d, ax_e = fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[0, 1])
    examples(axs, D)
    ecdf(ax_d, D)
    ratings(ax_e, D)
    for ax, k in zip(axs, "abc", strict=True):
        C.panel(ax, k, inside=True)
    C.panel(ax_d, "d", x=-0.1); C.panel(ax_e, "e", x=-0.3)
    C.save(fig, "m5_axis_validation")
    q = D[D.status == "axis"]
    print(q.groupby("stratum").err_deg.median().round(1).to_dict(), round(q.err_deg.median(), 1))


if __name__ == "__main__":
    main()

"""Methods figure M4: the reference frame (pia, relative depth, layer bands) and the arbor-axis measure.

(a) example section: pial surface (outer and interhemispheric), distance-to-pia isolines, and the
relative-depth layer bands in cortex that passes the thickness check; the box is the crop of M3.
(b) one neuron of the crop: its skeleton within 100 um, the principal axis, the pia normal and the
deviation theta. (c) every neuron of the crop with its axis coloured by theta. (d) how theta reads.
Needs the crop cache of script 33. Run from neurites/:
    uv run python ../analysis-output/regions/34_methods_fig_reference.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from aicspylibczi import CziFile
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, Rectangle
from scipy import ndimage

import methods_fig_common as C
from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import scene_ref
from neurites.inputs import load_section_inputs
from neurites.orientation import local_axis
from neurites.pia import cortical_mask
from neurites.soma import Soma

BANDS = [(0, .10, "L1"), (.10, .35, "L2/3"), (.35, .50, "L4"), (.50, .75, "L5"), (.75, 1.0, "L6")]
BAND_COLS = ["#e6e1f7", "#c3b8ee", "#9a88dc", "#6f58c4", "#46309a"]     # one hue, light -> dark


def section_map(ax, cfg, crop: dict) -> None:
    rec = json.load(open(REPO_ROOT / cfg.io.out_dir / "scene_map.json"))[C.EXAMPLE]
    ref = scene_ref(CziFile(rec["czi"]), Path(rec["czi"]), rec["scene"])
    inp = load_section_inputs(C.EXAMPLE, cfg, rec, ref.um_per_px)
    lab = inp.labels
    wpx = inp.gridmap.um_per_tiff_px * inp.tissue_tiff.shape[0] / lab.shape[0]
    noncort = inp.tissue_work & ~cortical_mask(lab)
    d_nc = ndimage.distance_transform_edt(~noncort) * wpx
    d_pia = inp.dist_work_um
    thick = d_pia + d_nc
    rel = d_pia / np.maximum(thick, 1e-6)
    ok = cortical_mask(lab) & inp.tissue_work & (thick >= 1200) & (thick <= 2600)
    img = tifffile.imread(next((REPO_ROOT / "slices").rglob(f"{C.EXAMPLE}.tif"))).astype(np.float32)
    img = ndimage.zoom(img, (lab.shape[0] / img.shape[0], lab.shape[1] / img.shape[1]), order=1)
    g = 0.35 + 0.65 * C.stretch(img, 0.5, 99.8)
    g[~inp.tissue_work] = 1.0
    ys, xs = np.nonzero(inp.tissue_work)
    sl = (slice(ys.min() - 8, ys.max() + 8), slice(xs.min() - 8, xs.max() + 8))
    ax.imshow(g[sl], cmap="gray", vmin=0, vmax=1)
    band = np.full(lab.shape, np.nan)
    for i, (lo, hi, _) in enumerate(BANDS):
        band[ok & (rel >= lo) & (rel < hi + (hi == 1.0))] = i
    ax.imshow(band[sl], cmap=ListedColormap(BAND_COLS), vmin=-0.5, vmax=4.5, alpha=0.85, interpolation="nearest")
    dp = np.where(inp.tissue_work, d_pia, np.nan)[sl]
    ax.contour(dp, levels=[500, 1000, 1500, 2000], colors=C.MUTED, linewidths=0.45)
    ax.contour(np.where(inp.tissue_work, d_pia, 1e4)[sl], levels=[1.5 * wpx], colors="#b2321f", linewidths=1.0)
    wy, wx = inp.gridmap.scene_to_work(np.array([crop["y0"], crop["y0"] + 1000.0]),
                                       np.array([crop["x0"], crop["x0"] + 1000.0]))
    ax.add_patch(Rectangle((wx[0] - sl[1].start, wy[0] - sl[0].start), wx[1] - wx[0], wy[1] - wy[0],
                           fill=False, ec="black", lw=1.0))
    ax.annotate("crop (b, c)", xy=(wx[1] - sl[1].start, wy[0] - sl[0].start), xytext=(12, -14),
                textcoords="offset points", fontsize=6.5, arrowprops={"arrowstyle": "-", "lw": 0.6})
    handles: list = [plt.matplotlib.patches.Patch(fc=c, label=n) for c, (_, _, n) in zip(BAND_COLS, BANDS, strict=True)]
    handles.append(plt.matplotlib.lines.Line2D([], [], color="#b2321f", lw=1.0, label="pial surface"))
    handles.append(plt.matplotlib.lines.Line2D([], [], color=C.MUTED, lw=0.6, label="0.5 mm isolines of distance to pia"))
    ax.legend(handles=handles, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.0),
              fontsize=6.3, handlelength=1.1, columnspacing=0.8)
    C.image_axis(ax)
    C.scale_bar(ax, 1000 / wpx, "1 mm")
    ax.set_title("Reference frame: pial surface, depth and layer bands", loc="center")


def axes_of_crop(cfg, D: dict) -> list[tuple]:
    px = float(D["px"])
    radius = int(round(cfg.stats.orient_radius_um / px))
    layers = list(D["layers"])
    out = []
    for lab, z, y, x, r, n in D["soma_tab"]:
        s = Soma(int(lab), int(z), float(y), float(x), float(r), int(n))
        a = local_axis(layers, s, D["dist"], radius, cfg.stats.orient_min_skel_px)
        if a is not None:
            dev = np.degrees(abs((a.phi - a.pia_phi + np.pi / 2) % np.pi - np.pi / 2))
            out.append((s, a, dev))
    return out


def seg(ax, cx, cy, phi, half, **kw) -> None:
    dx, dy = np.sin(phi), np.cos(phi)                   # (dr, dc) = (cos, sin): x = col, y = row
    ax.plot([cx - half * dx, cx + half * dx], [cy - half * dy, cy + half * dy], **kw)


def neuron_panel(ax, cfg, D: dict, axes: list) -> None:
    px = float(D["px"])
    radius = cfg.stats.orient_radius_um / px
    h, w = D["dist"].shape
    inner = [t for t in axes if radius * 0.9 < t[0].x < w - radius * 0.9 and radius * 0.9 < t[0].y < h - radius * 0.9]
    pool = [t for t in inner if 15 <= t[2] <= 45] or inner
    s, a, dev = max(pool, key=lambda t: t[1].coherence * len(t[1].rows))
    proj = D["stack"].min(axis=0)
    win = int(radius * 1.35)
    y0, x0 = int(max(s.y - win, 0)), int(max(s.x - win, 0))
    ax.imshow(0.4 + 0.6 * C.stretch(proj), cmap="gray", vmin=0, vmax=1)
    own = np.zeros(proj.shape, bool)
    for lay in D["layers"]:
        own |= lay == s.label
    ov = np.zeros(proj.shape + (4,)); ov[own] = list(plt.matplotlib.colors.to_rgb("#eda100")) + [0.55]
    ax.imshow(ov)
    ax.scatter(a.cols, a.rows, s=0.6, color=C.INK, linewidths=0)
    ax.add_patch(Circle((s.x, s.y), radius, fill=False, ec=C.INK, lw=0.8, ls="--"))
    col = C.DEV_CMAP(C.DEV_NORM(dev))
    seg(ax, s.x, s.y, a.phi, radius * 0.95, color=col, lw=2.6, solid_capstyle="round")
    off = 0.35 * radius                                   # pia arrow drawn beside the axis, not on it
    bx, by = s.x + off * np.cos(a.pia_phi), s.y - off * np.sin(a.pia_phi)
    ax.annotate("", xy=(bx + radius * 0.8 * np.sin(a.pia_phi), by + radius * 0.8 * np.cos(a.pia_phi)),
                xytext=(bx, by), annotation_clip=False,
                arrowprops={"arrowstyle": "-|>", "color": "#b2321f", "lw": 1.5})
    ax.text(bx + radius * 0.5 * np.sin(a.pia_phi) - 6, by + radius * 0.5 * np.cos(a.pia_phi), "to pia",
            color="#b2321f", fontsize=6.5, ha="right", va="center",
            bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.85})
    ax.text(s.x - 0.25 * radius, s.y + 0.55 * radius, f"axis, θ = {dev:.0f}°", fontsize=7, ha="right",
            va="center", color=C.INK, bbox={"fc": "white", "ec": "none", "pad": 0.8, "alpha": 0.85})
    ax.set_xlim(x0, x0 + 2 * win); ax.set_ylim(y0 + 2 * win, y0)
    C.image_axis(ax)
    C.scale_bar(ax, 50 / px, "50 µm")
    ax.set_title("One neuron: skeleton within 100 µm", loc="center")
    print(f"neuron at ({s.y:.0f}, {s.x:.0f}) dev {dev:.1f} coherence {a.coherence:.2f} skeleton {len(a.rows)} px")


def crop_panel(ax, cfg, D: dict, axes: list) -> None:
    px = float(D["px"])
    ax.imshow(0.35 + 0.65 * C.stretch(D["stack"].min(axis=0)), cmap="gray", vmin=0, vmax=1)
    for s, a, dev in axes:
        seg(ax, s.x, s.y, a.phi, 25 + 45 * a.coherence, color=C.DEV_CMAP(C.DEV_NORM(dev)), lw=2.4,
            solid_capstyle="round")
    s0, a0, _ = axes[0]
    h, w = D["dist"].shape
    ax.annotate("", xy=(w * 0.88 + 45 * np.sin(a0.pia_phi), h * 0.14 + 45 * np.cos(a0.pia_phi)),
                xytext=(w * 0.88, h * 0.14), arrowprops={"arrowstyle": "-|>", "color": "#b2321f", "lw": 1.3})
    ax.text(w * 0.88, h * 0.14 + 30, "to pia", color="#b2321f", fontsize=6.5, ha="center", va="top",
            bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.8})
    C.image_axis(ax)
    C.scale_bar(ax, 100 / px, "100 µm")
    ax.set_title(f"Crop: {len(axes)} neurons with an axis", loc="center")


def theta_key(ax) -> None:
    ax.set_xlim(-0.25, 2.3); ax.set_ylim(-0.2, 1.4); ax.set_aspect("equal"); ax.axis("off")
    ax.plot([-0.2, 1.3], [1.25, 1.25], color="#b2321f", lw=1.2)
    ax.text(1.35, 1.25, "pial surface", color="#b2321f", fontsize=6.5, ha="left", va="center")
    for d in np.arange(0, 91, 7.5):
        r = np.radians(d)
        ax.plot([0, np.sin(r)], [0, np.cos(r)], color=C.DEV_CMAP(C.DEV_NORM(d)), lw=2.4, solid_capstyle="round")
    ax.plot(0, 0, "o", color=C.INK, ms=4)
    for d, txt in [(0, "0°: radial"), (45, "45°: random axes\non average"), (90, "90°: tangential")]:
        r = np.radians(d)
        ax.text(1.1 * np.sin(r) + 0.05, 1.1 * np.cos(r), txt, fontsize=6.5, ha="left", va="center")
    ax.set_title("θ: axis vs pia normal, 0–90°", loc="center")


def main() -> None:
    C.setup()
    cfg = load_config()
    D = dict(np.load(C.SCRATCH / "crop.npz"))
    axes = axes_of_crop(cfg, D)
    fig = plt.figure(figsize=(C.FULL_W, 6.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], width_ratios=[1, 1, 0.9], hspace=0.28, wspace=0.08)
    ax_a = fig.add_subplot(gs[0, :2]); ax_b = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[1, 0]); ax_d = fig.add_subplot(gs[1, 1]); ax_e = fig.add_subplot(gs[1, 2])
    section_map(ax_a, cfg, D)
    neuron_panel(ax_b, cfg, D, axes)
    crop_panel(ax_c, cfg, D, axes)
    theta_key(ax_d)
    depth_key(ax_e)
    for ax, k in zip((ax_a, ax_b, ax_c, ax_d, ax_e), "abcde", strict=True):
        C.panel(ax, k, inside=ax in (ax_a, ax_b, ax_c), x=0.05 if ax is ax_e else 0.02)
    C.save(fig, "m4_reference_and_axis")


def depth_key(ax) -> None:
    """Schematic of relative depth and the layer-band proxies."""
    ax.set_xlim(-1.1, 1.9); ax.set_ylim(-0.16, 1.36); ax.invert_yaxis(); ax.axis("off")
    for (lo, hi, name), c in zip(BANDS, BAND_COLS, strict=True):
        ax.add_patch(Rectangle((0, lo), 0.55, hi - lo, fc=c, ec="white", lw=1.2))
        ax.text(0.62, (lo + hi) / 2, name, fontsize=6.5, va="center")
        ax.text(1.05, hi, f"{hi:.2f}", fontsize=6, va="center", color=C.MUTED)
    ax.text(1.05, 0, "0", fontsize=6, va="center", color=C.MUTED)
    ax.plot([-0.05, 0.6], [0, 0], color="#b2321f", lw=1.4)
    ax.text(0.27, -0.04, "pia", color="#b2321f", fontsize=6.5, ha="center", va="bottom")
    ax.plot([-0.05, 0.6], [1, 1], color=C.INK, lw=1.4)
    ax.text(0.27, 1.04, "non-cortex", color=C.INK, fontsize=6.5, ha="center", va="top")
    y = 0.62
    ax.plot(0.27, y, "o", color=C.INK, ms=4)
    ax.annotate("", xy=(-0.15, 0), xytext=(-0.15, y), arrowprops={"arrowstyle": "<->", "lw": 0.7})
    ax.annotate("", xy=(-0.15, 1), xytext=(-0.15, y), arrowprops={"arrowstyle": "<->", "lw": 0.7})
    ax.text(-0.3, y / 2, "d_pia", fontsize=6.5, ha="right", va="center")
    ax.text(-0.3, (1 + y) / 2, "d_nc", fontsize=6.5, ha="right", va="center")
    ax.text(0.4, 1.16, "relative depth = d_pia / (d_pia + d_nc)\nkept if d_pia + d_nc is 1.2–2.6 mm",
            fontsize=6.3, ha="center", va="top")
    ax.set_title("Relative depth", loc="center")


if __name__ == "__main__":
    main()

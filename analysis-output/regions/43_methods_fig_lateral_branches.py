"""Methods figure M4b: the branch measure of arbor directionality (counterpart of M4's single axis).

(a) one neuron (an SSp-hl pilot neuron that pruning barely shortens, whole 100 um circle inside its tile): its own label and
skeleton within 100 um, the excluded soma disk, pruned spurs. (b) the same neuron split into branches, each coloured
by its axial angle to the pia normal (0 radial, 90 tangential); trunk (longest path from the soma) drawn thick.
(c) the M3/M4 crop with every branch coloured by angle (neurons cut by the crop edge are partial). (d) how a branch
angle reads, with the 50 deg lateral threshold. (e) lateral share of length over all SSp-hl archive neurons (script 41).
Reference frame, depth and layer bands are those of M4. Needs the crop cache of script 33 and the stored label tiles
of the example section. Run from neurites/:
    uv run python ../analysis-output/regions/43_methods_fig_lateral_branches.py
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Wedge
from neurites.branches import _axial_deg, neuron_branch_metrics, skeleton_branches
from neurites.config import load_config
from skimage.morphology import skeletonize

import methods_fig_common as C

HERE = Path(__file__).resolve().parent
LATERAL = 50.0
SPUR_UM = 8.0
MAX_PRUNED = 0.10                               # skeleton share removed, example neuron
RED = "#b2321f"


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M4 = _load("m4_reference", "34_methods_fig_reference.py")
S41 = _load("lateral_branches_41", "41_lateral_branches.py")


def col(dev: float):
    return C.DEV_CMAP(C.DEV_NORM(dev))


def analyse(cfg, D: dict) -> list[dict]:
    """Branches and metrics of every neuron of the crop that has an axis (edge neurons are partial)."""
    px = float(D["px"])
    radius = round(cfg.stats.orient_radius_um / px)
    out = []
    for s, a, _ in M4.axes_of_crop(cfg, D):
        own = np.zeros(D["dist"].shape, bool)
        for lay in D["layers"]:
            own |= lay == s.label
        y, x = round(s.y), round(s.x)
        win = np.pad(own, radius)[y:y + 2 * radius + 1, x:x + 2 * radius + 1]
        br = skeleton_branches(win, s.radius_um / px, radius, SPUR_UM / px, px)
        if br:
            out.append({"br": br, "y": y, "x": x, "radius": radius, "px": px, "pia_axis": a.pia_phi,
                        "pia_dir": a.pia_phi, "m": neuron_branch_metrics(br, a.pia_phi, lateral_deg=LATERAL)})
    return out


def load_example(cfg) -> dict:
    """A clean SSp-hl neuron of the example section: full window from its stored label tile."""
    R = pd.read_csv(HERE / "lateral_branches_pilot.csv")
    key = ["section", "tile_iy", "tile_ix", "soma_id"]
    depth = pd.read_csv(HERE / "lateral_branches.csv", usecols=[*key, "rel_depth"])
    R = R.drop(columns="rel_depth", errors="ignore").merge(depth, on=key)
    R = R[R.theta_all.notna() & (R.rel_depth >= 0.35)]      # tested layers; the pia direction is unreliable in L1
    ok = ((R.theta_all - R.theta_stored).abs() < 8) & R.n_branches.between(10, 22) & R.f_lateral.between(.3, .65)
    ok &= R.L_total.between(300, 700) & (R.ring_cov > 0.3)
    pick = R[ok & (R.section == C.EXAMPLE)]
    if pick.empty:
        pick = R[ok]
    for _, row in pick.sort_values("ring_cov", ascending=False).iterrows():
        t = _load_row(cfg, row)
        if t["pruned"] < MAX_PRUNED:                       # skip neurons whose dendrites pruning shortened
            return t
    raise ValueError("no example neuron with little pruning")


def _load_row(cfg, row) -> dict:
    sec = row.section
    nr = pd.read_csv(S41.NEUR / f"{sec}_neurons.csv")
    r = nr[(nr.soma_id == row.soma_id) & (nr.tile_iy == row.tile_iy) & (nr.tile_ix == row.tile_ix)].iloc[0]
    z = np.load(S41.NEUR / sec / "qa" / f"tile_{int(row.tile_iy):02d}_{int(row.tile_ix):02d}.npz")
    lab, origin, sc, gray = z["labels"], z["origin"], float(z["scale"]), z["gray_min"]
    px = S41.UM
    radius = round(cfg.stats.orient_radius_um / px)
    vh = int(radius * 1.35)
    own = S41.window_for(lab, origin, sc, r.scene_y, r.scene_x, int(r.soma_id), vh)
    own_win = S41.window_for(lab, origin, sc, r.scene_y, r.scene_x, int(r.soma_id), radius)
    py, pxx = round((r.scene_y - origin[0]) * sc), round((r.scene_x - origin[1]) * sc)
    bg = C.stretch(S41._crop(gray, py, pxx, vh, 255), 1, 99.5)
    inp, gr, gc = S41.section_frame(sec)
    wy, wx = inp.gridmap.scene_to_work(np.array([r.scene_y]), np.array([r.scene_x]))
    jy, jx = int(np.clip(round(wy[0]), 0, gr.shape[0] - 1)), int(np.clip(round(wx[0]), 0, gr.shape[1] - 1))
    gp = float(np.arctan2(-gc[jy, jx], -gr[jy, jx]))
    pia = S41.pia_axis(r.orient_axis_deg, r.orient_dev_deg, gp)
    soma_px = r.soma_radius_um / px
    br = skeleton_branches(own_win, soma_px, radius, SPUR_UM / px, px)
    kept = np.zeros(own_win.shape, bool)
    for b in br:
        kept[b.ys, b.xs] = True
    d = np.hypot(*(np.indices(own_win.shape) - radius))
    sk = skeletonize(own_win) & (d > soma_px + 3 / px) & (d <= radius)
    pruned = float((sk & ~_ndilate(kept)).sum() / max(sk.sum(), 1))
    print(f"example: {sec} soma {int(r.soma_id)}: {len(br)} segments, ring_cov {row.ring_cov:.2f}")
    return {"br": br, "radius": radius, "vh": vh, "px": px, "bg": bg, "own": own, "own_win": own_win, "pia_axis": pia,
            "pia_dir": gp, "soma_px": soma_px, "pruned": pruned, "m": neuron_branch_metrics(br, pia, lateral_deg=LATERAL)}


def pia_arrow(ax, x, y, phi, length) -> None:
    ax.annotate("", xy=(x + length * np.sin(phi), y + length * np.cos(phi)), xytext=(x, y),
                arrowprops={"arrowstyle": "-|>", "color": RED, "lw": 1.4})


def tag(ax, x, y, text, **kw) -> None:
    ax.text(x, y, text, color=kw.pop("color", C.INK), bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.85}, **kw)


def _view(ax, t: dict, grey: float) -> None:
    vh = t["vh"]
    ax.imshow(grey + (1 - grey) * t["bg"], cmap="gray", vmin=0, vmax=1)
    ax.set_xlim(0, 2 * vh)
    ax.set_ylim(2 * vh, 0)
    C.image_axis(ax)
    C.scale_bar(ax, 50 / t["px"], "50 µm")


def _ndilate(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    return ndimage.binary_dilation(mask, structure=np.ones((3, 3)), iterations=2)


def panel_label_skeleton(ax, t: dict) -> None:
    _view(ax, t, 0.4)
    vh, r = t["vh"], t["radius"]
    ov = np.zeros(t["own"].shape + (4,))
    ov[t["own"]] = [*plt.matplotlib.colors.to_rgb("#eda100"), 0.55]
    ax.imshow(ov)
    o = vh - r
    kept = np.zeros(t["own_win"].shape, bool)
    for b in t["br"]:
        kept[b.ys, b.xs] = True
    sk = skeletonize(t["own_win"])
    zone = (np.hypot(*np.indices(sk.shape) - r) > t["soma_px"] + 3 / t["px"]) & (np.hypot(*np.indices(sk.shape) - r) <= r)
    near = _ndilate(kept)
    gy, gx = np.nonzero(sk & zone & ~near)
    ax.scatter(gx + o, gy + o, s=2.2, color=RED, marker="x", linewidths=0.4, zorder=2)
    ys, xs = np.nonzero(sk & zone & near)
    ax.scatter(xs + o, ys + o, s=1.0, color=C.INK, linewidths=0, zorder=3)
    ax.add_patch(Circle((vh, vh), r, fill=False, ec=C.INK, lw=0.8, ls="--"))
    ax.add_patch(Circle((vh, vh), t["soma_px"] + 3 / t["px"], fill=False, ec=C.INK, lw=0.7, ls=":"))
    tag(ax, 6, 2 * vh - 6, "black: skeleton kept\nred ×: pruned spurs (< 8 µm)", fontsize=6, ha="left", va="bottom")
    tag(ax, 2 * vh - 6, 6, "dashed: 100 µm\ndotted: soma + 3 µm", fontsize=6, ha="right", va="top")
    ax.set_title("One neuron: label and skeleton", loc="center", fontsize=8)


def draw_branches(ax, t: dict, ms: float, trunk_ms: float | None = None) -> None:
    o = (t["vh"] - t["radius"]) if "vh" in t else (t["x"] - t["radius"], t["y"] - t["radius"])
    ox, oy = (o, o) if "vh" in t else o
    if trunk_ms is not None:                                # dark edge: branches near 45 deg are pale
        for b in t["br"]:
            ax.plot(b.xs + ox, b.ys + oy, ".", ms=(trunk_ms if b.on_trunk else ms) + 1.5, color="#4a5560", mew=0)
    for b in t["br"]:
        dev = _axial_deg(b.axis_rad, t["pia_axis"])
        big = trunk_ms is not None and b.on_trunk
        ax.plot(b.xs + ox, b.ys + oy, ".", ms=trunk_ms if big else ms, color=col(dev), mew=0)


def panel_branches(ax, t: dict) -> None:
    _view(ax, t, 0.75)
    vh, r = t["vh"], t["radius"]
    draw_branches(ax, t, 2.6, 4.8)
    ax.add_patch(Circle((vh, vh), r, fill=False, ec=C.INK, lw=0.8, ls="--"))
    pia_arrow(ax, 2 * vh - 30, 40, t["pia_dir"], 30)
    tag(ax, 2 * vh - 32 - 4 * np.sin(t["pia_dir"]), 56, "to pia", color=RED, fontsize=6.5, ha="right", va="center")
    m = t["m"]
    tag(ax, 6, 2 * vh - 6, f"{m['n_branches']} branches · {m['n_lateral']} lateral (≥ {LATERAL:.0f}°)\n"
        f"{m['L_lateral']:.0f} of {m['L_total']:.0f} µm lateral = {m['f_lateral']:.2f}", fontsize=6, ha="left", va="bottom")
    ys = np.concatenate([b.ys for b in t["br"] if b.on_trunk])
    xs = np.concatenate([b.xs for b in t["br"] if b.on_trunk])
    k = int(np.argsort(ys)[len(ys) // 2])                   # middle of the trunk, clear of the corner text
    ax.annotate("trunk", (xs[k] + vh - r, ys[k] + vh - r), xytext=(16, 0), textcoords="offset points", fontsize=6,
                va="center", arrowprops={"arrowstyle": "-", "lw": 0.6},
                bbox={"fc": "white", "ec": "none", "pad": 0.6, "alpha": 0.85})
    ax.set_title("Branches, coloured by angle", loc="center", fontsize=8)


def panel_crop(ax, D: dict, items: list[dict]) -> None:
    ax.imshow(0.6 + 0.4 * C.stretch(D["stack"].min(axis=0)), cmap="gray", vmin=0, vmax=1)
    for i, t in enumerate(items, 1):
        draw_branches(ax, t, 1.5)
        tag(ax, t["x"] + 6, t["y"] - 6, str(i), fontsize=6.5, fontweight="bold")
        ax.plot(t["x"], t["y"], "o", mfc="none", mec=C.INK, ms=4.5, mew=0.8)
    h, w = D["dist"].shape
    pia_arrow(ax, w * 0.9, h * 0.1, items[0]["pia_dir"], 45)
    tag(ax, w * 0.9 - 8, h * 0.1 + 20, "to pia", color=RED, fontsize=6.5, ha="right", va="center")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    C.image_axis(ax)
    C.scale_bar(ax, 100 / items[0]["px"], "100 µm")
    ax.set_title(f"Crop of M3/M4: branches of {len(items)} neurons (edge neurons partial)", loc="center", fontsize=8)


def angle_key(ax) -> None:
    ax.set_xlim(-0.25, 2.3)
    ax.set_ylim(-0.42, 1.4)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([-0.2, 1.3], [1.25, 1.25], color=RED, lw=1.2)
    ax.text(1.35, 1.25, "pial surface", color=RED, fontsize=6.5, ha="left", va="center")
    ax.add_patch(Wedge((0, 0), 1.08, 0, 90 - LATERAL, fc=col(75), alpha=0.16, ec="none"))
    for d in np.arange(0, 91, 7.5):
        r = np.radians(d)
        ax.plot([0, np.sin(r)], [0, np.cos(r)], color=col(d), lw=2.4, solid_capstyle="round")
    r = np.radians(LATERAL)
    ax.plot([0, 1.12 * np.sin(r)], [0, 1.12 * np.cos(r)], color=C.INK, lw=0.9, ls="--")
    ax.plot(0, 0, "o", color=C.INK, ms=4)
    ax.text(0.05, 1.1, "0°: radial", fontsize=6.5, ha="left", va="center")
    ax.text(1.22 * np.sin(r) + 0.04, 1.2 * np.cos(r), f"{LATERAL:.0f}°", fontsize=6.5, ha="left", va="center",
            fontweight="bold")
    ax.text(1.2, 0.35, f"lateral:\n≥ {LATERAL:.0f}° (shaded)", fontsize=6.5, ha="left", va="center")
    ax.text(1.12, 0.0, "90°: tangential", fontsize=6.5, ha="left", va="center")
    ax.text(-0.2, -0.2, "random directions: 44 % of\nbranches are lateral", fontsize=6.3, ha="left", va="top",
            color=C.MUTED)
    ax.set_title("Branch angle vs pia normal", loc="center", fontsize=8)


def share_hist(ax) -> None:
    R = pd.read_csv(HERE / "lateral_branches.csv")
    R = R[R.f_lateral.notna() & (R.n_branches >= 3)]
    bins = np.linspace(0, 1, 26)
    small = R[R.L_total < 600]
    ax.hist(R.f_lateral, bins=bins, color="#9aa4af", lw=0)
    ax.hist(small.f_lateral, bins=bins, color=col(75), lw=0)
    ax.axvline(0.44, ymax=0.84, color=C.INK, lw=0.9, ls="--")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)                  # room for the labels above the bars
    ax.text(0.455, ax.get_ylim()[1] * 0.80, "random: 0.44", fontsize=6.3, va="top")
    ax.set_xlabel("lateral share of skeleton length")
    ax.set_ylabel("neurons")
    ax.set_title(f"{len(R):,} SSp-hl neurons", loc="center", fontsize=8)
    ax.text(0.98, 0.95, "all (≥ 3 branches)", color="#59636e", transform=ax.transAxes, ha="right", fontsize=6.5)
    ax.text(0.98, 0.88, f"< 600 µm skeleton: {len(small):,}", color=col(75), transform=ax.transAxes, ha="right",
            fontsize=6.5)


def main() -> None:
    C.setup()
    cfg = load_config()
    D = dict(np.load(C.SCRATCH / "crop.npz"))
    items = analyse(cfg, D)
    ex = load_example(cfg)
    fig = plt.figure(figsize=(C.FULL_W, 6.0))
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.05], width_ratios=[1, 1, 0.95], hspace=0.22, wspace=0.1)
    axa, axb, axd = (fig.add_subplot(gs[0, i]) for i in range(3))
    axc = fig.add_subplot(gs[1, 0:2])
    axe = fig.add_subplot(gs[1, 2])
    panel_label_skeleton(axa, ex)
    panel_branches(axb, ex)
    angle_key(axd)
    panel_crop(axc, D, items)
    share_hist(axe)
    for ax, k in zip((axa, axb, axc, axd, axe), "abcde", strict=True):
        C.panel(ax, k, inside=ax in (axa, axb, axc), x=-0.06 if ax is axe else -0.02)
    C.save(fig, "m4b_lateral_branches")


if __name__ == "__main__":
    main()

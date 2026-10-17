"""Methodology figure for one section: whole Golgi slice -> atlas registration -> pia -> orientation.

  A  whole Golgi-Cox slice (slice TIFF) and tissue contour
  B  registered WHS atlas parcels on the slice (S1 = parcel 420 highlighted)
  C  pia = tissue contour near the atlas surface; isolines of distance to the pia; crop location
  D  1 mm crop of the CZI scan (minimum projection over z)
  E  somata and assigned neurites (one colour per neuron) with the 100 um estimator radius
  F  one neuron: skeleton used, mean axis, pial normal, deviation

Usage: uv run python scripts/plot_methodology.py --section 3_MIA_vetrino3_s000 [--parcel 420]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from aicspylibczi import CziFile  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from skimage.transform import resize  # noqa: E402

from neurites.assign import assign_neurites  # noqa: E402
from neurites.config import REPO_ROOT, load_config  # noqa: E402
from neurites.czi_io import read_gray_stack, scene_ref  # noqa: E402
from neurites.inputs import load_section_inputs  # noqa: E402
from neurites.layers import composite_layers  # noqa: E402
from neurites.neurite import segment_neurites  # noqa: E402
from neurites.orientation import local_axis  # noqa: E402
from neurites.pia import pial_surface  # noqa: E402
from neurites.sections import list_sections  # noqa: E402
from neurites.soma import detect_somata  # noqa: E402
from neurites.tile import _dist_for_tile  # noqa: E402
from neurites.tiling import Tile  # noqa: E402

S1_COL, PIA_COL, AXIS_COL = "#ffd400", "#e41a1c", "#00e5ff"


def stretch(a: np.ndarray, lo: float = 1, hi: float = 99.5) -> np.ndarray:
    p0, p1 = np.percentile(a, [lo, hi])
    return np.clip((a - p0) / max(p1 - p0, 1e-6), 0, 1)


def densest_cell(neurons: pd.DataFrame, parcel: int, size: int) -> tuple[int, int]:
    d = neurons[neurons.parcel_id == parcel]
    iy, ix = (d.scene_y // size).astype(int), (d.scene_x // size).astype(int)
    key = pd.Series(list(zip(iy, ix))).value_counts().index[0]
    return int(key[0] * size), int(key[1] * size)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", default="3_MIA_vetrino3_s000")
    ap.add_argument("--parcel", type=int, nargs="+", default=[420],
                    help="parcel(s) to highlight; the crop is centred on the first one")
    a = ap.parse_args()
    cfg = load_config()
    out_root = REPO_ROOT / cfg.io.out_dir
    rec = json.load(open(out_root / "scene_map.json"))[a.section]
    czi = CziFile(rec["czi"])
    ref = scene_ref(czi, Path(rec["czi"]), rec["scene"])
    inp = load_section_inputs(a.section, cfg, rec, ref.um_per_px)
    neurons = pd.read_csv(out_root / f"{a.section}_neurons.csv")

    pt = pd.read_csv(REPO_ROOT / "v4" / "parcels" / f"{a.section}_parcels.csv").set_index("label_id")["name"]
    names = "; ".join(f"{p} {pt.get(p, '?')}" for p in a.parcel)
    img = tifffile.imread(next(x for x in list_sections() if x.name == a.section).tiff_path).astype(float)
    if img.ndim == 3:
        img = img.mean(axis=-1)
    H, W = img.shape
    wh, ww = inp.labels.shape
    f = H / wh                                           # work grid -> slice TIFF grid
    work_px_um = inp.gridmap.um_per_tiff_px * H / wh
    labels = resize(inp.labels, (H, W), order=0, preserve_range=True, anti_aliasing=False).astype(int)
    tissue = inp.tissue_tiff
    dist = resize(inp.dist_work_um, (H, W), order=1)
    pia = pial_surface(inp.tissue_work, inp.labels, work_px_um, cfg.pia.atlas_tolerance_um,
                       cfg.pia.interhemispheric)
    py, px_ = np.nonzero(pia)

    # crop: densest 1 mm cell of the chosen parcel
    size = int(round(1000 / ref.um_per_px))
    y0, x0 = densest_cell(neurons, a.parcel[0], size)
    cy_w, cx_w = inp.gridmap.scene_to_work(np.array([y0, y0 + size]), np.array([x0, x0 + size]))
    box = (cx_w[0] * f, cy_w[0] * f, (cx_w[1] - cx_w[0]) * f, (cy_w[1] - cy_w[0]) * f)

    sc = cfg.io.scale
    stack = read_gray_stack(czi, ref, y0, x0, size, size, sc, cfg.io.z_workers)
    px = ref.um_per_px / sc
    tile = Tile(0, 0, (y0, x0, y0 + size, x0 + size), (y0, x0, y0 + size, x0 + size))
    dpx = _dist_for_tile(inp, tile, stack.shape[1:], sc, px)
    somas, soma_labels = detect_somata(stack, px, cfg.soma)
    layers = assign_neurites(segment_neurites(stack, px, cfg.neurite), soma_labels, px,
                             ref.z_um, cfg.assign)
    comp = composite_layers(layers)
    proj = stretch(stack.min(axis=0).astype(float), 1, 99)
    radius = int(round(cfg.stats.orient_radius_um / px))
    axes_ = {s.label: local_axis(layers, s, dpx, radius, cfg.stats.orient_min_skel_px) for s in somas}

    def dev(ax_):
        return np.degrees(abs((ax_.phi - ax_.pia_phi + np.pi / 2) % np.pi - np.pi / 2))

    fig, ax = plt.subplots(2, 3, figsize=(19, 12.5))
    gray = stretch(img, 1, 99.5)
    for k in range(3):
        ax[0, k].imshow(gray, cmap="gray")
        ax[0, k].axis("off")
    ax[0, 0].contour(tissue, [0.5], colors="cyan", linewidths=0.8)
    ax[0, 0].set_title("A  Golgi-Cox slice (whole scan, thumbnail)\nthe tissue mask outlines the section", fontsize=11)

    cm = plt.get_cmap("tab20")
    rgba = np.zeros((H, W, 4))
    rgba[labels > 0] = [0, 0, 0, 0.0]
    for lab in np.unique(labels[labels > 0]):
        rgba[labels == lab] = (*cm(lab % 20)[:3], 0.55)
    rgba[np.isin(labels, a.parcel)] = (*matplotlib.colors.to_rgb(S1_COL), 0.85)
    ax[0, 1].imshow(rgba)
    ax[0, 1].contour(labels, levels=np.unique(labels), colors="k", linewidths=0.15)
    ax[0, 1].set_title("B  Registration to the WHS rat atlas\nparcel labels warped onto the slice "
                       f"(yellow = {names})", fontsize=11)

    ax[0, 2].contour(tissue, [0.5], colors="cyan", linewidths=0.6)
    ax[0, 2].scatter(px_ * f, py * f, s=1.5, c=PIA_COL, linewidths=0, label="pia (tissue edge on the atlas surface)")
    lv = [500, 1000, 1500, 2000]
    cs = ax[0, 2].contour(np.where(tissue, dist, np.nan), lv, colors="w", linewidths=0.9, alpha=0.9)
    ax[0, 2].clabel(cs, fmt=lambda v: f"{v:.0f} um", fontsize=7)
    ax[0, 2].legend(loc="lower left", fontsize=8, frameon=True)
    ax[0, 2].set_title("C  Pia and distance to the pia\ncut edges / tears are not pia (far from the atlas surface)", fontsize=11)
    for k in (0, 1, 2):
        ax[0, k].add_patch(Rectangle(box[:2], box[2], box[3], fill=False, ec=S1_COL, lw=1.6))

    ax[1, 0].imshow(proj, cmap="gray")
    ax[1, 0].set_title("D  1 mm crop of the CZI scan (z-stack, minimum projection)\n"
                       "somata and neurites are dark", fontsize=11)
    ax[1, 1].imshow(proj, cmap="gray")
    lab_rgba = np.zeros(comp.shape + (4,))
    rng = np.random.default_rng(1)
    pal = rng.uniform(0.25, 1, (int(comp.max()) + 1, 3))
    m = comp > 0
    lab_rgba[m] = np.c_[pal[comp[m]], np.full(m.sum(), 0.9)]
    ax[1, 1].imshow(lab_rgba)
    for s in somas:
        ax[1, 1].add_patch(Circle((s.x, s.y), radius, fill=False, ec="w", lw=0.5, alpha=0.5))
    ax[1, 1].set_title(f"E  Soma detection + neurite assignment ({len(somas)} neurons)\n"
                       f"one colour per neuron; white circle = {cfg.stats.orient_radius_um:.0f} um estimator radius",
                       fontsize=11)

    # F: single illustrative neuron (coherent, many pixels, deviation not extreme)
    cand = [(s, ax_) for s, ax_ in ((s, axes_[s.label]) for s in somas) if ax_ is not None]
    if not cand:
        raise SystemExit(f"no neuron with an orientation estimate in {a.section}")
    s, ax_ = max(cand, key=lambda t: t[1].coherence * min(len(t[1].rows), 600) * (dev(t[1]) < 35))
    half = int(round(1.6 * radius))
    cy, cx = int(round(s.y)), int(round(s.x))
    r0, r1, c0, c1 = max(0, cy - half), cy + half, max(0, cx - half), cx + half
    ax[1, 2].imshow(proj[r0:r1, c0:c1], cmap="gray", extent=(c0, c0 + proj[r0:r1, c0:c1].shape[1],
                                                              r0 + proj[r0:r1, c0:c1].shape[0], r0))
    win = comp[r0:r1, c0:c1] == s.label
    ov = np.zeros(win.shape + (4,))
    ov[win] = (0.2, 0.9, 0.3, 0.45)
    ax[1, 2].imshow(ov, extent=(c0, c0 + win.shape[1], r0 + win.shape[0], r0))
    ax[1, 2].scatter(ax_.cols, ax_.rows, s=6, c="orange", linewidths=0, label="skeleton within radius")
    ax[1, 2].add_patch(Circle((cx, cy), radius, fill=False, ec="w", lw=1.2, ls="--"))
    L = radius * 1.15
    ax[1, 2].plot([cx - L * np.sin(ax_.phi), cx + L * np.sin(ax_.phi)],
                  [cy - L * np.cos(ax_.phi), cy + L * np.cos(ax_.phi)], color=AXIS_COL, lw=3,
                  label="mean neurite axis (structure tensor)")
    ax[1, 2].annotate("", xy=(cx + L * np.sin(ax_.pia_phi), cy + L * np.cos(ax_.pia_phi)), xytext=(cx, cy),
                      arrowprops={"arrowstyle": "-|>", "color": PIA_COL, "lw": 2.5})
    ax[1, 2].text(cx + 1.05 * L * np.sin(ax_.pia_phi), cy + 1.05 * L * np.cos(ax_.pia_phi), "to pia",
                  color=PIA_COL, fontsize=10, ha="center", va="center")
    ax[1, 2].text(0.03, 0.04, f"deviation = {dev(ax_):.0f} deg\n(0 = orthogonal to the surface,\n90 = parallel)\n"
                  f"coherence {ax_.coherence:.2f}, {len(ax_.rows)} skeleton px",
                  transform=ax[1, 2].transAxes, color="w", fontsize=10, va="bottom",
                  bbox={"fc": "k", "alpha": 0.6, "pad": 3})
    ax[1, 2].set_xlim(c0, c1)
    ax[1, 2].set_ylim(r1, r0)
    ax[1, 2].legend(loc="upper right", fontsize=8, frameon=True)
    ax[1, 2].set_title("F  Orientation estimate for one neuron\naxis of its own skeleton vs the local pial normal; "
                       "toward / away count alike", fontsize=11)
    for k in range(3):
        ax[1, k].axis("off")
    fig.suptitle(f"Method: {a.section}   slice -> atlas registration -> pia distance -> per-neuron arbor orientation",
                 fontsize=13)
    fig.tight_layout()
    out = out_root / "figures"
    out.mkdir(exist_ok=True)
    path = out / f"methodology_{a.section}_{'_'.join(map(str, a.parcel))}.png"
    fig.savefig(path, dpi=130)
    fig.savefig(path.with_suffix(".svg"))      # text and annotations stay vector; images are embedded
    print(path)


if __name__ == "__main__":
    main()

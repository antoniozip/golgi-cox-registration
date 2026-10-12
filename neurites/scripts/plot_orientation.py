"""Figures of the local arbor orientation estimate for one section.

  <section>_orientation_map.png   section overview: neurons coloured by deviation from the
                                  pia normal, deviation histogram, depth profile
  <section>_orientation_crop.png  one crop: skeleton used, mean axis and pia direction per neuron

Deviation: 0 deg = neurite axis along the pia normal (orthogonal to the cortical surface),
90 deg = parallel to the surface.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from aicspylibczi import CziFile  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from neurites.assign import assign_neurites  # noqa: E402
from neurites.config import REPO_ROOT, load_config  # noqa: E402
from neurites.czi_io import read_gray_stack, scene_ref  # noqa: E402
from neurites.inputs import load_section_inputs  # noqa: E402
from neurites.neurite import segment_neurites  # noqa: E402
from neurites.orientation import local_axis  # noqa: E402
from neurites.soma import detect_somata  # noqa: E402
from neurites.tile import _dist_for_tile  # noqa: E402
from neurites.tiling import Tile  # noqa: E402

logger = logging.getLogger(__name__)
CMAP = plt.get_cmap("coolwarm")          # blue = orthogonal to the surface, red = parallel
NORM = matplotlib.colors.Normalize(0, 90)


def overview(section: str, cfg, inp, neurons: pd.DataFrame, out: Path) -> None:
    v = neurons[neurons["orient_dev_deg"].notna()]
    wy, wx = inp.gridmap.scene_to_work(neurons["scene_y"].to_numpy(), neurons["scene_x"].to_numpy())
    ok = neurons["orient_dev_deg"].notna().to_numpy()
    fig = plt.figure(figsize=(19, 9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], hspace=0.28, wspace=0.12)
    ax = fig.add_subplot(gs[:, 0])
    ax.imshow(inp.tissue_work, cmap="gray_r", alpha=0.25)
    ax.contour(inp.labels > 0, [0.5], colors="k", linewidths=0.8)
    ax.scatter(wx[~ok], wy[~ok], s=3, c="0.65", linewidths=0, label="no orientation")
    sc = ax.scatter(wx[ok], wy[ok], s=7, c=neurons["orient_dev_deg"].to_numpy()[ok],
                    cmap=CMAP, norm=NORM, linewidths=0)
    ax.set_title(f"{section}: {len(v)} / {len(neurons)} neurons with an orientation")
    ax.axis("off")
    fig.colorbar(sc, ax=ax, location="bottom", fraction=0.03, pad=0.01,
                 label="deviation from pia normal (deg): 0 orthogonal, 90 parallel")

    ax = fig.add_subplot(gs[0, 1])
    bins = np.arange(0, 91, 10)
    for sel, name, col in ((v, "all", "k"), (v[v["parcel_id"] == 420], "parcel 420 (S1)", "tab:blue")):
        h, _ = np.histogram(sel["orient_dev_deg"], bins=bins)
        ax.step(bins[:-1] + 5, h / h.sum(), where="mid", color=col, label=f"{name}, n={len(sel)}")
    ax.axhline(10 / 90, color="0.5", ls="--", label="uniform axes")
    ax.set_xlabel("deviation from pia normal (deg)")
    ax.set_ylabel("fraction of neurons")
    ax.legend(frameon=False)
    ax.set_title("0 = orthogonal to the surface")

    ax = fig.add_subplot(gs[1, 1])
    edges = np.array([0, 150, 300, 450, 600, 800, 1000, 1250, 1500, 2000])
    mid = 0.5 * (edges[:-1] + edges[1:])
    cut = pd.cut(v["depth_um"], edges)
    for name, fn, col in (("within 30 deg of the normal", lambda x: (x < 30).mean(), "tab:blue"),
                          ("over 60 deg (parallel)", lambda x: (x > 60).mean(), "tab:red")):
        ax.plot(mid, v.groupby(cut, observed=False)["orient_dev_deg"].apply(fn).to_numpy(), "o-",
                color=col, label=name)
    ax.axhline(1 / 3, color="0.5", ls="--", label="uniform axes")
    ax.set_xlabel("distance from the pia (um)")
    ax.set_ylabel("fraction of neurons")
    ax.legend(frameon=False)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)


def crop(section: str, cfg, inp, czi, ref, y0: int, x0: int, size: int, out: Path) -> None:
    sc = cfg.io.scale
    stack = read_gray_stack(czi, ref, y0, x0, size, size, sc, cfg.io.z_workers)
    px = ref.um_per_px / sc
    tile = Tile(0, 0, (y0, x0, y0 + size, x0 + size), (y0, x0, y0 + size, x0 + size))
    dist = _dist_for_tile(inp, tile, stack.shape[1:], sc, px)
    somas, soma_labels = detect_somata(stack, px, cfg.soma)
    layers = assign_neurites(segment_neurites(stack, px, cfg.neurite), soma_labels, px,
                             ref.z_um, cfg.assign)
    proj = stack.min(axis=0)
    radius = int(round(cfg.stats.orient_radius_um / px))
    fig, axes = plt.subplots(1, 2, figsize=(22, 11))
    for a in axes:
        a.imshow(proj, cmap="gray", vmin=np.percentile(proj, 1), vmax=np.percentile(proj, 99))
        a.axis("off")
    n_ok = 0
    for s in somas:
        ax_ = local_axis(layers, s, dist, radius, cfg.stats.orient_min_skel_px)
        cy, cx = s.y, s.x
        axes[0].add_patch(Circle((cx, cy), radius, fill=False, ec="yellow", lw=0.6, alpha=0.6))
        if ax_ is None:
            axes[1].plot(cx, cy, "x", color="0.7", ms=5)
            continue
        n_ok += 1
        dev = np.degrees(abs((ax_.phi - ax_.pia_phi + np.pi / 2) % np.pi - np.pi / 2))
        col = CMAP(NORM(dev))
        axes[0].scatter(ax_.cols, ax_.rows, s=1.2, color=col, linewidths=0)
        half = 40 + 110 * ax_.coherence
        dr, dc = np.cos(ax_.phi), np.sin(ax_.phi)
        axes[1].plot([cx - half * dc, cx + half * dc], [cy - half * dr, cy + half * dr],
                     color=col, lw=3.5, solid_capstyle="round")
        axes[1].annotate("", xy=(cx + 80 * np.sin(ax_.pia_phi), cy + 80 * np.cos(ax_.pia_phi)),
                         xytext=(cx, cy), arrowprops={"arrowstyle": "->", "color": "red", "lw": 1.4})
        axes[1].text(cx + 8, cy - 8, f"{dev:.0f}", color="white", fontsize=8,
                     bbox={"fc": "k", "alpha": 0.5, "pad": 0.5, "lw": 0})
    axes[0].set_title(f"skeleton used within {cfg.stats.orient_radius_um:.0f} um of each soma "
                      "(colour = deviation)")
    axes[1].set_title(f"mean axis per neuron (length ~ coherence, colour = deviation, text = deg); "
                      f"red = pia direction; {n_ok}/{len(somas)} neurons")
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=axes, fraction=0.02, pad=0.01,
                 label="deviation from pia normal (deg): 0 orthogonal, 90 parallel")
    fig.savefig(out, dpi=75, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", required=True)
    ap.add_argument("--crop", type=int, nargs=3, metavar=("Y0", "X0", "SIZE"),
                    help="scene-pixel crop for the per-neuron figure (omit to skip it)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    rec = json.load(open(REPO_ROOT / cfg.io.out_dir / "scene_map.json"))[args.section]
    czi = CziFile(rec["czi"])
    ref = scene_ref(czi, Path(rec["czi"]), rec["scene"])
    inp = load_section_inputs(args.section, cfg, rec, ref.um_per_px)
    neurons = pd.read_csv(REPO_ROOT / cfg.io.out_dir / f"{args.section}_neurons.csv")
    out_dir = REPO_ROOT / cfg.io.out_dir / "qa_orientation"
    out_dir.mkdir(parents=True, exist_ok=True)
    overview(args.section, cfg, inp, neurons, out_dir / f"{args.section}_orientation_map.png")
    if args.crop:
        crop(args.section, cfg, inp, czi, ref, *args.crop,
             out_dir / f"{args.section}_orientation_crop.png")
    logger.info("figures in %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

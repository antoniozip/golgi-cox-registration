"""Per-section review PNG: the four densest 333 um cells (distinct parcels), neuron
outlines coloured by the deviation of the local arbor orientation from the pia normal
(blue = orthogonal to the surface, red = parallel) and the mean axis of each neuron.
    uv run python scripts/render_review.py --section NAME   |   --all
Needs the QA bundles written by run_section (save_qa)."""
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
from skimage.segmentation import find_boundaries  # noqa: E402

from neurites.config import REPO_ROOT, load_config  # noqa: E402
from neurites.czi_io import scene_ref  # noqa: E402

logger = logging.getLogger("render_review")
CMAP = plt.get_cmap("coolwarm")
NORM = matplotlib.colors.Normalize(0, 90)
CELLS_PER_SIDE = 3                                   # a 1 mm core = 3 x 3 cells of 333 um


def pick_cells(neurons: pd.DataFrame, core_px: int, cell_px: int,
               n: int = 4) -> list[tuple[int, int, int, int]]:
    """(tile_iy, tile_ix, ky, kx) of the densest cells with distinct majority parcels."""
    v = neurons[neurons["orient_dev_deg"].notna()].copy()
    if v.empty:
        return []
    v["ky"] = ((v["scene_y"] - v["tile_iy"] * core_px) // cell_px).clip(0, CELLS_PER_SIDE - 1).astype(int)
    v["kx"] = ((v["scene_x"] - v["tile_ix"] * core_px) // cell_px).clip(0, CELLS_PER_SIDE - 1).astype(int)
    grp = v.groupby(["tile_iy", "tile_ix", "ky", "kx"])
    counts = grp.size().sort_values(ascending=False)
    parcel = grp["parcel_id"].agg(lambda s: s.mode().iat[0])
    chosen, used = [], set()
    for key, _ in counts.items():
        if parcel[key] in used:
            continue
        chosen.append(tuple(int(k) for k in key))
        used.add(parcel[key])
        if len(chosen) == n:
            break
    return chosen


def _crop(a: np.ndarray, y0: int, x0: int, n: int) -> np.ndarray:
    """a[y0:y0+n, x0:x0+n] padded with zeros to (n, n) where it leaves the bundle."""
    out = np.zeros((n, n), a.dtype)
    sub = a[max(0, y0):y0 + n, max(0, x0):x0 + n]
    out[:sub.shape[0], :sub.shape[1]] = sub
    return out


def render_section(name: str) -> bool:
    cfg = load_config()
    base = REPO_ROOT / cfg.io.out_dir
    neurons = pd.read_csv(base / f"{name}_neurons.csv")
    rec = json.load(open(base / "scene_map.json"))[name]
    um = scene_ref(CziFile(rec["czi"]), Path(rec["czi"]), rec["scene"]).um_per_px
    core_px = int(cfg.tile.core_um / um)
    cell_px = core_px // CELLS_PER_SIDE
    scale = cfg.io.scale
    n = int(cell_px * scale)
    panels = []
    for iy, ix, ky, kx in pick_cells(neurons, core_px, cell_px, n=8):
        bundle = base / name / "qa" / f"tile_{iy:02d}_{ix:02d}.npz"
        if bundle.exists():
            panels.append((iy, ix, ky, kx, bundle))
        if len(panels) == 4:
            break
    if not panels:
        logger.warning("%s: no QA bundle / no neurons with an orientation", name)
        return False
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    for ax, (iy, ix, ky, kx, bundle) in zip(axes.ravel(), panels):
        qa = np.load(bundle)
        oy, ox = qa["origin"]
        sy0, sx0 = iy * core_px + ky * cell_px, ix * core_px + kx * cell_px
        y0, x0 = int((sy0 - oy) * scale), int((sx0 - ox) * scale)
        gray = _crop(qa["gray_min"], y0, x0, n)
        lab = _crop(qa["labels"], y0, x0, n)
        lo, hi = np.percentile(gray[gray > 0], [1, 99]) if (gray > 0).any() else (0, 255)
        ax.imshow(gray, cmap="gray", vmin=lo, vmax=hi)
        rows = neurons[(neurons.tile_iy == iy) & (neurons.tile_ix == ix)].set_index("soma_id")
        edge = find_boundaries(lab, mode="inner")
        rgba = np.zeros(lab.shape + (4,), np.float32)
        for sid in np.unique(lab[lab > 0]):
            if sid in rows.index and np.isfinite(rows.at[sid, "orient_dev_deg"]):
                rgba[(lab == sid) & edge] = CMAP(NORM(rows.at[sid, "orient_dev_deg"]))
        ax.imshow(rgba)
        for _, r in rows[rows["orient_dev_deg"].notna()].iterrows():
            x, y = (r["scene_x"] - sx0) * scale, (r["scene_y"] - sy0) * scale
            if 0 <= x < n and 0 <= y < n:
                phi = np.deg2rad(r["orient_axis_deg"])
                half = 25 + 70 * r["orient_coherence"]
                ax.plot([x - half * np.sin(phi), x + half * np.sin(phi)],
                        [y - half * np.cos(phi), y + half * np.cos(phi)],
                        color=CMAP(NORM(r["orient_dev_deg"])), lw=3, solid_capstyle="round")
                ax.plot(x, y, ".", color="yellow", ms=4)
        parcel = int(rows.loc[rows["orient_dev_deg"].notna(), "parcel_id"].mode().iat[0])
        ax.set_xlim(0, n)
        ax.set_ylim(n, 0)
        ax.set_title(f"tile ({iy},{ix}) cell ({ky},{kx}), parcel {parcel}", fontsize=10)
        ax.axis("off")
    valid = int(neurons["orient_dev_deg"].notna().sum())
    fig.suptitle(f"{name}: {len(neurons)} neurons, {valid} with an orientation "
                 "(blue = orthogonal to the pia, red = parallel; line = mean axis, length ~ coherence)",
                 fontsize=11)
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=axes, fraction=0.02, pad=0.01,
                 label="deviation from pia normal (deg)")
    out = base / "review"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if not args.all and not args.section:
        ap.error("give --section NAME or --all")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    base = REPO_ROOT / load_config().io.out_dir
    names = ([p.name[: -len("_neurons.csv")] for p in sorted(base.glob("*_neurons.csv"))]
             if args.all else [args.section])
    done = sum(render_section(n) for n in names)
    logger.info("rendered %d of %d sections", done, len(names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

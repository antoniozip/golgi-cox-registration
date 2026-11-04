"""Review/QA rendering helpers."""
from __future__ import annotations

import json
import logging
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
import tifffile                                      # noqa: E402
from aicspylibczi import CziFile                     # noqa: E402
from matplotlib.axes import Axes                     # noqa: E402
from matplotlib.figure import Figure                 # noqa: E402

from neurites.config import REPO_ROOT, NeuritesConfig          # noqa: E402
from neurites.czi_io import parse_scaling                       # noqa: E402
from neurites.grid import GridMap, gridmap_from_record         # noqa: E402
from neurites.soma import Soma                                  # noqa: E402

logger = logging.getLogger(__name__)


def load_gridmap(name: str, cfg: NeuritesConfig) -> GridMap:
    """GridMap of a section from scene_map.json and its labels.tif shape."""
    with open(REPO_ROOT / cfg.io.out_dir / "scene_map.json") as fh:
        recs = json.load(fh)
    labels = tifffile.imread(REPO_ROOT / "v4" / "parcels" / f"{name}_labels.tif")
    rec = recs[name]
    ref_um = parse_scaling(CziFile(rec["czi"]).meta)["X"]
    return gridmap_from_record(rec, labels.shape, ref_um)


def stretch(img: np.ndarray, lo_pct: float = 1.0, hi_pct: float = 99.5) -> np.ndarray:
    """Float image clipped to the lo/hi percentiles and scaled to [0, 1]."""
    f = img.astype(np.float32)
    lo, hi = np.percentile(f, [lo_pct, hi_pct])
    if hi <= lo:
        return np.zeros_like(f)
    return np.clip((f - lo) / (hi - lo), 0.0, 1.0)


def _show(ax: Axes, img: np.ndarray, title: str) -> None:
    ax.imshow(stretch(img), cmap="gray", vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def default_focus_z(somas: Sequence[Soma], n_z: int) -> int:
    """Most frequent soma z (ties -> lower z); middle plane without somata."""
    if not somas:
        return n_z // 2
    zs, counts = np.unique([s.z for s in somas], return_counts=True)
    return int(zs[int(np.argmax(counts))])


def crop_panels(stack: np.ndarray, somas: Sequence[Soma], neurite_mask: np.ndarray,
                px_um: float, extra: Sequence[tuple[str, np.ndarray]] | None = None,
                focus_z: int | None = None) -> Figure:
    """Panel 1: stretched min projection, all somata coloured by focal plane.
    Panel 2: plane `focus_z` with somata within |dz|<=1 and that plane's neurite
    mask. Further panels: label images over the focal plane."""
    n_z = stack.shape[0]
    fz = default_focus_z(somas, n_z) if focus_z is None else int(focus_z)
    proj = stack.min(axis=0)
    plane = stack[fz]
    n = 2 + len(extra or [])
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    _show(axes[0], proj, f"min projection ({px_um:.2f} um/px); circle colour = focal plane z")
    cmap = plt.get_cmap("viridis")
    for s in somas:
        axes[0].add_patch(plt.Circle(
            (s.x, s.y), max(s.radius_um / px_um, 3), fill=False,
            color=cmap(s.z / max(n_z - 1, 1)), lw=1.4))
    near = [s for s in somas if abs(s.z - fz) <= 1]
    pm = neurite_mask[fz]
    _show(axes[1], plane, f"plane z={fz}: {len(near)} somata (|dz|<=1), "
                          f"neurite px {100.0 * pm.mean():.1f}% of plane")
    ov = np.zeros(plane.shape + (4,), np.float32)
    ov[pm] = (0.0, 1.0, 1.0, 0.45)
    axes[1].imshow(ov)
    for s in near:
        axes[1].add_patch(plt.Circle((s.x, s.y), max(s.radius_um / px_um, 3), fill=False,
                                     color="red", lw=1.2))
    for ax, (title, lab) in zip(axes[2:], extra or []):
        _show(ax, plane, title)
        rng = np.random.default_rng(1)
        k = int(lab.max())
        lut = np.vstack([[0, 0, 0, 0], np.column_stack(
            [rng.random((k, 3)), np.full(k, 0.55)])])
        ax.imshow(lut[lab])
    fig.tight_layout()
    return fig


def parcel_points(labels: np.ndarray, ids: Sequence[int],
                  n: int) -> list[tuple[int, float, float]]:
    """(id, row, col) of the first n ids present in `labels`.

    The point is the parcel pixel nearest to the parcel's pixel centroid, so it
    always lies inside the parcel even when the parcel is non-convex. Ids absent
    from `labels` are skipped with a warning.
    """
    pts: list[tuple[int, float, float]] = []
    for pid in ids:
        if len(pts) == n:
            break
        ys, xs = np.nonzero(labels == pid)
        if ys.size == 0:
            logger.warning("parcel %s has no pixels in the label image; skipped", pid)
            continue
        k = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2))
        pts.append((int(pid), float(ys[k]), float(xs[k])))
    return pts

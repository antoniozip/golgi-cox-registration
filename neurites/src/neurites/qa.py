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


def _show(ax: Axes, img: np.ndarray, title: str) -> None:
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def crop_panels(stack: np.ndarray, somas: Sequence[Soma], neurite_mask: np.ndarray,
                px_um: float,
                extra: Sequence[tuple[str, np.ndarray]] | None = None) -> Figure:
    """Minimum projection, somata + neurite overlay, and optional label panels."""
    proj = stack.min(axis=0)
    n = 2 + len(extra or [])
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    _show(axes[0], proj, f"min projection ({px_um:.2f} um/px)")
    _show(axes[1], proj, f"{len(somas)} somata, neurites (cyan)")
    ov = np.zeros(proj.shape + (4,), np.float32)
    ov[neurite_mask.any(axis=0)] = (0.0, 1.0, 1.0, 0.45)
    axes[1].imshow(ov)
    for s in somas:
        axes[1].add_patch(plt.Circle((s.x, s.y), max(s.radius_um / px_um, 3), fill=False,
                                     color="red", lw=1.2))
    for ax, (title, lab) in zip(axes[2:], extra or []):
        _show(ax, proj, title)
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

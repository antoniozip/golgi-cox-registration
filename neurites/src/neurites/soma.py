"""Soma detection: dark blobs that survive a disk opening, in 3D."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from neurites.config import SomaCfg

_STRUCT_3D = ndimage.generate_binary_structure(3, 1)


@dataclass(frozen=True)
class Soma:
    label: int
    z: int
    y: float
    x: float
    radius_um: float
    n_planes: int


def background_level(stack: np.ndarray) -> float:
    """Bright (unstained) background: 90th percentile of a subsampled stack."""
    return float(np.percentile(stack[:, ::4, ::4], 90))


def darkness(plane: np.ndarray, bg: float) -> np.ndarray:
    """Stain density in [0, 1]: 0 = background, 1 = black."""
    d = (bg - plane.astype(np.float32)) / max(bg, 1.0)
    return np.clip(d, 0.0, 1.0)


def disk_opening(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """Morphological opening by a disk, via distance transforms (fast on large
    planes): erode = interior farther than r from the background, dilate back."""
    eroded = ndimage.distance_transform_edt(mask) > radius_px
    if not eroded.any():
        return eroded
    return ndimage.distance_transform_edt(~eroded) <= radius_px


def detect_somata(stack: np.ndarray, px_um: float,
                  cfg: SomaCfg) -> tuple[list[Soma], np.ndarray]:
    """Detect somata as 3D components of per-plane disk-opened dark masks."""
    bg = background_level(stack)
    r_px = 0.5 * cfg.min_diam_um / px_um
    mask = np.zeros(stack.shape, dtype=bool)
    for z in range(stack.shape[0]):
        mask[z] = disk_opening(darkness(stack[z], bg) > cfg.dark_thresh, r_px)
    comp, _ = ndimage.label(mask, structure=_STRUCT_3D)
    labels = np.zeros(stack.shape, dtype=np.int32)
    somas: list[Soma] = []
    for i, sl in enumerate(ndimage.find_objects(comp), start=1):
        if sl is None:
            continue
        sub = comp[sl] == i
        areas = sub.sum(axis=(1, 2))
        planes = np.flatnonzero(areas)
        if planes.size < cfg.min_planes:
            continue
        zi = int(planes[np.argmax(areas[planes])])
        eq_diam = 2.0 * np.sqrt(areas[zi] / np.pi) * px_um
        if eq_diam > cfg.max_diam_um:
            continue
        yy, xx = np.nonzero(sub[zi])
        if yy.size >= 3:
            ev = np.linalg.eigvalsh(np.cov(np.vstack([yy, xx])))
            if np.sqrt(ev[1] / max(ev[0], 1e-6)) > cfg.max_axis_ratio:
                continue
        lab = len(somas) + 1
        labels[sl][sub] = lab
        somas.append(Soma(lab, sl[0].start + zi, float(yy.mean() + sl[1].start),
                          float(xx.mean() + sl[2].start), eq_diam / 2.0,
                          int(planes.size)))
    return somas, labels

"""Pial surface of a registered section and the distance map to it."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _edge(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, border_value=1)


def pial_surface(tissue: np.ndarray, labels: np.ndarray, px_um: float,
                 tol_um: float) -> np.ndarray:
    """Tissue contour pixels that coincide (within tol_um) with the atlas brain
    surface. Cut edges (the hemisection midline), tears, ventricular holes and
    ventral truncation are tissue contours far from the atlas surface and drop out."""
    atlas_edge = _edge(labels > 0)
    near = ndimage.distance_transform_edt(~atlas_edge) * px_um <= tol_um
    pia = _edge(tissue) & near
    if not pia.any():
        raise ValueError("no pial surface")
    return pia


def pia_distance_um(tissue: np.ndarray, labels: np.ndarray, px_um: float,
                    tol_um: float) -> np.ndarray:
    """Distance (um, float32) from every pixel to the nearest pial-surface pixel."""
    pia = pial_surface(tissue, labels, px_um, tol_um)
    return (ndimage.distance_transform_edt(~pia) * px_um).astype(np.float32)

"""Coordinate mapping between the CZI scene, the registration TIFF and the
registration working grid (v4/parcels/<name>_labels.tif).

All maps use corner-aligned pixel coordinates (p * (n_out - 1) / (n_in - 1)),
the convention of scipy.ndimage.zoom that the registration used to build the
working grid from the TIFF."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy import ndimage
from skimage.registration import phase_cross_correlation

DIHEDRAL_OPS: tuple[str, ...] = ("id", "r90", "r180", "r270", "fx", "fy", "tr", "atr")
INVERSE_OP: dict[str, str] = {"id": "id", "r90": "r270", "r270": "r90", "r180": "r180",
                              "fx": "fx", "fy": "fy", "tr": "tr", "atr": "atr"}
_TRANSPOSING = {"r90", "r270", "tr", "atr"}

Coords = tuple[np.ndarray, np.ndarray]


def apply_op(a: np.ndarray, op: str) -> np.ndarray:
    """Apply one of the eight dihedral operations to a 2-D array."""
    return {"id": lambda: a, "r90": lambda: np.rot90(a, 1),
            "r180": lambda: np.rot90(a, 2), "r270": lambda: np.rot90(a, 3),
            "fx": lambda: a[::-1], "fy": lambda: a[:, ::-1],
            "tr": lambda: a.T, "atr": lambda: a[::-1, ::-1].T}[op]()


def op_shape(op: str, h: int, w: int) -> tuple[int, int]:
    """Shape of apply_op(a, op) for an (h, w) array."""
    return (w, h) if op in _TRANSPOSING else (h, w)


def op_point(op: str, y: ArrayLike, x: ArrayLike, h: int, w: int) -> Coords:
    """Where pixel (y, x) of an (h, w) array lands in apply_op(a, op)."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    return {"id": lambda: (y, x), "r90": lambda: (w - 1 - x, y),
            "r180": lambda: (h - 1 - y, w - 1 - x), "r270": lambda: (x, h - 1 - y),
            "fx": lambda: (h - 1 - y, x), "fy": lambda: (y, w - 1 - x),
            "tr": lambda: (x, y), "atr": lambda: (w - 1 - x, h - 1 - y)}[op]()


@dataclass(frozen=True)
class SceneFit:
    op: str
    shift_yx: tuple[float, float]
    ncc: float


def _standardise(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    a = a - a.mean()
    s = a.std()
    return a / (s if s > 0 else 1.0)


def _fit_shape(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, a.dtype)
    h, w = min(shape[0], a.shape[0]), min(shape[1], a.shape[1])
    out[:h, :w] = a[:h, :w]
    return out


def fit_scene_to_tiff(thumb: np.ndarray, tiff: np.ndarray) -> SceneFit:
    """Dihedral op (and residual translation) that registers a scene thumbnail
    onto the registration TIFF; ncc = normalised cross-correlation after it."""
    ref = _standardise(ndimage.gaussian_filter(tiff.astype(np.float32), 2))
    best: tuple[float, str, np.ndarray] | None = None
    for op in DIHEDRAL_OPS:
        t = apply_op(thumb.astype(np.float32), op)
        t = ndimage.zoom(t, (tiff.shape[0] / t.shape[0], tiff.shape[1] / t.shape[1]),
                         order=1)
        t = _standardise(ndimage.gaussian_filter(_fit_shape(t, tiff.shape), 2))
        ncc = float((t * ref).mean())
        if best is None or ncc > best[0]:
            best = (ncc, op, t)
    assert best is not None
    ncc, op, t = best
    # Plain (un-whitened) cross-correlation: phase whitening is noise-dominated on
    # smooth tissue images and returns a zero shift.
    shift, _, _ = phase_cross_correlation(ref, t, upsample_factor=1, normalization=None)
    ncc2 = float((ndimage.shift(t, shift, order=1) * ref).mean())
    if ncc2 > ncc:
        return SceneFit(op, (float(shift[0]), float(shift[1])), ncc2)
    return SceneFit(op, (0.0, 0.0), ncc)


def _scale(p: ArrayLike, n_in: int, n_out: int) -> np.ndarray:
    return np.asarray(p, float) * (n_out - 1) / (n_in - 1)


@dataclass(frozen=True)
class GridMap:
    scene_hw: tuple[int, int]
    thumb_hw: tuple[int, int]
    tiff_hw: tuple[int, int]
    work_hw: tuple[int, int]
    op: str
    shift_yx: tuple[float, float]
    ref_um: float                      # scene um per pixel (CZI metadata)

    def scene_to_tiff(self, y: ArrayLike, x: ArrayLike) -> Coords:
        (sh, sw), (th, tw), (H, W) = self.scene_hw, self.thumb_hw, self.tiff_hw
        oy, ox = op_point(self.op, _scale(y, sh, th), _scale(x, sw, tw), th, tw)
        oh, ow = op_shape(self.op, th, tw)
        return (_scale(oy, oh, H) + self.shift_yx[0],
                _scale(ox, ow, W) + self.shift_yx[1])

    def tiff_to_scene(self, ty: ArrayLike, tx: ArrayLike) -> Coords:
        (sh, sw), (th, tw), (H, W) = self.scene_hw, self.thumb_hw, self.tiff_hw
        oh, ow = op_shape(self.op, th, tw)
        oy = _scale(np.asarray(ty, float) - self.shift_yx[0], H, oh)
        ox = _scale(np.asarray(tx, float) - self.shift_yx[1], W, ow)
        y, x = op_point(INVERSE_OP[self.op], oy, ox, oh, ow)
        return _scale(y, th, sh), _scale(x, tw, sw)

    def tiff_to_work(self, ty: ArrayLike, tx: ArrayLike) -> Coords:
        (H, W), (wh, ww) = self.tiff_hw, self.work_hw
        return _scale(ty, H, wh), _scale(tx, W, ww)

    def work_to_tiff(self, wy: ArrayLike, wx: ArrayLike) -> Coords:
        (H, W), (wh, ww) = self.tiff_hw, self.work_hw
        return _scale(wy, wh, H), _scale(wx, ww, W)

    def scene_to_work(self, y: ArrayLike, x: ArrayLike) -> Coords:
        return self.tiff_to_work(*self.scene_to_tiff(y, x))

    @property
    def um_per_tiff_px(self) -> float:
        """Physical size of a TIFF pixel (rows), from the scene geometry."""
        extent = self.scene_hw[1] if self.op in _TRANSPOSING else self.scene_hw[0]
        return self.ref_um * extent / self.tiff_hw[0]


def gridmap_from_record(rec: dict, work_hw: tuple[int, int], ref_um: float) -> GridMap:
    """Build a GridMap from a scene_map.json record."""
    return GridMap(tuple(rec["scene_hw"]), tuple(rec["thumb_hw"]),
                   tuple(rec["tiff_hw"]), tuple(work_hw), rec["op"],
                   tuple(rec["shift_yx"]), ref_um)

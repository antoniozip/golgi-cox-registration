"""Coordinate mapping between the CZI scene, the registration TIFF and the
registration working grid (v4/parcels/<name>_labels.tif).

All maps use corner-aligned pixel coordinates (p * (n_out - 1) / (n_in - 1)),
the convention of scipy.ndimage.zoom that the registration used to build the
working grid from the TIFF."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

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


def _pad_crop(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Top-left aligned pad (False) / crop of a boolean array to `shape`."""
    out = np.zeros(shape, bool)
    h, w = min(shape[0], a.shape[0]), min(shape[1], a.shape[1])
    out[:h, :w] = a[:h, :w]
    return out


def footprint_iou(thumb: np.ndarray, tiff: np.ndarray) -> float:
    """IoU of the scanned-region footprints of a scene thumbnail (<250: tissue
    on a white background) and a registration TIFF (>0: bright on a 0
    background), both padded/cropped top-left to the TIFF canvas."""
    ft = _pad_crop(np.asarray(thumb) < 250, tiff.shape)
    fr = np.asarray(tiff) > 0
    union = np.logical_or(ft, fr).sum()
    return float(np.logical_and(ft, fr).sum() / union) if union else 0.0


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
    canvas_hw: tuple[int, int] | None = None   # TIFF file shape; None = tiff_hw

    @property
    def _canvas(self) -> tuple[int, int]:
        return self.canvas_hw if self.canvas_hw is not None else self.tiff_hw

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
        (H, W), (wh, ww) = self._canvas, self.work_hw
        return _scale(ty, H, wh), _scale(tx, W, ww)

    def work_to_tiff(self, wy: ArrayLike, wx: ArrayLike) -> Coords:
        (H, W), (wh, ww) = self._canvas, self.work_hw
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
                   tuple(rec["shift_yx"]), ref_um,
                   tuple(rec["canvas_hw"]) if rec.get("canvas_hw") else None)

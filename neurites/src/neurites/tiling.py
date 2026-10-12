"""Tile plan on the CZI scene grid: core + halo, ownership by soma position."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neurites.grid import GridMap


@dataclass(frozen=True)
class Tile:
    iy: int
    ix: int
    core: tuple[int, int, int, int]        # y0, x0, y1, x1 (scene px, half-open)
    read: tuple[int, int, int, int]        # core grown by the halo, clipped to the scene


def plan_tiles(scene_h: int, scene_w: int, core_px: int, halo_px: int) -> list[Tile]:
    tiles = []
    for iy, y0 in enumerate(range(0, scene_h, core_px)):
        for ix, x0 in enumerate(range(0, scene_w, core_px)):
            y1, x1 = min(y0 + core_px, scene_h), min(x0 + core_px, scene_w)
            read = (max(0, y0 - halo_px), max(0, x0 - halo_px),
                    min(scene_h, y1 + halo_px), min(scene_w, x1 + halo_px))
            tiles.append(Tile(iy, ix, (y0, x0, y1, x1), read))
    return tiles


def tile_owns(tile: Tile, y: float, x: float) -> bool:
    y0, x0, y1, x1 = tile.core
    return y0 <= y < y1 and x0 <= x < x1


def tiles_with_tissue(tiles: list[Tile], tissue_tiff: np.ndarray, gridmap: GridMap,
                      min_frac: float = 0.01) -> list[Tile]:
    """Tiles whose core footprint holds at least min_frac tissue (sampled on a
    16 x 16 grid of scene points mapped into the TIFF)."""
    keep = []
    H, W = tissue_tiff.shape
    for t in tiles:
        y0, x0, y1, x1 = t.core
        ys = np.linspace(y0, y1 - 1, 16)[:, None] * np.ones((1, 16))
        xs = np.linspace(x0, x1 - 1, 16)[None, :] * np.ones((16, 1))
        ty, tx = gridmap.scene_to_tiff(ys, xs)
        ok = (ty >= 0) & (ty <= H - 1) & (tx >= 0) & (tx <= W - 1)
        iy = np.clip(np.rint(ty).astype(int), 0, H - 1)
        ix = np.clip(np.rint(tx).astype(int), 0, W - 1)
        frac = float((tissue_tiff[iy, ix] & ok).mean())
        if frac >= min_frac:
            keep.append(t)
    return keep

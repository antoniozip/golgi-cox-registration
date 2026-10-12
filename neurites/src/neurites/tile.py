"""Analysis of one tile: segmentation, assignment, direction, parcel lookup."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from neurites.assign import assign_neurites
from neurites.config import NeuritesConfig
from neurites.czi_io import SceneRef, read_gray_stack
from neurites.direction import neuron_vectors
from neurites.inputs import SectionInputs
from neurites.layers import composite_layers
from neurites.neurite import segment_neurites
from neurites.orientation import neuron_orientation
from neurites.soma import Soma, detect_somata
from neurites.tiling import Tile, tile_owns

logger = logging.getLogger(__name__)

NEURON_COLUMNS = ["section", "tile_iy", "tile_ix", "soma_id", "scene_y", "scene_x",
                  "z_plane", "soma_radius_um", "parcel_id", "boundary_um",
                  "near_boundary", "has_vector", "rel_angle_deg", "abs_angle_deg",
                  "length_um", "depth_um", "centre_offset_um", "area_px", "layer",
                  "orient_dev_deg", "orient_coherence", "orient_n_px", "orient_axis_deg"]


@dataclass(frozen=True)
class StackResult:
    somas: list[Soma]
    layers: list[np.ndarray]
    table: pd.DataFrame


def analyse_stack(stack: np.ndarray, px_um: float, z_um: float,
                  dist_px: np.ndarray, cfg: NeuritesConfig) -> StackResult:
    """Pure analysis of a gray stack (z, y, x): somata, neurites, neuron label
    layers and one table row per neuron (stack-pixel coordinates)."""
    somas, soma_labels = detect_somata(stack, px_um, cfg.soma)
    if not somas:
        return StackResult([], [], pd.DataFrame())
    neurite = segment_neurites(stack, px_um, cfg.neurite)
    layers = assign_neurites(neurite, soma_labels, px_um, z_um, cfg.assign)
    vec = neuron_vectors(layers, dist_px, px_um, cfg.stats.min_area_px)
    if vec.empty:
        return StackResult(somas, layers, vec)
    info = pd.DataFrame([{"soma_id": s.label, "soma_y_px": s.y, "soma_x_px": s.x,
                          "z_plane": s.z, "soma_radius_um": s.radius_um} for s in somas])
    orient = neuron_orientation(layers, somas, dist_px, px_um, cfg.stats.orient_radius_um,
                                cfg.stats.orient_min_skel_px)
    table = vec.merge(info, on="soma_id", how="left").merge(orient, on="soma_id", how="left")
    table["centre_offset_um"] = px_um * np.hypot(table["centre_x_px"] - table["soma_x_px"],
                                                 table["centre_y_px"] - table["soma_y_px"])
    return StackResult(somas, layers, table)


def _dist_for_tile(inputs: SectionInputs, tile: Tile, shape_hw: tuple[int, int],
                   scale: float, px_um: float) -> np.ndarray:
    """Distance to the pia (pixels of the tile grid) by sampling the working-grid map."""
    ys = tile.read[0] + np.arange(shape_hw[0]) / scale
    xs = tile.read[1] + np.arange(shape_hw[1]) / scale
    wy, wx = inputs.gridmap.scene_to_work(ys[:, None], xs[None, :])
    coords = np.stack([np.broadcast_to(wy, shape_hw), np.broadcast_to(wx, shape_hw)])
    d_um = ndimage.map_coordinates(inputs.dist_work_um, coords, order=1, mode="nearest")
    return d_um.astype(np.float64) / px_um


def process_tile(czi, ref: SceneRef, tile: Tile, inputs: SectionInputs, section: str,
                 cfg: NeuritesConfig, qa_path: Path | None = None) -> pd.DataFrame:
    scale = cfg.io.scale
    y0, x0, y1, x1 = tile.read
    stack = read_gray_stack(czi, ref, y0, x0, y1 - y0, x1 - x0, scale, cfg.io.z_workers)
    px_um = ref.um_per_px / scale
    dist_px = _dist_for_tile(inputs, tile, stack.shape[1:], scale, px_um)
    res = analyse_stack(stack, px_um, ref.z_um, dist_px, cfg)
    if qa_path is not None and res.layers:
        qa_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(qa_path, gray_min=stack.min(axis=0),
                            labels=composite_layers(res.layers),
                            origin=np.array([y0, x0]), scale=scale)
    if len(res.somas) > cfg.tile.max_somata:
        logger.warning("tile %d,%d: %d somata (> %d), flagged", tile.iy, tile.ix,
                       len(res.somas), cfg.tile.max_somata)
    t = res.table
    if t.empty:
        return pd.DataFrame(columns=NEURON_COLUMNS)
    t = t.copy()
    t["scene_y"] = y0 + t["soma_y_px"] / scale
    t["scene_x"] = x0 + t["soma_x_px"] / scale
    t = t[[tile_owns(tile, y, x) for y, x in zip(t["scene_y"], t["scene_x"])]].copy()
    if t.empty:
        return pd.DataFrame(columns=NEURON_COLUMNS)
    wy, wx = inputs.gridmap.scene_to_work(t["scene_y"].to_numpy(), t["scene_x"].to_numpy())
    iy = np.clip(np.rint(wy).astype(int), 0, inputs.labels.shape[0] - 1)
    ix = np.clip(np.rint(wx).astype(int), 0, inputs.labels.shape[1] - 1)
    t["parcel_id"] = inputs.labels[iy, ix].astype(int)
    t["boundary_um"] = inputs.boundary_um[iy, ix]
    t["near_boundary"] = t["boundary_um"] < cfg.stats.boundary_um
    far = t["depth_um"] > cfg.pia.max_distance_um
    t.loc[far, ["rel_angle_deg", "abs_angle_deg", "orient_dev_deg",
                 "orient_axis_deg"]] = np.nan
    t["section"], t["tile_iy"], t["tile_ix"] = section, tile.iy, tile.ix
    return t[NEURON_COLUMNS].reset_index(drop=True)

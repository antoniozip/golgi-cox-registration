"""Registration outputs a section's analysis needs (read from disk)."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import tifffile
from skimage.transform import resize

from neurites.config import REPO_ROOT, NeuritesConfig
from neurites.grid import GridMap, gridmap_from_record
from neurites.pia import pia_distance_and_mode


@dataclass(frozen=True)
class SectionInputs:
    tissue_tiff: np.ndarray       # bool, TIFF grid (masks_v2)
    tissue_work: np.ndarray       # bool, working grid
    labels: np.ndarray            # uint16 WHS labels, working grid
    boundary_um: np.ndarray       # float32 distance to the nearest parcel boundary
    gridmap: GridMap
    dist_work_um: np.ndarray      # float32 distance to the pia (um), working grid
    pia_mode: str = "outer"       # "interhemispheric" or "outer" (no midline found / not asked)


def load_section_inputs(name: str, cfg: NeuritesConfig, scene_rec: dict,
                        ref_um: float) -> SectionInputs:
    parcels = REPO_ROOT / "v4" / "parcels"
    labels = tifffile.imread(parcels / f"{name}_labels.tif")
    boundary = tifffile.imread(parcels / f"{name}_boundary_um.tif").astype(np.float32)
    tissue_tiff = tifffile.imread(REPO_ROOT / "masks_v2" / f"{name}_mask.tif") > 0
    tissue_work = resize(tissue_tiff.astype(np.float32), labels.shape, order=1,
                         anti_aliasing=True) > 0.5
    gm = gridmap_from_record(scene_rec, labels.shape, ref_um)
    work_px_um = gm.um_per_tiff_px * tissue_tiff.shape[0] / labels.shape[0]
    dist, pia_mode = pia_distance_and_mode(tissue_work, labels, work_px_um, cfg.pia.atlas_tolerance_um,
                                           cfg.pia.interhemispheric)
    return SectionInputs(tissue_tiff, tissue_work, labels, boundary, gm, dist, pia_mode)

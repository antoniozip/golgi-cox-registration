"""CZI access: slide lookup, scene metadata, gray z-stack reads."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from xml.etree.ElementTree import Element

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SceneRef:
    czi_path: Path
    scene: int
    x0: int
    y0: int
    w: int
    h: int
    um_per_px: float
    z_um: float
    n_z: int


def find_slide_czi(groups_dir: Path, series: str) -> Path:
    """The slide's CZI under groups_dir/<group>/: exact stem, case-insensitive
    (3_MIA_vetrino4-001.czi is a different file and never matches)."""
    cands = [p for p in groups_dir.glob("*/*.czi")
             if p.stem.lower() == series.lower()]
    if not cands:
        raise FileNotFoundError(f"no CZI for slide {series} under {groups_dir}")
    if len(cands) > 1:
        raise FileNotFoundError(f"ambiguous CZI for slide {series}: {cands}")
    return cands[0]


def parse_scaling(root: Element) -> dict[str, float]:
    """um per pixel (X, Y) and per plane (Z) from the CZI metadata."""
    out: dict[str, float] = {}
    for d in root.iter("Distance"):
        axis, val = d.get("Id"), d.find("Value")
        if axis and val is not None and val.text:
            out[axis] = float(val.text) * 1e6
    return out


def scene_ref(czi, czi_path: Path, scene: int) -> SceneRef:
    bb = czi.get_all_scene_bounding_boxes()[scene]
    dims = czi.get_dims_shape()[scene]
    sc = parse_scaling(czi.meta)
    return SceneRef(czi_path, scene, int(bb.x), int(bb.y), int(bb.w), int(bb.h),
                    sc["X"], sc["Z"], int(dims["Z"][1]))


def _read_plane(czi, ref: SceneRef, y0: int, x0: int, h: int, w: int,
                scale: float, z: int) -> np.ndarray:
    a = czi.read_mosaic(region=(ref.x0 + x0, ref.y0 + y0, w, h),
                        scale_factor=scale, C=0, Z=z)
    rgb = np.asarray(a).reshape(a.shape[-3:])[..., :3]
    return rgb.mean(axis=-1).astype(np.uint8)


def read_gray_stack(czi, ref: SceneRef, y0: int, x0: int, h: int, w: int,
                    scale: float, workers: int = 4) -> np.ndarray:
    """uint8 gray stack (z, h', w') of a scene region (full-res px, relative
    to the scene origin), downsampled by `scale`."""
    with ThreadPoolExecutor(workers) as ex:
        planes = list(ex.map(
            lambda z: _read_plane(czi, ref, y0, x0, h, w, scale, z),
            range(ref.n_z)))
    return np.stack(planes)

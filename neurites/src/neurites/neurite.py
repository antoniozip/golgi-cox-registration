"""Neurite segmentation: per-plane ridge filter on the stain density."""
from __future__ import annotations

import numpy as np
from skimage.filters import sato
from skimage.morphology import remove_small_objects

from neurites.config import NeuriteCfg
from neurites.soma import background_level, darkness


def segment_neurites(stack: np.ndarray, px_um: float, cfg: NeuriteCfg) -> np.ndarray:
    """Bool mask of stained ridges (dendrites, axons, terminals) per plane.

    A pixel is neurite when its ridge response exceeds both a fraction of the
    plane's 99.5th-percentile response and an absolute floor, it is stained
    (darkness > min_dark), and its 2D component is long enough."""
    bg = background_level(stack)
    sigmas = [s / px_um for s in cfg.sigmas_um]
    min_size = max(4, int(round(cfg.min_component_um / px_um * 2)))
    out = np.zeros(stack.shape, dtype=bool)
    for z in range(stack.shape[0]):
        d = darkness(stack[z], bg)
        r = sato(d, sigmas=sigmas, black_ridges=False)
        thr = max(cfg.rel_thresh * float(np.percentile(r, 99.5)), cfg.min_response)
        m = (r > thr) & (d > cfg.min_dark)
        out[z] = remove_small_objects(m, min_size=min_size)
    return out

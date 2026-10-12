"""Flatten 3D neuron labels into non-overlapping 2D label images ("layers")."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def flatten_layers(labels3d: np.ndarray) -> list[np.ndarray]:
    """Each neuron's xy projection goes into the first layer where it overlaps no
    other neuron's projection (largest first), so the 2D analysis sees every
    neuron intact even when neurons overlap in xy but not in depth."""
    objs = ndimage.find_objects(labels3d)
    projections = {}
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        m = (labels3d[sl] == i).any(axis=0)
        projections[i] = (sl[1], sl[2], m)
    order = sorted(projections, key=lambda l: -int(projections[l][2].sum()))
    h, w = labels3d.shape[1:]
    occupied: list[np.ndarray] = []
    layers: list[np.ndarray] = []
    for lab in order:
        ys, xs, m = projections[lab]
        for occ, img in zip(occupied, layers):
            if not (occ[ys, xs] & m).any():
                break
        else:
            occ, img = np.zeros((h, w), bool), np.zeros((h, w), np.int32)
            occupied.append(occ)
            layers.append(img)
        occ[ys, xs] |= m
        img[ys, xs][m] = lab
    return layers

"""Neurite -> soma assignment (geodesic, depth-aware)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import dijkstra
from skimage.segmentation import watershed

from neurites.config import AssignCfg
from neurites.layers import flatten_layers

_OFFSETS = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1)
            for dx in (-1, 0, 1) if (dz, dy, dx) > (0, 0, 0)]       # 13 of 26


def _slices(shape: tuple[int, ...], d: tuple[int, ...]) -> tuple[tuple[slice, ...], tuple[slice, ...]]:
    src = tuple(slice(max(0, -k), s - max(0, k)) for k, s in zip(d, shape))
    dst = tuple(slice(max(0, k), s - max(0, -k)) for k, s in zip(d, shape))
    return src, dst


def _graph(mask: np.ndarray, px_um: float, z_um: float) -> tuple[sparse.csr_matrix, np.ndarray]:
    n = int(mask.sum())
    if n >= 2**31:
        raise ValueError(f"too many voxels for int32 graph indices: {n}")
    idx = np.full(mask.shape, -1, dtype=np.int32)
    idx[mask] = np.arange(n, dtype=np.int32)
    # pass 1: count edges per offset so the edge arrays are allocated once
    counts = []
    for d in _OFFSETS:
        src, dst = _slices(mask.shape, d)
        counts.append(int(np.count_nonzero(mask[src] & mask[dst])))
    total = sum(counts)
    if total == 0:
        return sparse.csr_matrix((n, n)), idx
    rows = np.empty(total, dtype=np.int32)
    cols = np.empty(total, dtype=np.int32)
    wts = np.empty(total, dtype=np.float32)
    pos = 0
    for d, c in zip(_OFFSETS, counts):
        if c == 0:
            continue
        src, dst = _slices(mask.shape, d)
        both = mask[src] & mask[dst]
        rows[pos:pos + c] = idx[src][both]
        cols[pos:pos + c] = idx[dst][both]
        wts[pos:pos + c] = np.sqrt((d[0] * z_um) ** 2 + (d[1] * px_um) ** 2 + (d[2] * px_um) ** 2)
        pos += c
        del both
    g = sparse.coo_matrix((wts, (rows, cols)), shape=(n, n)).tocsr()
    del rows, cols, wts
    return g, idx


def assign_geodesic(neurite_mask: np.ndarray, soma_labels: np.ndarray, px_um: float,
                    z_um: float, max_arbor_um: float) -> np.ndarray:
    """Label every neurite voxel with the soma it is geodesically nearest to,
    walking only through stained voxels (so neurons overlapping in xy but
    separated in depth stay separate); farther than max_arbor_um -> 0."""
    if neurite_mask.shape != soma_labels.shape:
        raise ValueError("neurite_mask and soma_labels must have the same shape")
    is_soma = soma_labels > 0
    out = np.zeros(soma_labels.shape, dtype=np.int32)
    if not is_soma.any():
        return out
    mask = neurite_mask | is_soma
    g, idx = _graph(mask, px_um, z_um)
    seeds = idx[is_soma]                         # C order, aligned with the labels below
    seed_label = soma_labels[is_soma]
    dist, _, src = dijkstra(g, directed=False, indices=seeds, min_only=True,
                            return_predecessors=True, limit=max_arbor_um)
    lookup = np.zeros(g.shape[0], dtype=np.int32)
    lookup[seeds] = seed_label
    reached = np.isfinite(dist) & (dist <= max_arbor_um) & (src >= 0)
    node_label = np.zeros(g.shape[0], dtype=np.int32)
    node_label[reached] = lookup[src[reached]]
    out[mask] = node_label
    return out


def assign_flat_watershed(neurite_mask: np.ndarray, soma_labels: np.ndarray,
                          px_um: float, max_arbor_um: float) -> list[np.ndarray]:
    """Baseline: flood from the somata over the stack's minimum projection (all
    depths collapsed). Neurons overlapping in xy but not in depth get merged or
    stolen from; kept to compare against assign_geodesic."""
    soma2d = soma_labels.max(axis=0)
    mask2d = neurite_mask.any(axis=0) | (soma2d > 0)
    if not (soma2d > 0).any():
        return []
    lab = watershed(np.zeros(mask2d.shape, np.float32), markers=soma2d, mask=mask2d,
                    connectivity=2).astype(np.int32)
    far = ndimage.distance_transform_edt(soma2d == 0) * px_um > max_arbor_um
    lab[far] = 0
    return [lab]


def assign_neurites(neurite_mask: np.ndarray, soma_labels: np.ndarray, px_um: float,
                    z_um: float, cfg: AssignCfg) -> list[np.ndarray]:
    """Neuron label layers (2D int32 images, labels = soma labels)."""
    if cfg.method == "geodesic":
        lab3d = assign_geodesic(neurite_mask, soma_labels, px_um, z_um, cfg.max_arbor_um)
        return flatten_layers(lab3d)
    if cfg.method == "flat":
        return assign_flat_watershed(neurite_mask, soma_labels, px_um, cfg.max_arbor_um)
    raise ValueError(f"unknown assign method: {cfg.method!r}")

"""Neurite -> soma assignment (geodesic, depth-aware)."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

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

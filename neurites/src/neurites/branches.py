"""Branches of one neuron's skeleton, and per-neuron lateral-branch metrics.

The neuron's own label (a boolean window centred on the soma) is skeletonised; skeleton pixels within
radius_px of the soma, outside the soma disk (radius + 3 um), that connect to the soma are split at junctions
into branches. Short terminal spurs are pruned. The trunk is the longest geodesic path from the soma.
Branch directions use the same ridge angle as neurites.orientation, so the whole-arbor axis agrees with
the stored orientation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize

from neurites.orientation import _ridge_phi

_S8 = np.ones((3, 3), bool)
_SQ2 = float(np.sqrt(2.0))
_SOMA_MARGIN_UM = 3.0
_ROOT_TOL_PX = 2.0
_MAX_PRUNE_ROUNDS = 12


@dataclass(frozen=True)
class Branch:
    length_um: float
    axis_rad: float            # doubled-angle mean ridge angle atan2(dc, dr), in (-pi/2, pi/2]
    n_px: int
    on_trunk: bool
    ys: np.ndarray             # window coordinates
    xs: np.ndarray
    phis: np.ndarray           # ridge angle at each pixel


def _degree(mask: np.ndarray) -> np.ndarray:
    return (ndimage.convolve(mask.astype(np.int8), _S8.astype(np.int8), mode="constant") - 1) * mask


def _path_length(ys: np.ndarray, xs: np.ndarray) -> float:
    """Length (px) of a thin pixel path: greedy walk from an end through unvisited 8-neighbours."""
    pts = {(int(y), int(x)) for y, x in zip(ys, xs, strict=True)}
    nb = lambda p: [(p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a or b)]
    ends = [p for p in pts if sum(q in pts for q in nb(p)) <= 1]
    cur = ends[0] if ends else next(iter(pts))
    seen, total = {cur}, 0.0
    while True:
        nxt = [q for q in nb(cur) if q in pts and q not in seen]
        if not nxt:
            return total
        nxt.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
        total += _SQ2 if (nxt[0][0] != cur[0] and nxt[0][1] != cur[1]) else 1.0
        cur = nxt[0]
        seen.add(cur)


def _segments(skel: np.ndarray, root: np.ndarray):
    """Pieces of the skeleton between junctions: list of (ys, xs, free_end, root_end, touches_junction)."""
    deg = _degree(skel)
    junc = skel & (deg >= 3)
    lab, _ = ndimage.label(skel & ~junc, structure=_S8)
    near_j = ndimage.binary_dilation(junc, structure=_S8)
    out = []
    py, px = np.nonzero(lab)
    order = np.argsort(lab[py, px], kind="stable")
    py, px = py[order], px[order]
    cut = np.flatnonzero(np.diff(lab[py, px])) + 1
    for ys, xs in zip(np.split(py, cut), np.split(px, cut), strict=True):
        if not len(ys):
            continue
        end = deg[ys, xs] <= 1
        out.append((ys, xs, bool((end & ~root[ys, xs]).any()), bool((end & root[ys, xs]).any()),
                    bool(near_j[ys, xs].any())))
    return out


def _prune(skel: np.ndarray, root: np.ndarray, spur_px: float, allowed: np.ndarray) -> np.ndarray:
    for _ in range(_MAX_PRUNE_ROUNDS):
        drop = [(ys, xs) for ys, xs, free, rooted, tj in _segments(skel, root)
                if free and tj and not rooted and _path_length(ys, xs) < spur_px]
        if not drop:
            break
        skel = skel.copy()
        for ys, xs in drop:
            skel[ys, xs] = False
        # re-thin: removing a spur leaves a one-pixel stub at its junction
        skel = skeletonize(ndimage.binary_dilation(skel, structure=_S8)) & allowed
    return skel


def _trunk_pixels(skel: np.ndarray, root: np.ndarray) -> set[tuple[int, int]]:
    ys, xs = np.nonzero(skel)
    idx = -np.ones(skel.shape, int)
    idx[ys, xs] = np.arange(len(ys))
    rows, cols, w = [], [], []
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            if not (a or b):
                continue
            ny, nx = ys + a, xs + b
            ok = (ny >= 0) & (ny < skel.shape[0]) & (nx >= 0) & (nx < skel.shape[1])
            j = np.full(len(ys), -1)
            j[ok] = idx[ny[ok], nx[ok]]
            m = j >= 0
            rows.append(np.arange(len(ys))[m]); cols.append(j[m]); w.append(np.full(m.sum(), _SQ2 if a and b else 1.0))
    g = coo_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(len(ys),) * 2).tocsr()
    src = np.nonzero(root[ys, xs])[0]
    dist, pred, _ = dijkstra(g, indices=src, min_only=True, return_predecessors=True)
    dist[~np.isfinite(dist)] = -1
    cur = int(np.argmax(dist))
    path = set()
    while cur >= 0:
        path.add((int(ys[cur]), int(xs[cur])))
        cur = int(pred[cur]) if pred[cur] >= 0 else -1
    return path


def skeleton_branches(own: np.ndarray, soma_r_px: float, radius_px: float, spur_px: float,
                      px_um: float) -> list[Branch]:
    if not own.any():
        return []
    cy, cx = own.shape[0] // 2, own.shape[1] // 2
    d = np.hypot(*np.indices(own.shape) - np.array([cy, cx])[:, None, None])
    inner = soma_r_px + _SOMA_MARGIN_UM / px_um
    allowed = (d > inner) & (d <= radius_px)
    skel = skeletonize(own) & allowed
    root = d <= inner + _ROOT_TOL_PX
    for _ in range(2):
        lab, n = ndimage.label(skel, structure=_S8)
        if n == 0:
            return []
        keep = np.isin(lab, np.unique(lab[skel & root]))
        skel = _prune(skel & keep, root, spur_px, allowed)
    lab, n = ndimage.label(skel, structure=_S8)
    skel = np.isin(lab, np.unique(lab[skel & root])) & (lab > 0)
    if not skel.any():
        return []
    path = _trunk_pixels(skel, root)
    phi = _ridge_phi(own)
    out = []
    for ys, xs, *_ in _segments(skel, root):
        ph = phi[ys, xs]
        axis = 0.5 * np.arctan2(np.sin(2 * ph).mean(), np.cos(2 * ph).mean())
        on = np.mean([(int(y), int(x)) in path for y, x in zip(ys, xs, strict=True)]) > 0.5
        out.append(Branch(_path_length(ys, xs) * px_um, float(axis), len(ys), bool(on), ys, xs, ph))
    return out


def _axial_deg(axis: float, pia_phi: float) -> float:
    return float(np.degrees(abs((axis - pia_phi + np.pi / 2) % np.pi - np.pi / 2)))


def _set_theta(branches: list[Branch], pia_phi: float) -> float:
    """Axial deviation (deg, 0-90) of the pixel-weighted doubled-angle mean axis of a set of branches."""
    if not branches:
        return float("nan")
    ph = np.concatenate([b.phis for b in branches])
    return _axial_deg(0.5 * float(np.arctan2(np.sin(2 * ph).mean(), np.cos(2 * ph).mean())), pia_phi)


def neuron_branch_metrics(branches: list[Branch], pia_phi: float, lateral_deg: float = 50.0,
                          min_branch_um: float = 10.0) -> dict:
    """Branch counts and lengths (lateral = axial angle to the pia normal >= lateral_deg) and arbor axes.

    Branches shorter than min_branch_um add to the lengths but not to the counts."""
    lat = [b for b in branches if _axial_deg(b.axis_rad, pia_phi) >= lateral_deg]
    total = float(sum(b.length_um for b in branches))
    l_lat = float(sum(b.length_um for b in lat))
    return {
        "n_branches": sum(b.length_um >= min_branch_um for b in branches),
        "n_lateral": sum(b.length_um >= min_branch_um for b in lat),
        "L_total": total, "L_lateral": l_lat,
        "f_lateral": l_lat / total if total > 0 else float("nan"),
        "theta_all": _set_theta(branches, pia_phi),
        "theta_trunk": _set_theta([b for b in branches if b.on_trunk], pia_phi),
        "theta_smaller": _set_theta([b for b in branches if not b.on_trunk], pia_phi),
    }

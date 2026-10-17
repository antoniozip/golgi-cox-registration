"""Pial surface of a registered section and the distance map to it.

The surface has two parts: the outer pia (tissue contour that coincides with the atlas
brain surface) and the medial wall, i.e. the interhemispheric surface that faces the other
hemisphere across the fissure. The atlas carries no side and its brain mask spans both
hemispheres, so the medial wall is not an atlas edge; it is found as the mirror axis of
the registered labels (left and right cortex carry the same parcel at mirrored positions)."""
from __future__ import annotations

import logging

import numpy as np
from numpy.polynomial import Polynomial
from scipy import ndimage, stats

logger = logging.getLogger(__name__)

ALGORITHM = "mirror-curve-2"    # change whenever the pia definition changes: outputs of other versions are redone

_FIT_TOL_UM = 80.0              # midline samples farther than this from the fit are outliers
_MIN_ROWS_UM = 300.0            # shortest usable midline (valid rows)
_TIE = 0.01                     # axis columns within this of the best mirror score are one axis
_DORSAL_UM = 4000.0             # the first fit only uses this much of the dorsal brain
_MIN_INLIERS = 0.5               # share of cortical rows that must agree with the axis
_MAX_DEGREE = 2                 # the axis is a polynomial of at most this degree in the row
_DEGREE_SLACK = 0.03            # a higher degree must add more than this inlier share
_RANSAC_TRIALS = 300
_RMS_RATIO, _RMS_FLOOR_PX = 1.25, 0.5   # a lower degree is kept while its residual is within this of the best
_WIDE_UM = 2500.0               # the labels must mirror over this half-width, not just near the axis
_MIN_WIDE = 0.6                 # mean mirror agreement over the wide window
_MIRROR_PX = 2                  # a fissure wall needs a partner this close to its mirror position
_WALL_REACH_UM = 800.0          # fissure walls farther than this from the midline are not medial pia


def _edge(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, border_value=1)


def cortical_mask(labels: np.ndarray) -> np.ndarray:
    """WHS isocortical parcels: cingulate 2 (10) and 400-430 without the claustrum (412)."""
    return ((labels >= 400) & (labels <= 430) & (labels != 412)) | (labels == 10)


def _wide_mirror_score(labels: np.ndarray, cand: np.ndarray, reach: int,
                       chunk: int = 64) -> np.ndarray:
    """Per row and candidate axis column: share of mirrored label pairs that agree over `reach`
    pixels on each side (image borders count as unlabelled)."""
    pad = np.pad(labels, ((0, 0), (reach, reach)))
    d = np.arange(1, reach + 1)
    out = np.full((labels.shape[0], len(cand)), np.nan)
    for y0 in range(0, labels.shape[0], chunk):
        block = pad[y0:y0 + chunk]
        left = block[:, (cand + reach)[:, None] - d]
        right = block[:, (cand + reach)[:, None] + d]
        seen = (left > 0) | (right > 0)
        n = seen.sum(axis=2)
        agree = ((left == right) & seen).sum(axis=2)
        out[y0:y0 + chunk] = np.where(n >= min(8, reach), agree / np.maximum(n, 1), np.nan)
    return out


def _axis_midpoints(wide: np.ndarray, cand: np.ndarray) -> np.ndarray:
    """Per row, the axis column the labels mirror about best over the wide window: the centre of
    the run of columns that tie for the best score. NaN when even the best score is below
    _MIN_WIDE, or when the run touches the search window and may be truncated."""
    mid = np.full(wide.shape[0], np.nan)
    for y, row in enumerate(wide):
        if not np.isfinite(row).any():
            continue
        best = np.nanmax(row)
        if best < _MIN_WIDE:
            continue
        tie = np.nan_to_num(row, nan=-1.0) >= best - _TIE
        k = int(np.argmax(row == best))
        lo = hi = k
        while lo > 0 and tie[lo - 1]:
            lo -= 1
        while hi < len(row) - 1 and tie[hi + 1]:
            hi += 1
        if lo == 0 or hi == len(row) - 1:
            continue
        mid[y] = 0.5 * (cand[lo] + cand[hi])
    return mid


def _theil_sen(y: np.ndarray, x: np.ndarray, tol_px: float):
    """Straight axis by Theil-Sen (median of pairwise slopes), refit on its inliers."""
    slope, icpt, _, _ = stats.theilslopes(x, y)
    keep = np.abs(slope * y + icpt - x) <= tol_px
    return (keep, 1) if keep.sum() >= 10 else None


def _ransac_poly(y: np.ndarray, x: np.ndarray, tol_px: float, deg: int, rng):
    top, top_keep = -1, None
    for _ in range(_RANSAC_TRIALS):
        pick = rng.choice(len(y), deg + 1, replace=False)
        if len(np.unique(y[pick])) <= deg:
            continue
        keep = np.abs(Polynomial.fit(y[pick], x[pick], deg)(y) - x) <= tol_px
        if keep.sum() > top:
            top, top_keep = int(keep.sum()), keep
    return (top_keep, deg) if top_keep is not None and top >= 10 else None


def _robust_curve(y: np.ndarray, x: np.ndarray, tol_px: float,
                  max_degree: int = _MAX_DEGREE) -> Polynomial | None:
    """Axis x(y) as a polynomial of degree <= max_degree: among the degrees whose inlier share
    is within _DEGREE_SLACK of the best, the lowest one whose residual is close to the smallest
    (a straight line is kept unless the curve fits clearly better). Refit by least squares on
    the inliers. None when too few rows agree."""
    if len(y) < 10:
        return None
    rng = np.random.default_rng(0)
    found = [_theil_sen(y, x, tol_px)] + [_ransac_poly(y, x, tol_px, d, rng)
                                          for d in range(2, max_degree + 1)]
    cands = []
    for hit in found:
        if hit is None:
            continue
        keep, deg = hit
        for _ in range(2):
            keep = np.abs(Polynomial.fit(y[keep], x[keep], deg)(y) - x) <= tol_px
            if keep.sum() < 10:
                break
        else:
            fit = Polynomial.fit(y[keep], x[keep], deg)
            cands.append((float(keep.mean()), float(np.sqrt(np.mean((fit(y[keep]) - x[keep]) ** 2))), fit))
    if not cands:
        return None
    share = max(c[0] for c in cands)
    ok = [c for c in cands if c[0] >= share - _DEGREE_SLACK]
    rms = min(c[1] for c in ok)
    return next(fit for _, r, fit in ok if r <= _RMS_RATIO * rms + _RMS_FLOOR_PX)


def _axis_columns(fit: Polynomial, lo: float, hi: float, ys: np.ndarray, width: int) -> np.ndarray:
    """Axis column per row; outside the fitted rows [lo, hi] the axis continues straight down
    from its end point (an end tangent of a curve would swing it sideways)."""
    x = fit(np.clip(ys, lo, hi))
    return np.clip(np.rint(x).astype(int), 0, width - 1)


def _mirror_agreement(labels: np.ndarray, rows: np.ndarray, axis: np.ndarray, reach: int) -> float:
    """Mean over rows of the share of mirrored label pairs (about the axis column) that agree."""
    d = np.arange(1, reach + 1)
    width = labels.shape[1]
    lc, rc = axis[rows][:, None] - d, axis[rows][:, None] + d
    left = np.where(lc >= 0, labels[rows[:, None], np.clip(lc, 0, width - 1)], 0)
    right = np.where(rc < width, labels[rows[:, None], np.clip(rc, 0, width - 1)], 0)
    seen = (left > 0) | (right > 0)
    n = seen.sum(axis=1)
    ok = n > 0
    if not ok.any():
        return 0.0
    return float(np.mean(((left == right) & seen).sum(axis=1)[ok] / n[ok]))


def _cortical_extent(on_cortex: np.ndarray, max_gap: int) -> tuple[int | None, int]:
    """First cortical row of the axis and the last one before a non-cortical run > max_gap."""
    if not on_cortex.any():
        return None, 0
    first = int(np.argmax(on_cortex))
    last, gap = first, 0
    for y in range(first, len(on_cortex)):
        if on_cortex[y]:
            last, gap = y, 0
        else:
            gap += 1
            if gap > max_gap:
                break
    return first, last


def interhemispheric_midline(tissue: np.ndarray, labels: np.ndarray, px_um: float,
                             half_um: float = 450.0, search_um: float = 1500.0,
                             max_gap_um: float = 150.0, wide_um: float = _WIDE_UM) -> np.ndarray:
    """Bool mask of the interhemispheric plane through the cortex: the mirror axis of the
    registered labels (a smooth curve, not necessarily straight), from where it meets the
    cortex at the dorsal surface down to the end of the cortex (a non-cortical run longer than
    max_gap_um). Empty when no axis is found, or when the labels do not mirror about it over
    wide_um on each side."""
    out = np.zeros(labels.shape, bool)
    height, width = labels.shape
    cols = np.flatnonzero((labels > 0).any(axis=0))
    if cols.size == 0:
        return out
    half = max(2, int(round(half_um / px_um)))
    centre, reach = (cols[0] + cols[-1]) // 2, int(round(search_um / px_um))
    cand = np.arange(max(half, centre - reach), min(width - half - 1, centre + reach) + 1)
    if cand.size < 3:
        return out
    wide_reach = max(half, int(round(wide_um / px_um)))
    mid = _axis_midpoints(_wide_mirror_score(labels, cand, wide_reach), cand)
    top = int(np.argmax((labels[:, cand] > 0).any(axis=1)))
    rows = np.flatnonzero(np.isfinite(mid))
    rows = rows[(rows >= top) & (rows <= top + _DORSAL_UM / px_um)]     # where the medial cortex lies
    if len(rows) < _MIN_ROWS_UM / px_um:
        logger.warning("no interhemispheric axis: %d usable rows", len(rows))
        return out
    tol = _FIT_TOL_UM / px_um
    ys = np.arange(height)
    cortex = ndimage.binary_dilation(cortical_mask(labels), iterations=2)
    max_gap = int(round(max_gap_um / px_um))
    fit, fitted = _robust_curve(rows, mid[rows], tol, max_degree=1), rows    # straight: locates the cortex only
    for _ in range(3):          # then refit as a curve within the cortex
        if fit is None:
            logger.warning("no interhemispheric axis: the fit is not consistent")
            return out
        xs = _axis_columns(fit, fitted.min(), fitted.max(), ys, width)
        first, last = _cortical_extent(cortex[ys, xs], max_gap)
        if first is None:
            return out
        inside = np.flatnonzero(np.isfinite(mid))
        inside = inside[(inside >= first) & (inside <= last)]
        if len(inside) < _MIN_ROWS_UM / px_um:
            logger.warning("no interhemispheric axis: %d usable rows in the cortex", len(inside))
            return out
        fit, fitted = _robust_curve(inside, mid[inside], tol), inside
    if fit is None:
        logger.warning("no interhemispheric axis: the fit is not consistent")
        return out
    xs = _axis_columns(fit, fitted.min(), fitted.max(), ys, width)
    first, last = _cortical_extent(cortex[ys, xs], max_gap)
    if first is None:
        return out
    span = np.arange(first, last + 1)
    have = span[np.isfinite(mid[span])]
    near = np.abs(xs[have] - mid[have]) <= tol + 0.5
    if len(have) < _MIN_ROWS_UM / px_um or near.mean() < _MIN_INLIERS:
        logger.warning("no interhemispheric axis: only %.0f%% of the rows agree",
                       100 * near.mean() if len(have) else 0.0)
        return out
    wide = _mirror_agreement(labels, span, xs, wide_reach)
    if wide < _MIN_WIDE:
        logger.warning("no interhemispheric axis: the labels mirror only %.0f%% over %.0f um",
                       100 * wide, wide_um)
        return out
    out[span, xs[span]] = True
    return out


def _fissure_walls(tissue: np.ndarray, labels: np.ndarray, mid: np.ndarray,
                   px_um: float) -> np.ndarray:
    """Tissue contour that lines an open fissure: edge pixels near the midline that face
    cortical atlas territory without tissue (the gap between the hemispheres) and have a
    partner at the mirrored position across the midline (a tear or cut edge has none)."""
    gap = cortical_mask(labels) & ~tissue
    near = ndimage.distance_transform_edt(~mid) * px_um <= _WALL_REACH_UM
    walls = _edge(tissue) & ndimage.binary_dilation(gap, iterations=2) & near
    mid_rows, mid_cols = np.nonzero(mid)
    if not walls.any() or not len(mid_rows):
        return walls
    order = np.argsort(mid_rows)
    axis = np.interp(np.arange(mid.shape[0]), mid_rows[order], mid_cols[order])
    partner = ndimage.binary_dilation(walls, structure=np.ones((1, 2 * _MIRROR_PX + 1), bool))
    wr, wc = np.nonzero(walls)
    mirror = np.clip(np.rint(2 * axis[wr] - wc).astype(int), 0, mid.shape[1] - 1)
    keep = partner[wr, mirror]
    out = np.zeros_like(walls)
    out[wr[keep], wc[keep]] = True
    return out


def pial_surface_with_mode(tissue: np.ndarray, labels: np.ndarray, px_um: float, tol_um: float,
                           interhemispheric: bool = True) -> tuple[np.ndarray, str]:
    """Tissue contour pixels that coincide (within tol_um) with the atlas brain surface,
    plus (interhemispheric) the medial wall: the midline through the cortex and the walls
    of an open fissure. Cut edges, tears, ventricular holes and ventral truncation are
    tissue contours far from the atlas surface and drop out. Also returns the mode actually
    used: "interhemispheric", or "outer" (asked for the outer pia, or no midline was found)."""
    atlas_edge = _edge(labels > 0)
    near = ndimage.distance_transform_edt(~atlas_edge) * px_um <= tol_um
    pia = _edge(tissue) & near
    if not pia.any():
        raise ValueError("no pial surface")
    if interhemispheric:
        mid = interhemispheric_midline(tissue, labels, px_um)
        if mid.any():
            pia = pia | (mid & ndimage.binary_dilation(tissue, iterations=2)) \
                | _fissure_walls(tissue, labels, mid, px_um)
            return pia, "interhemispheric"
    return pia, "outer"


def pial_surface(tissue: np.ndarray, labels: np.ndarray, px_um: float, tol_um: float,
                 interhemispheric: bool = True) -> np.ndarray:
    """Pial-surface mask; see pial_surface_with_mode."""
    return pial_surface_with_mode(tissue, labels, px_um, tol_um, interhemispheric)[0]


def pia_distance_um(tissue: np.ndarray, labels: np.ndarray, px_um: float,
                    tol_um: float, interhemispheric: bool = True) -> np.ndarray:
    """Distance (um, float32) from every pixel to the nearest pial-surface pixel."""
    return pia_distance_and_mode(tissue, labels, px_um, tol_um, interhemispheric)[0]


def pia_distance_and_mode(tissue: np.ndarray, labels: np.ndarray, px_um: float, tol_um: float,
                          interhemispheric: bool = True) -> tuple[np.ndarray, str]:
    """pia_distance_um plus the pia mode that produced it."""
    pia, mode = pial_surface_with_mode(tissue, labels, px_um, tol_um, interhemispheric)
    return (ndimage.distance_transform_edt(~pia) * px_um).astype(np.float32), mode

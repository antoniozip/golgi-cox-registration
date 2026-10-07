#!/usr/bin/env python3
"""Slice/tissue contour detection for Golgi-Cox histology scans (v3).

Redesign after visual QA of v2: the scan background around the section is
BRIGHT mountant plus saturated hair/edge bands, and the scanner produces
large BLACKOUT (zero-value) dropout fields at tile edges and frame corners.
v2's ">0 + morphology" mask therefore swallowed ~20% of featureless bright
margin, while real tissue beyond thin dropout gaps was left out.

v3 principle: classification by TWO adaptive brightness cuts, geometry does
the rest.

  C1  Mid-gray tissue class = low_cut <= img < bright_cut.
      bright_cut : deepest valley between the tissue mode and the bright
                   margin/saturation peaks (excludes mountant margin).
      low_cut    : valley between the near-black dropout spike and the tissue
                   mode (excludes TOTAL-BLACK scanner dropout).
      Visual QA (user feedback, s000): the section is surrounded by an
      exterior total-black ring between the bright margin and the true
      tissue edge; including black in the tissue class made the mask follow
      the WHITE background contour instead of the real slice edge. Black
      regions are therefore tissue only when ENCLOSED by tissue (C4).
  C1b Speckled bright rim: the brightened section-edge band (between
      bright_cut and the saturation peak) is annexed where neuron speckle
      shows through; featureless saturated margin stays excluded.
  C2  Component policy: keep the main object; keep frame-touching components
      only if they contain real signal (nonzero fraction >= 0.3) and are big
      enough (clipped tissue pieces); everything else - pure-blackout corner
      fields, dust in the margin - is dropped.
  C3  Closing applied to the union first (re-bridges sections split by
      saturated midline vessels); per-component closing afterwards smooths
      each part independently.  Closing can only bridge between mid-gray
      class pixels, never annex the black ring or white margin.
  C4  Holes: everything enclosed after the above is tissue (vessels appear
      as bright holes; interior black tears are enclosed by tissue and
      refilled).  Exterior black stays out.

Outputs (masks_v2/): <slice>_mask.tif (uint8 0/255), <slice>_contour.json,
<slice>_detect_qa.png, detection_summary.json.

CLI:
  python slice_detection.py            # all slices in slices/ and slices/*/
  python slice_detection.py s000 ...   # only slices whose stem contains arg
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
import cv2
from scipy import ndimage
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from skimage import morphology
from skimage import measure

ROOT = Path(__file__).resolve().parent
SLICES_DIR = ROOT / "slices"
OUT_DIR = ROOT / "masks_v2"
QA_DIR = OUT_DIR / "qa"

# ----------------------------- parameters ---------------------------------
P = dict(
    method="concentric",        # concentric | classes (v3, kept for comparison)
    concentric_sigma_px=1.0,    # smoothing before the black/white ring flood
    concentric_seam_px=3,       # closes black/white tile seams in that flood
    # gray margin: homogeneous light-gray non-tissue next to the black frame
    # (e.g. 3_MIA_vetrino3_s003 dorsal margin at ~24.9k, below the white cut)
    gray_flat_sigma_px=2.0,     # local-std window of the flatness test
    gray_flat_frac=0.06,        # flat pixel: local std < this * tissue mode
    gray_light_frac=0.5,        # light: above mode + this * (white peak - mode)
    gray_frame_reach_px=12,     # a gray region must start this close to the
                                # black frame: the black->bright step and the
                                # scanner edge line leave a ~3.5 sigma non-flat
                                # halo between them
    spur_open_px=10,            # thin attachments: what an opening of this
                                # radius removes (< ~20 px = 135 um wide) ...
    spur_reach_px=25,           # ... and that reaches farther than this from
                                # the opened section (dark coverslip-edge bars,
                                # fibers, bubble rims glued to the section)
    gray_region_flat_frac=0.042,  # region median local std / tissue mode:
                                # gray margins and bubbles 0.029-0.035, pale
                                # layer-I tissue near the frame 0.047-0.065
    # C1 cuts
    hist_bins=512,
    hist_top_pct=99.5,          # histogram range top percentile of nonzero
    bright_peak_min_frac=0.15,  # bright peak must be >= 15% of tissue-mode height
    valley_fallback_factor=1.8, # bright_cut = tissue_mode * this if no valley found
    low_cut_search_frac=0.6,    # low-cut valley searched below this * tissue_mode
    low_cut_fallback_frac=0.03, # low_cut = tissue_mode * this if no valley
    # C1b speckled bright-rim annexation
    dark_speckle_frac=0.35,     # 'dark' = below this fraction of the tissue mode
    speckle_sigma_px=6,         # speckle-density smoothing (~38 um)
    speckle_thr=0.03,           # min dark-pixel density for bright-band annexation
    sat_window=0.94,            # annex window top = this * saturation peak center
    # C2 component policy
    min_fragment_frac=0.01,     # detached signal components >= 1% of main are kept
    min_final_fragment_frac=0.05,  # after morphology: smaller detached pieces
                                # are neighbouring sections cut into the image
                                # margin or scratch lines (1-3 % of main on the
                                # MIA/Sham batch); severed hemispheres ~50-100 %
    frame_nonzero_frac=0.30,    # frame-touching comps need this nonzero fraction
    # C3 morphology
    close_union_px=30,          # union closing: bridges vessel-split hemispheres,
                                # smooths blackout steps (~190 um)
    open_px=6,                  # opening: dust specks
    close_polish_px=12,         # per-component polish closing
    frame_clear_px=2,           # scanner edge-artifact lines
)


# ------------------------------ helpers -----------------------------------
def find_bright_cut(img):
    """Adaptive brightness thresholds separating tissue from black and white
    non-tissue.

    The nonzero histogram is multi-modal: a near-black dropout spike (~0-400,
    the scanner-black ring/tears), the tissue mode (~12.6k), a brightened
    section-edge band (~24.7k, still carries neurons), and the saturated
    featureless mountant margin (~26.6k).

    Returns (bright_cut, sat_center, tissue_mode, low_cut):
      bright_cut : deepest smoothed-histogram valley between the tissue mode
                   and the strongest bright peak - tissue class upper bound;
      sat_center : center of the strongest high peak (saturated margin), used
                   to bound the speckled bright-rim annexation; None if no
                   bright peak exists;
      low_cut    : valley between the near-black spike and the tissue mode -
                   tissue class lower bound (total black is NOT tissue).
    """
    nz = img[img > 0]
    if nz.size == 0:
        return np.inf, None, 0.0, 0.0
    top = np.percentile(nz, P["hist_top_pct"])
    hist, edges = np.histogram(nz, bins=P["hist_bins"], range=(0, top))
    k = np.array([1.0, 2, 3, 2, 1])
    k /= k.sum()
    sm = np.convolve(hist, k, mode="same")
    centers = 0.5 * (edges[:-1] + edges[1:])

    t_mode = int(np.argmax(sm))
    # the saturation peak can outweigh the tissue mode -> restrict the
    # tissue-mode search to the low-intensity mass (below the 60th pct of
    # nonzero values, which always lies inside the tissue mode for these
    # scans)
    p60 = float(np.percentile(nz, 60))
    low_sel = centers <= p60
    if low_sel.any():
        t_mode = int(np.argmax(np.where(low_sel, sm, -1.0)))
    # strong local maxima above the tissue mode
    height_min = P["bright_peak_min_frac"] * sm[t_mode]
    peaks = [j for j in range(1, len(sm) - 1)
             if sm[j] >= sm[j - 1] and sm[j] >= sm[j + 1]
             and centers[j] > centers[t_mode] + 0.25 * centers[t_mode]
             and sm[j] >= height_min]
    sat_center = None
    if peaks:
        j_bright = max(peaks, key=lambda j: sm[j])
        sat_center = float(centers[j_bright])
        lo, hi = sorted((t_mode, j_bright))
        seg = sm[lo + 2:hi - 1] if hi - lo > 5 else sm[lo:hi + 1]
        j_valley = lo + 2 + int(np.argmin(seg)) if hi - lo > 5 else lo + int(np.argmin(seg))
        cut = float(centers[j_valley])
        method = "valley"
    else:
        cut = float(centers[t_mode] * P["valley_fallback_factor"])
        method = "fallback_mode_mult"

    # low cut: valley between the near-black spike and the tissue mode.
    # Search below 0.6 * tissue_mode so the main tissue->bright valley (if
    # the bright peak is weak) cannot be mistaken for the black valley.
    hi_j = max(4, int(P["low_cut_search_frac"] * t_mode))
    if hi_j > 4:
        j_low = 3 + int(np.argmin(sm[3:hi_j]))
        if sm[j_low] <= 0.5 * sm[t_mode]:
            low_cut = float(centers[j_low])
        else:
            low_cut = float(centers[t_mode] * P["low_cut_fallback_frac"])
    else:
        low_cut = float(centers[t_mode] * P["low_cut_fallback_frac"])
    return cut, sat_center, float(centers[t_mode]), low_cut


def _longest_true_run(v):
    best = cur = 0
    for x in v:
        cur = cur + 1 if x else 0
        best = max(best, cur)
    return best


def clipped_sides(m, img, t_mode, sat_lo, band_px=6, min_span_frac=0.05,
                  mid_frac_min=0.20):
    """Which frame sides does the tissue genuinely run into?

    A side counts as clipped only when the mask is present within `band_px`
    of that side over a long contiguous span AND the contact carries real
    tissue signal: >= mid_frac_min of the contact pixels below the saturation
    boundary (mid-intensity tissue, blackout, or the speckled bright rim -
    everything except the featureless saturated margin).
    """
    H, W = m.shape
    spans = {}
    bands_m = {"top": m[:band_px], "bottom": m[-band_px:],
               "left": m[:, :band_px], "right": m[:, -band_px:]}
    if img is None:
        bands_img = {s: None for s in bands_m}
    else:
        bands_img = {"top": img[:band_px], "bottom": img[-band_px:],
                     "left": img[:, :band_px], "right": img[:, -band_px:]}
    for side, band_m in bands_m.items():
        axis_len = W if side in ("top", "bottom") else H
        cols = band_m.any(axis=0 if side in ("top", "bottom") else 1)
        span = _longest_true_run(cols)
        if span / axis_len < min_span_frac:
            spans[side] = False
            continue
        band_img = bands_img[side]
        if band_img is None or not band_m.any():
            spans[side] = band_m.any()
            continue
        vals = band_img[band_m]
        if sat_lo is not None:
            good = float((vals < sat_lo).mean())
        else:
            good = float((vals >= 0.5 * t_mode).mean())
        spans[side] = good >= mid_frac_min
    return spans


def side_margins(m):
    """Distance in px from the mask bounding box to each frame side."""
    rows = np.where(m.any(axis=1))[0]
    cols = np.where(m.any(axis=0))[0]
    if rows.size == 0:
        return dict(top=-1, bottom=-1, left=-1, right=-1)
    H, W = m.shape
    return dict(top=int(rows[0]), bottom=int(H - 1 - rows[-1]),
                left=int(cols[0]), right=int(W - 1 - cols[-1]))


def ellipse_area_px(m):
    """Full-ellipse area fitted to the outer contour (for clipped sections
    where the measured area is only a lower bound).  None if unstable."""
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                             cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    if len(c) < 20:
        return None
    try:
        (_cx, _cy), (d1, d2), _ang = cv2.fitEllipse(c)
        area = float(np.pi * d1 * d2 / 4.0)
    except cv2.error:
        return None
    measured = float(m.sum())
    # a fit wildly LARGER than measured means the section is not clipped and
    # the ellipse is meaningless; keep only plausible completions
    if area < measured or area > 3.0 * measured:
        return None
    return area


def select_components(m, nonzero_img=None):
    """C2: main object + policy-filtered secondary components.

    Keeps the main object, plus:
      - non-frame components >= min_fragment_frac of main (severed tissue),
      - frame-touching components with enough real signal (nonzero fraction
        >= frame_nonzero_frac) and >= min_fragment_frac of main (clipped
        tissue pieces); pure-blackout corner fields and margin dust drop.
    Returns (mask, dropped_mask, kept_sizes).
    """
    lab, n = ndimage.label(m)
    if n <= 1:
        return m, np.zeros_like(m), []
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    main = int(np.argmax(sizes))
    frame_ids = np.unique(np.concatenate(
        [lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    frame_ids = set(frame_ids[frame_ids > 0])

    # sanity: the main component must be real tissue, not a blackout field
    if nonzero_img is not None:
        main_nz = float((nonzero_img[lab == main]).mean())
        if main_nz < 0.3:
            order = np.argsort(sizes)[::-1]
            for cand in order[1:]:
                if sizes[cand] == 0:
                    break
                if float((nonzero_img[lab == cand]).mean()) >= 0.3:
                    main = int(cand)
                    break

    kept, dropped = [main], []
    for i in range(1, len(sizes)):
        if i == main or sizes[i] == 0:
            continue
        comp_frame = i in frame_ids
        big_enough = sizes[i] >= P["min_fragment_frac"] * sizes[main]
        if comp_frame:
            nz_frac = 1.0 if nonzero_img is None else float(
                (nonzero_img[lab == i]).mean())
            if big_enough and nz_frac >= P["frame_nonzero_frac"]:
                kept.append(i)
            else:
                dropped.append(i)
        elif big_enough:
            kept.append(i)
        else:
            dropped.append(i)
    out = np.isin(lab, kept)
    dropped_m = np.isin(lab, dropped) if dropped else np.zeros_like(m)
    return out, dropped_m, [int(sizes[i]) for i in kept[1:]]


def drop_thin_frame_components(m, img, sat_lo, max_thick_px=8):
    """Remove frame-touching components thinner than max_thick_px (scanner
    edge lines / thin bright bands that closing may have re-attached).
    Genuinely clipped tissue is always much thicker than this."""
    lab, n = ndimage.label(m)
    if n <= 1:
        return m
    frame_ids = set(np.unique(np.concatenate(
        [lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist()) - {0}
    if not frame_ids:
        return m
    drop = np.zeros_like(m)
    for i in frame_ids:
        comp = lab == i
        dist = ndimage.distance_transform_edt(comp)
        if dist.max() < max_thick_px:
            drop |= comp
    return m & ~drop


def close_union_sub_dropped(m, dropped_m, radius):
    """Close the union, then remove dropped dropout fields again so closing
    cannot annex unknown-blackout regions in frame concavities."""
    if radius <= 0:
        return m & ~dropped_m
    se = morphology.disk(radius)
    closed = morphology.binary_closing(m, se)
    return closed & ~dropped_m


def per_component_close(m, radius):
    """Close each component in isolation: smooths its own concavities and
    blackout steps without bridging across gaps to anything else."""
    lab, n = ndimage.label(m)
    if n <= 1 or radius <= 0:
        return m
    se = morphology.disk(radius)
    out = np.zeros_like(m)
    for i in range(1, n + 1):
        comp = lab == i
        if comp.sum() >= 200:
            out |= morphology.binary_closing(comp, se)
        else:
            out |= comp
    return out


def fill_all_holes(m):
    """C4: everything enclosed is tissue (vessels are bright holes; tears
    are scanner-zero and already inside the class)."""
    return ndimage.binary_fill_holes(m)


def drop_small_fragments(m, frac):
    """Keep the main component and detached components >= frac of it.
    Returns (mask, dropped component sizes)."""
    lab, n = ndimage.label(m)
    if n <= 1:
        return m, []
    sizes = np.bincount(lab.ravel())
    sizes[0] = 0
    keep = sizes >= frac * sizes.max()
    keep[0] = False
    dropped = sorted(int(v) for v in sizes[1:][~keep[1:]])
    return keep[lab], dropped


def clear_frame_border(m, px):
    m = m.copy()
    m[:px, :] = False
    m[-px:, :] = False
    m[:, :px] = False
    m[:, -px:] = False
    return m


# ------------------------------ driver ------------------------------------
def detect_slice(img):
    """Tissue mask + diagnostics, by P['method']: 'concentric' (default) or
    'classes' (the brightness-class detector v3)."""
    if P["method"] == "concentric":
        return detect_slice_concentric(img)
    return detect_slice_classes(img)


def _local_std(img, sigma):
    mu = ndimage.gaussian_filter(img, sigma)
    return np.sqrt(np.maximum(ndimage.gaussian_filter(img * img, sigma)
                              - mu * mu, 0.0))


def gray_margin(img, sm, t_mode, ref, black, white):
    """Homogeneous light-gray margin: flat regions right inside the black
    frame whose shade is below the white cut (a dimmer mountant layer,
    bubbles). A region counts when it starts within gray_frame_reach_px
    of the border-connected black frame and is flat as a whole (median
    local std); pale layer-I tissue is lighter-textured and lies behind
    the white margin, and a section running into the image edge is not
    seeded (the image border is not frame)."""
    sd = _local_std(img, P["gray_flat_sigma_px"]) / t_mode
    cand = ((sm >= t_mode + P["gray_light_frac"] * (ref - t_mode)) &
            (sd < P["gray_flat_frac"]) & ~white)
    # bridge the speck holes of a margin region
    cand = morphology.binary_closing(
        cand, morphology.disk(P["concentric_seam_px"])) & ~white & ~black
    lb, _ = ndimage.label(black)
    edge = np.unique(np.concatenate([lb[0], lb[-1], lb[:, 0], lb[:, -1]]))
    frame = np.isin(lb, edge[edge > 0])
    near = ndimage.binary_dilation(frame,
                                   iterations=P["gray_frame_reach_px"])
    lc, _ = ndimage.label(cand)
    keep = np.unique(lc[near & (lc > 0)])
    keep = keep[keep > 0]
    if keep.size:
        med = np.asarray(ndimage.median(sd, lc, keep))
        keep = keep[med < P["gray_region_flat_frac"]]
    return np.isin(lc, keep)


def drop_spurs(m):
    """Remove thin structures attached to the section: dark line artifacts
    in the margin (coverslip edges, fibers, bubble rims - not black, white
    or flat gray, so the concentric rule keeps them; 14-16 px wide bars on
    Sham V7 s000/s005). Parts an opening removes are put back when they lie
    within spur_reach_px of the opened section (ordinary edge detail), and
    dropped when they reach farther (spurs, bars)."""
    body = morphology.binary_opening(m, morphology.disk(P["spur_open_px"]))
    if not body.any():
        return m, 0
    thin = m & ~body
    reach = ndimage.distance_transform_edt(~body)
    lab, n = ndimage.label(thin)
    if n == 0:
        return m, 0
    far = np.asarray(ndimage.maximum(reach, lab, np.arange(1, n + 1)))
    spur = np.isin(lab, 1 + np.flatnonzero(far > P["spur_reach_px"]))
    return m & ~spur, int(spur.sum())


def detect_slice_concentric(img):
    """Concentric rule (user's description of the scans): from the image
    periphery toward the centre one first leaves the TOTAL BLACK (scanner
    frame/dropout), then the TOTAL WHITE (saturated mountant margin) or a
    homogeneous LIGHT GRAY margin; the tissue starts there. So everything
    connected to the image border through black, white or gray-margin
    pixels is outside, the rest is the section (including faint tissue,
    which the class detector cut out).

    black : below low_cut (valley between the dropout spike and tissue);
    white : >= bright_cut (valley between the tissue mode and the bright
            background peaks; the margin tiles differ in brightness).
            A light Gaussian keeps pixel noise from punching through.
    gray  : see gray_margin - flat light regions below the white cut.
    """
    img = img.astype(np.float32)
    cut, sat_center, t_mode, low_cut = find_bright_cut(img)
    sat_lo = P["sat_window"] * sat_center if sat_center is not None else None
    # 'total white' = above the tissue/background valley: the margin is
    # scanned in tiles of different brightness, so a threshold near the
    # brightest tile's saturation peak left dimmer tiles inside the mask
    white_thr = cut
    sm = ndimage.gaussian_filter(img, P["concentric_sigma_px"])
    black, white = sm < low_cut, sm >= white_thr
    gray = gray_margin(img, sm, t_mode,
                       sat_center if sat_center is not None else cut,
                       black, white)
    # black/white tile steps leave a 1-2 px band of tissue-like values that
    # would stop the flood where the margin is walled in by black frame
    # steps: bridge such seams within the outside class
    outside_cls = morphology.binary_closing(
        black | white | gray, morphology.disk(P["concentric_seam_px"]))
    lab, _ = ndimage.label(outside_cls)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0],
                                       lab[:, -1]]))
    m = ~np.isin(lab, border[border > 0])

    fpx = P["frame_clear_px"]
    m = clear_frame_border(m, fpx)
    m = morphology.binary_opening(m, morphology.disk(P["open_px"]))
    m, small_dropped = drop_small_fragments(m, P["min_final_fragment_frac"])
    m = per_component_close(m, P["close_polish_px"])   # narrow inlets
    m = fill_all_holes(m)
    m, spur_px = drop_spurs(m)
    diag_clipped = clipped_sides(m, img, t_mode, sat_lo)
    margins = side_margins(m)
    m = clear_frame_border(m, fpx)
    m, small2 = drop_small_fragments(m, P["min_final_fragment_frac"])
    lab2, n2 = ndimage.label(m)
    sizes = sorted((int(v) for v in np.bincount(lab2.ravel())[1:]),
                   reverse=True)
    diag = dict(
        method="concentric", bright_cut=cut, tissue_mode=t_mode,
        sat_center=sat_center, low_cut=low_cut, white_thr=white_thr,
        gray_margin_px=int(gray.sum()), spur_px=spur_px,
        annex_px=0, area_px=int(m.sum()),
        area_ellipse_px=ellipse_area_px(m),
        fragments_px=sizes[1:],
        small_fragments_dropped_px=small_dropped + small2,
        clipped_sides={k: bool(v) for k, v in diag_clipped.items()},
        margins_px=margins,
    )
    return m, diag


def detect_slice_classes(img):
    """Brightness-class detector (v3). Returns (mask, diagnostics dict)."""
    img = img.astype(np.float32)
    cut, sat_center, t_mode, low_cut = find_bright_cut(img)
    # C1: mid-gray tissue class - excludes the total-black ring/dropout
    # (below low_cut) and the bright mountant margin (above cut).
    cls = (img >= low_cut) & (img < cut)

    # C1b: annex the speckled bright rim (brightened section edge).  Bright
    # bands around the section are tissue only where neuron speckle shows
    # through; the featureless saturated margin stays excluded.
    annex_px = 0
    if sat_center is not None:
        dark = (img < P["dark_speckle_frac"] * t_mode).astype(np.float32)
        dark_frac = ndimage.gaussian_filter(dark, P["speckle_sigma_px"])
        sat_lo = P["sat_window"] * sat_center
        annex_band = (img >= cut) & (img < sat_lo) & (dark_frac > P["speckle_thr"])
        if annex_band.any():
            annex_px = int(annex_band.sum())
            cls = cls | annex_band
    else:
        sat_lo = None

    # scanner edge-artifact lines off before component analysis
    fpx = P["frame_clear_px"]
    cls[:fpx, :] = False
    cls[-fpx:, :] = False
    cls[:, :fpx] = False
    cls[:, -fpx:] = False

    nonzero_img = img > 0
    m, dropped_m, fragments = select_components(cls, nonzero_img)
    m = close_union_sub_dropped(m, dropped_m, P["close_union_px"])
    if sat_lo is not None:
        # cut closing bridges across the saturated margin: any mask pixel on
        # a saturated value can only be a bridge (interior saturated vessels
        # become holes and are refilled by fill_all_holes)
        m = m & (img < sat_lo)
    m = morphology.binary_opening(m, morphology.disk(P["open_px"]))
    m, _dropped2, fragments = select_components(m, nonzero_img)
    m = per_component_close(m, P["close_polish_px"])
    m = fill_all_holes(m)
    m = drop_thin_frame_components(m, img, sat_lo)
    m, small_dropped = drop_small_fragments(m, P["min_final_fragment_frac"])

    diag_clipped = clipped_sides(m, img, t_mode, sat_lo)
    margins = side_margins(m)
    m = clear_frame_border(m, P["frame_clear_px"])
    m, _d3, fragments = select_components(m, nonzero_img)

    diag = dict(
        bright_cut=cut, tissue_mode=t_mode, sat_center=sat_center,
        low_cut=low_cut, annex_px=annex_px,
        area_px=int(m.sum()),
        area_ellipse_px=ellipse_area_px(m),
        fragments_px=fragments,
        small_fragments_dropped_px=small_dropped,
        clipped_sides={k: bool(v) for k, v in diag_clipped.items()},
        margins_px=margins,
    )
    return m, diag


def save_outputs(name, img, m, diag):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)

    tifffile.imwrite(str(OUT_DIR / f"{name}_mask.tif"), m.astype(np.uint8) * 255)

    # contours as pixel polylines (0-based, closed lists of [x, y])
    cs = measure.find_contours(m.astype(float), 0.5)
    cs_sorted = sorted(cs, key=len, reverse=True)[:8]
    payload = []
    for c in cs_sorted:
        payload.append(np.column_stack([c[:, 1], c[:, 0]]).round(2).tolist())
    with open(OUT_DIR / f"{name}_contour.json", "w") as f:
        json.dump(dict(slice=name, n_contours=len(payload),
                       contours=payload), f)

    # QA figure
    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    vmax = float(np.percentile(img[img > 0], 99.5)) or 1.0
    axes[0].imshow(img, cmap="gray", vmax=vmax)
    axes[0].set_title(f"{name}: raw")
    axes[1].imshow(img, cmap="gray", vmax=vmax)
    axes[1].contour(m, levels=[0.5], colors="r", linewidths=0.8)
    axes[1].set_title(f"v3 mask (area {m.sum()/1e6:.2f} Mpx, "
                      f"cut {diag['bright_cut']/1e3:.1f}k, "
                      f"annex {diag['annex_px']/1e3:.0f}k, "
                      f"{len(diag.get('fragments_px', []))} fragments)")
    v1_path = ROOT / "masks" / f"{name}_mask.tif"
    if v1_path.exists():             # v1 masks exist for the first batch only
        old = tifffile.imread(str(v1_path)) > 0
        diff = np.zeros(m.shape + (3,), dtype=np.uint8)
        diff[m & ~old] = (0, 220, 0)     # new only: green
        diff[old & ~m] = (220, 0, 0)     # old only: red
        diff[old & m] = (90, 90, 90)
        axes[2].imshow(diff)
        green = int((m & ~old).sum()); red = int((old & ~m).sum())
        axes[2].set_title(f"vs v1 mask: +{green/1e3:.0f}k green (v3 only), "
                          f"{red/1e3:.0f}k red (v1 only)")
    else:
        axes[2].imshow(m, cmap="gray")
        axes[2].set_title("v3 mask (no v1 mask to compare)")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(QA_DIR / f"{name}_detect_qa.png", dpi=85)
    plt.close(fig)


def _process_path(p):
    img = tifffile.imread(str(p)).astype(np.float32)
    m, diag = detect_slice(img)
    save_outputs(p.stem, img, m, diag)
    return p.stem, diag


def main():
    args = [a for a in sys.argv[1:]]
    from pipeline_v4 import excluded   # config_v4 exclude_slices; lazy:
                                       # workers need no atlas-stack imports
    paths = sorted(list(SLICES_DIR.glob("*.tif")) +
                   list(SLICES_DIR.glob("*/*.tif")), key=lambda p: p.name)
    paths = [p for p in paths if not excluded(p.stem)]
    if args:
        paths = [p for p in paths if any(a in p.stem for a in args)]
    if not paths:
        print("no slices found")
        return 1
    # merge into the existing summary: a partial run must keep the other
    # slices' diagnostics (clipped sides, ellipse areas) that
    # pipeline_v4.apply_mask_source reads
    summary_p = OUT_DIR / "detection_summary.json"
    summary = json.load(open(summary_p)) if summary_p.exists() else {}
    # slices are independent: one process each (cv2 kept single-threaded)
    with ProcessPoolExecutor(min(len(paths), os.cpu_count() or 1),
                             initializer=cv2.setNumThreads,
                             initargs=(1,)) as ex:
        results = list(ex.map(_process_path, paths))
    for name, diag in results:
        summary[name] = diag
        cl = "".join(k[0].upper() for k, v in diag["clipped_sides"].items() if v) or "-"
        print(f"{name}: cut={diag['bright_cut']/1e3:.1f}k low={diag['low_cut']/1e3:.2f}k "
              f"sat={diag['sat_center'] and round(diag['sat_center']/1e3, 1)}k "
              f"annex={diag['annex_px']/1e3:.0f}k "
              f"area={diag['area_px']/1e6:.2f}Mpx ellipse={diag['area_ellipse_px'] and round(diag['area_ellipse_px']/1e6, 2)}M "
              f"clipped={cl} fragments={len(diag['fragments_px'])}")
    with open(summary_p, "w") as f:
        json.dump(dict(sorted(summary.items())), f, indent=2)
    print(f"\noutputs -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

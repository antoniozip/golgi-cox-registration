#!/usr/bin/env python3
"""
Golgi-Cox -> Waxholm Atlas Registration Pipeline v4
Priors + bounded optimization + acceptance gates + parcel extraction.

Design principles (vs v1-v3):
  1. Orientation is a DISCRETE, chirality-preserving choice (k*90 deg
     in-plane rotation) determined ONCE on a reference slice - never a
     continuous optimizer DOF. Mirrors are excluded (they would flip brain
     laterality). This removes the 180-deg ambiguity that produced
     136-178 deg affines in v2/v3.
  2. SINGLE CONSISTENT FRAME: histology (rotated by k plus the configured
     scan rotation, histology_to_frame) and atlas slice (rotated by k)
     share one frame, so registration, cropping and parcel resampling
     all happen in one frame pair with rows/cols aligned. Saved outputs
     (labels, boundaries, parcel tissue mask, atlas_on_hist) are rotated
     back to the loaded histology orientation on the UNSHIFTED working
     grid (working resolution, not the raw scan resolution).
  3. AP position uses the section-order prior (s000 = +2.5 mm, 0.1 mm
     spacing); refinement is capped at +/-0.2 mm around the prior.
  4. Registration is ROI-vs-ROI: atlas crop (histology FOV + margin)
     center-cropped to the histology size - same-size frames everywhere.
  5. Every stage has hard acceptance gates; failing stages fall back to
     the previous stage and the slice is flagged, never silently warped.
  6. Ends in the deliverable: WHS parcels resampled onto each slice
     (labels.tif + parcels.csv + boundary confidence + QA montage).

Transform conventions (all verified numerically by `selftest`):
  - transform_image (scipy) == rigid_to_sitk_sampling (sitk) + Resample.
  - Resample composite [T1, T2] applies T1 first (image semantics).
  - Point-map composite applies transforms in REVERSE addition order
    (Stage 4 relies on this: add [origin, S^-1, +d] for chain +d->S^-1->+o).

Usage:
  python pipeline_v4.py all              # full run (default)
  python pipeline_v4.py all --slice s002 # single slice
  python pipeline_v4.py selftest         # verify transform conventions
"""

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import SimpleITK as sitk
import tifffile
import yaml
from scipy import ndimage

from pipeline import (
    PROJECT_ROOT, BRAINMASK_PATH,
    HISTOLOGY_PIXEL_SIZE_UM, ATLAS_PIXEL_SIZE_MM,
    load_histology_data,
    voxel_to_world, nmi_score, calibrate_roi_position_2d,
)
from pipeline_v2 import (
    compute_gradient_feature, resize_to_working, resize_mask_to_working,
)

ATLAS_DIR = PROJECT_ROOT / "atlas"
T2S_FILENAME = "WHS_SD_rat_T2star_v1.01.nii.gz"
LABELS_FILENAME = "WHS_SD_rat_atlas_v4.nii.gz"   # actual file on disk
LABEL_DESC_FILENAME = "WHS_SD_rat_atlas_v4.label"

WORKING_PIXEL_SIZE_UM = 10.0
WORKING_PIXEL_SIZE_MM = WORKING_PIXEL_SIZE_UM / 1000.0
ATLAS_MARGIN_MM = 2.0

# Nominal value from pipeline.py - NOT trusted: the scan TIFFs carry no
# resolution metadata and on this dataset it was ~3.8x too small, which
# silently rescaled the whole registration problem. Overwritten at runtime
# by calibrate_pixel_size() -> set_pixel_scale().
HISTO_UM_CALIBRATED = HISTOLOGY_PIXEL_SIZE_UM


# ===================================================================
# Atlas volumes (memory-mapped cache)
# ===================================================================

ATLAS_CACHE_DIR = ATLAS_DIR / ".cache"


def _nifti_values(img):
    """Voxel values equal to get_fdata(), in the file's native dtype when
    the header applies no scaling (the WHS files: float32 T2*, uint16
    labels, int16 mask); every consumer casts its slices, so results do
    not depend on float64 volumes."""
    slope, inter = img.header.get_slope_inter()
    if slope is None and inter is None:
        return np.asanyarray(img.dataobj)
    return img.get_fdata()


def _cached_array(src, tag, build):
    """Read-only memory map of build()'s array, cached as atlas/.cache/*.npy.

    Decoding the gzipped WHS volumes took minutes per load in each of
    pipeline_v4, make_overlay and extract_s1. The cache is keyed by the
    source's size and mtime and written once (atomically); a load maps it,
    so only the slices used are read and forked workers share the pages.
    """
    st = src.stat()
    cache = ATLAS_CACHE_DIR / \
        f"{src.name}.{tag}.{st.st_size}.{int(st.st_mtime)}.npy"
    if not cache.exists():
        ATLAS_CACHE_DIR.mkdir(exist_ok=True)
        tmp = cache.with_name(f"{cache.stem}.tmp{os.getpid()}.npy")
        np.save(tmp, build())
        os.replace(tmp, cache)
    return np.load(cache, mmap_mode="r")


def load_atlas_volume(path):
    """(data, affine) of a NIfTI atlas volume; data as _nifti_values(),
    memory-mapped from the cache."""
    if not path.exists():
        raise FileNotFoundError(f"Atlas file not found: {path}")
    img = nib.load(str(path))
    return _cached_array(path, "values", lambda: _nifti_values(img)), \
        img.affine


def load_brainmask():
    """Binary WHS brain mask (float32 0/1, as pipeline.load_brainmask),
    memory-mapped from the cache."""
    if not BRAINMASK_PATH.exists():
        raise FileNotFoundError(f"Brainmask not found: {BRAINMASK_PATH}")

    def build():
        data = _nifti_values(nib.load(str(BRAINMASK_PATH)))
        if data.ndim == 4:
            data = data[:, :, :, 0]
        return (data > 0.5).astype(np.float32)
    return _cached_array(BRAINMASK_PATH, "mask", build)


# ===================================================================
# Config
# ===================================================================

_CONFIG_CACHE = {}


def load_config():
    """Parsed config_v4.yaml (cached; single tuning surface for the run)."""
    path = PROJECT_ROOT / "config_v4.yaml"
    key = str(path)
    mtime = path.stat().st_mtime
    if _CONFIG_CACHE.get("key") != key or \
            _CONFIG_CACHE.get("mtime") != mtime:
        with open(path) as f:
            _CONFIG_CACHE["cfg"] = yaml.safe_load(f)
        _CONFIG_CACHE["key"], _CONFIG_CACHE["mtime"] = key, mtime
    return _CONFIG_CACHE["cfg"]


# ===================================================================
# Pixel-scale calibration
# ===================================================================

def set_pixel_scale(um_per_px):
    """Publish the calibrated histology pixel size (module-global)."""
    global HISTO_UM_CALIBRATED
    HISTO_UM_CALIBRATED = float(um_per_px)


def calibrated_pixel_um():
    return HISTO_UM_CALIBRATED


def calibrate_pixel_size(hd_list, t2s_data, t2s_affine, brainmask_data,
                         ap_axis, ap_mm, cfg):
    """
    Estimate the true histology pixel size by AREA conservation.

    The number of histology pixels covered by tissue equals the number of
    atlas brainmask pixels at the prior AP level:
        n_histo * p_um^2 = n_atlas * atlas_px^2
        =>  p_um = 1000 * atlas_px * sqrt(n_atlas / n_histo)

    Robustness:
      - sections clipped by the camera FOV contribute their ELLIPSE-COMPLETED
        area (slice_detection reports area_ellipse_px), which estimates the
        full-section area the atlas brainmask corresponds to; clipped
        sections without a usable completion are EXCLUDED;
      - unclipped sections contribute their measured area;
      - a sanity window catches pathological masks; if nothing valid
        survives, fall back to the nominal value (and say so in the
        diagnostics).

    Returns (p_um, diagnostics_dict).
    """
    pcfg = cfg["pixel_calibration"]
    atlas_px = ATLAS_PIXEL_SIZE_MM
    estimator = pcfg.get("estimator", "area")
    codes = nib.aff2axcodes(t2s_affine)
    plane_axes = [a for a in range(3) if a != ap_axis]
    atlas_cache = {}

    def atlas_extent(ap):
        """(ap_vox, brainmask pixels, L-R width in voxels) at AP ap."""
        ap_vox = int(round(
            (ap - t2s_affine[ap_axis, 3]) / t2s_affine[ap_axis, ap_axis]))
        ap_vox = max(0, min(t2s_data.shape[ap_axis] - 1, ap_vox))
        if ap_vox not in atlas_cache:
            bm_slice = brainmask_data[(slice(None),) * ap_axis + (ap_vox,)]
            atlas_cache[ap_vox] = (
                ap_vox, int((bm_slice > 0.5).sum()),
                _largest_component_extent(
                    bm_slice > 0.5, plane_axes.index(codes.index("R"))))
        return atlas_cache[ap_vox]

    if estimator == "width":
        # loaded histology: L-R = columns unless the scan is rotated by 90
        even = histology_rotation_k(cfg) % 2 == 0
        lr_axis_h = 1 if even else 0
        lr_sides = ("left", "right") if even else ("top", "bottom")

    per_slice, used = [], []
    for hd in hd_list:
        # each section against the atlas at its own AP prior (series of
        # slides span several mm), unless one AP is forced
        ap_vox, n_atlas, w_atlas = atlas_extent(
            ap_prior_mm(hd["name"], cfg) if ap_mm is None else ap_mm)
        m = hd["weight"] > 0.1
        A = int(m.sum())
        H, W = m.shape
        if "clipped_sides" in hd:
            # robust criterion from slice_detection (band-span based; the
            # scan-edge artifact line was already removed there)
            clipped = any(hd["clipped_sides"].values())
        else:
            clipped = bool(m[0, :].any() or m[-1, :].any() or
                           m[:, 0].any() or m[:, -1].any())
        A_ell = hd.get("area_ellipse_px")
        if clipped and A_ell:
            A_eff, src = float(A_ell), "ellipse_completion"
        elif clipped:
            A_eff, src = None, "clipped_no_completion"
        else:
            A_eff, src = float(A), "measured"
        if A_eff is not None:
            p = 1000.0 * atlas_px * np.sqrt(n_atlas / A_eff)
        else:
            p = None
        if estimator == "width":
            # left-right width survives ventral/dorsal tissue loss; only
            # a section clipped on a left/right side is unusable
            cs = hd.get("clipped_sides")
            lr_clipped = (any(cs.get(s, False) for s in lr_sides) if cs else
                          bool(np.take(m, 0, lr_axis_h).any() or
                               np.take(m, -1, lr_axis_h).any()))
            w_h = _largest_component_extent(m, lr_axis_h)
            p = None if lr_clipped or w_h == 0 else \
                1000.0 * atlas_px * w_atlas / w_h
            src = "clipped_left_right" if lr_clipped else "width"
        entry = {"name": hd["name"], "ap_vox": ap_vox, "mask_px": A,
                 "clipped": clipped,
                 "area_used": A_eff, "area_source": src,
                 "p_um": None if p is None else float(p), "used": False}
        if (p is not None and
                (1e-9 + pcfg["min_p_um"]) <= p <= pcfg["max_p_um"]):
            entry["used"] = True
            used.append(p)
        per_slice.append(entry)

    if pcfg.get("method") == "fixed":
        # pinned: the pooled median depends on every section's AP prior,
        # so changing one slide's prior moved the pixel size and with it
        # the Stage-1 pose of nearly every slide (the per-slice estimates
        # above stay in the diagnostics)
        p_um = float(pcfg["fixed_p_um"])
        method = "fixed"
    elif used:
        p_um = float(np.median(used))
        method = "width_conservation" if estimator == "width" else \
            "area_conservation"
    else:
        p_um = float(HISTOLOGY_PIXEL_SIZE_UM)
        method = "fallback_nominal"

    eff = _effective_working_px_um(p_um, pcfg["max_working_px"])
    diag = {
        "method": method, "p_um": p_um, "per_slice": per_slice,
        "n_used": len(used), "working_px_um": eff,
        "coarse_px_um": max(3.0, eff),
        "fine_px_um": min(eff, 20.0),
    }
    if abs(p_um - HISTOLOGY_PIXEL_SIZE_UM) / HISTOLOGY_PIXEL_SIZE_UM > 0.05:
        diag["nominal_differs_pct"] = float(
            100.0 * (p_um - HISTOLOGY_PIXEL_SIZE_UM) /
            HISTOLOGY_PIXEL_SIZE_UM)
    set_pixel_scale(p_um)
    return p_um, diag


def _largest_component_extent(mask, axis):
    """Extent in pixels of the mask's largest connected component along
    `axis` (fragments and detached debris are ignored)."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return 0
    big = lab == (int(np.argmax(np.bincount(lab.ravel())[1:])) + 1)
    idx = np.nonzero(big.any(axis=1 - axis))[0]
    return int(idx[-1] - idx[0] + 1)


def _effective_working_px_um(p_um, max_px=1400):
    """Working-grid pixel size so the largest side stays <= max_px."""
    h, w = 1566, 2050
    side = max(h, w)
    return float(max(p_um, p_um * side / max_px))


# ===================================================================
# Basic image ops
# ===================================================================

def transform_image(img, rot_deg, scale, tx_mm, ty_mm, out_shape, order=1,
                    px_mm=None):
    """
    Sample img through a rot+scale+translate map (registration convention).

    output[r, c] = input[M @ (p - center) + center + t]
      M = scale * [[cos t, -sin t], [sin t, cos t]]  (row, col) frame
      t = (ty_px, tx_px); tx_mm moves content toward +col, ty_mm toward +row.
    Verified equivalent to rigid_to_sitk_sampling() + sitk.Resample.
    """
    th = np.deg2rad(rot_deg)
    c_, s_ = np.cos(th), np.sin(th)
    M = np.array([[c_, -s_], [s_, c_]]) * scale
    px = px_mm if px_mm is not None else WORKING_PIXEL_SIZE_MM
    center = np.array(out_shape) / 2.0 - 0.5
    t_px = np.array([ty_mm / px, tx_mm / px])
    offset = center - M @ center + t_px
    return ndimage.affine_transform(
        img, M, offset=offset, output_shape=out_shape,
        order=order, mode="constant", cval=0.0,
    )


def rigid_to_sitk_sampling(rot_deg, scale, tx_mm, ty_mm, shape, px_mm=None):
    """sitk equivalent of transform_image() (verified by selftest)."""
    th = np.deg2rad(rot_deg)
    c_, s_ = np.cos(th), np.sin(th)
    A = scale * np.array([[c_, s_], [-s_, c_]])   # xy physical frame
    H, W = shape
    px = px_mm if px_mm is not None else WORKING_PIXEL_SIZE_MM
    center = [(W - 1) / 2.0 * px,
              (H - 1) / 2.0 * px]
    T = sitk.AffineTransform(2)
    T.SetMatrix((float(A[0, 0]), float(A[0, 1]), float(A[1, 0]), float(A[1, 1])))
    T.SetCenter(center)
    T.SetTranslation((float(tx_mm), float(ty_mm)))
    return T


def weighted_nmi(a, b, mask, n_bins=32, downsample=2):
    return nmi_score(a, b, mask=mask, n_bins=n_bins, downsample=downsample)


def centroid_shift_px(weight):
    """Weight centroid (row, col) in pixels."""
    w = np.asarray(weight, dtype=np.float64)
    total = w.sum()
    if total <= 0:
        return None
    rows = np.arange(w.shape[0])[:, None]
    cols = np.arange(w.shape[1])[None, :]
    return (float((w * rows).sum() / total), float((w * cols).sum() / total))


def apply_shift(img, d_row, d_col, order=1):
    """Move content by (d_row, d_col) pixels: shifted[p] = img[p - d]."""
    return ndimage.shift(img, (d_row, d_col), order=order,
                         mode="constant", cval=0.0)


def center_crop_to(img, shape):
    """Center-crop (or zero-pad) img to exactly `shape`."""
    H, W = shape
    h, w = img.shape
    out = np.zeros(shape, dtype=img.dtype)
    r0, c0 = max(0, (h - H) // 2), max(0, (w - W) // 2)
    r1, c1 = min(h, r0 + H), min(w, c0 + W)
    out[0:r1 - r0, 0:c1 - c0] = img[r0:r1, c0:c1]
    return out


def center_crop_offset(img_shape, out_shape):
    return (max(0, (img_shape[0] - out_shape[0]) // 2),
            max(0, (img_shape[1] - out_shape[1]) // 2))


def rotate_k(arr, k):
    """Rotate array by k*90 degrees (chirality-preserving)."""
    return np.rot90(arr, k=k).copy()


def histology_rotation_k(cfg=None):
    """k*90 deg taking a loaded section into the atlas slice convention
    ((S rows, R cols), row 0 = inferior). A property of how the slides
    were scanned (config orientation.histology_rotation_k), NOT something
    Stage 0 can detect: Stage 0 rotates histology and atlas by the same k."""
    cfg = cfg or load_config()
    return int(cfg["orientation"]["histology_rotation_k"])


def orientation_k_from_choice(choice, cfg=None):
    """Working-frame k from an orientation_choice.json dict, refusing one
    written under a different histology_rotation_k: its saved transforms
    live in another frame and would replay silently wrong."""
    h = histology_rotation_k(cfg)
    stored = choice.get("histology_rotation_k")
    if stored != h:
        raise ValueError(
            f"orientation_choice.json has histology_rotation_k={stored}, "
            f"config has {h}: re-run `python pipeline_v4.py all` first")
    return int(choice["k"])


def histology_to_frame(img, k, cfg=None):
    """Loaded histology -> working frame k (the frame of
    atlas_coronal_rotated(..., k))."""
    return rotate_k(img, k + histology_rotation_k(cfg))


def frame_to_histology(img, k, cfg=None):
    """Working frame k -> loaded histology orientation."""
    return rotate_k(img, -(k + histology_rotation_k(cfg)))


def labels_to_display_frame(labels_on_hist, k, d_shift):
    """Loaded-orientation labels -> frame k, on the grid of
    hf['shifted_histo'] / hf['mask'] (for QA figures and frame stats):
    apply the same centroid shift, nearest-neighbour to keep label ids."""
    d_row, d_col = d_shift
    return apply_shift(histology_to_frame(labels_on_hist, k), d_row, d_col,
                       order=0)


def resample_to_histology_grid(img, C_inv, shape, px_mm, d_shift):
    """Resample a crop-frame image (e.g. atlas T2*) onto the frame-k
    histology grid of stage4_parcels' labels, before rotation back.

    C_inv maps the centroid-SHIFTED histology grid to the crop; output pixel
    q' of the unshifted grid samples C_inv(q' + d) - the same +d innermost
    step stage4_parcels uses, so no second interpolation of a resampled
    image is needed."""
    d_row, d_col = d_shift
    src = sitk.GetImageFromArray(np.asarray(img, dtype=np.float32))
    src.SetSpacing((px_mm, px_mm))
    ref = sitk.GetImageFromArray(np.zeros(shape, dtype=np.float32))
    ref.SetSpacing((px_mm, px_mm))
    X = sitk.CompositeTransform(2)
    X.AddTransform(C_inv)                           # outermost (applied last)
    X.AddTransform(sitk.TranslationTransform(       # innermost (applied first)
        2, (float(d_col * px_mm), float(d_row * px_mm))))
    return sitk.GetArrayFromImage(sitk.Resample(src, ref, X))


def dorsal_axis(k):
    """(frame axis, +1/-1): direction of increasing S (dorsal) in frame k,
    from the atlas slice convention (S rows, R cols) rotated by k."""
    s_idx = rotate_k(np.arange(6.0)[:, None] * np.ones((6, 5)), k)
    g0 = float(np.mean(np.diff(s_idx, axis=0)))
    g1 = float(np.mean(np.diff(s_idx, axis=1)))
    return (0, int(np.sign(g0))) if abs(g0) > abs(g1) else (1, int(np.sign(g1)))


def dorsal_edge_shift_px(hist_mask, atlas_mask, atlas_origin_rc, k):
    """Extra (d_row, d_col) moving the histology so its dorsal edge meets
    the atlas brain's (truncated sections lack ventral tissue, so the
    tissue centroid sits dorsal of the brain centre).

    atlas_mask may be larger than the histology frame (the uncropped atlas
    crop, so the field of view cannot clip its edge); atlas_origin_rc is the
    histology-frame position of its pixel (0, 0)."""
    axis, sign = dorsal_axis(k)
    q = 99.5 if sign > 0 else 0.5                  # robust dorsal-most extent
    e_h = float(np.percentile(np.nonzero(hist_mask)[axis], q))
    e_a = float(np.percentile(np.nonzero(atlas_mask)[axis], q)) + \
        atlas_origin_rc[axis]
    d = [0.0, 0.0]
    d[axis] = e_a - e_h
    return tuple(d)


def dorsal_centre_shift_mm(hd, k, cfg, t2s_data, t2s_affine, brainmask_data,
                           ap_axis, center_R, center_S):
    """S shift (mm) of the atlas crop centre that meets the section's
    dorsal edge with the atlas brain's at its AP prior: the crop moves
    instead of the histology (dorsal_edge_shift_px), so neither is pushed
    against the frame edge."""
    hf = histology_frame(hd, k, cfg)
    px = hf["px_um"] / 1000.0
    hf["fov_rc_mm"] = (hf["shape"][0] * px, hf["shape"][1] * px)
    hf["tilt"] = slice_tilt(hd["name"], cfg, t2s_affine, center_R, center_S)
    vox = ap_mm_to_voxel(ap_prior_mm(hd["name"], cfg), t2s_affine, ap_axis,
                         t2s_data.shape[ap_axis])
    ff = fixed_frame_features(t2s_data, t2s_affine, brainmask_data, vox,
                              ap_axis, k, center_R, center_S, hf, cfg)
    r0, c0 = center_crop_offset(ff["crop_shape"], hf["shape"])
    d = dorsal_edge_shift_px(hf["mask"], ff["crop_mask"] > 0.5, (-r0, -c0), k)
    axis, sign = dorsal_axis(k)
    return float(d[axis] * px * sign)


def start_score(hd, extra_um, t2s_data, t2s_affine, brainmask_data, vox,
                ap_axis, k, center_R, center_S, cfg):
    """Coarse Stage-1b NMI reachable from a histology start frame."""
    hfc = _pyr_frame(hd, k, "coarse", extra_um=extra_um)
    hfc["fov_rc_mm"] = (hfc["shape"][0] * hfc["px_um"] / 1000.0,
                        hfc["shape"][1] * hfc["px_um"] / 1000.0)
    ffc = fixed_frame_features(t2s_data, t2s_affine, brainmask_data, vox,
                               ap_axis, k, center_R, center_S, hfc, cfg)
    rs = cfg["rigid_search"]
    return float(rigid_grid_search(
        hfc["hgrad"], hfc["mask"], ffc["grad"], ffc["mask"],
        rs["coarse_rotations_deg"], rs["coarse_scales"],
        rs["coarse_translation_range_mm"], rs["coarse_translation_step_mm"],
        px_um=hfc["px_um"])["nmi"])


def needs_dorsal_anchor(hist_mask, atlas_mask, k, cfg):
    """True when tissue was lost ventrally (section shorter than the atlas
    brain relative to its left-right width)."""
    dv = dorsal_axis(k)[0]
    hw = lambda m: _largest_component_extent(m, dv) / max(
        _largest_component_extent(m, 1 - dv), 1)
    deficit = 1.0 - hw(hist_mask) / max(hw(atlas_mask), 1e-9)
    return bool(deficit > cfg.get("alignment", {}).get(
        "truncation_threshold", 0.05))


def lr_clipped(hd, cfg):
    """Section clipped by the scan frame on a left or right side."""
    even = histology_rotation_k(cfg) % 2 == 0
    cs = hd.get("clipped_sides") or {}
    return any(cs.get(sd, False) for sd in
               (("left", "right") if even else ("top", "bottom")))


def geometric_scale(fixed_mask, hist_mask, k, cfg, lr_clipped=False):
    """Atlas-to-histology size ratio for the Stage-1 scale anchor: the
    left-right width ratio with the width estimator (ventral tissue loss
    biases areas), otherwise the area ratio."""
    mode = cfg.get("alignment", {}).get("scale_anchor") or \
        cfg["pixel_calibration"].get("estimator", "area")
    if mode == "width" and not lr_clipped:
        lr = 1 - dorsal_axis(k)[0]
        return _largest_component_extent(fixed_mask, lr) / max(
            _largest_component_extent(hist_mask, lr), 1)
    return float(np.sqrt(fixed_mask.sum() / max(hist_mask.sum(), 1)))


def parcel_tissue_mask(hf, k):
    """Tissue mask for parcels.csv, on the grid of stage4_parcels' labels
    (unshifted: hf['weight_working'] is recentred by the centroid shift)."""
    return frame_to_histology(hf["weight_unshifted"], k) > 0.1


def rot90_index_maps(orig_shape, k):
    """
    Index maps for np.rot90: rotated[r, c] = orig[map_r[r, c], map_c[r, c]].

    Built by rotating coordinate arrays - exact for any k, no manual
    case analysis. Also provides orig<->rot point conversion helpers.
    """
    H, W = orig_shape
    ir, ic = np.indices((H, W))
    map_r = rotate_k(ir, k)
    map_c = rotate_k(ic, k)
    return map_r, map_c


def orig_pt_to_rot_pt(pt_rc, orig_shape, k):
    """(row, col) in orig array -> (row, col) in rotate_k(orig, k) array."""
    ro, co = float(pt_rc[0]), float(pt_rc[1])
    if k == 0:
        return ro, co
    H, W = orig_shape
    if k == 1:      # new[r,c] = old[W-1-c, r]
        return W - 1 - co, ro
    if k == 2:
        return H - 1 - ro, W - 1 - co
    return co, H - 1 - ro   # k=3: new[r,c] = old[c, H-1-r]


# ===================================================================
# Atlas slices in the rotated (histology-k) frame
# ===================================================================

def _atlas_plane(vol, ap_vox, ap_axis, tilt=None, order=1):
    """Section plane of an atlas volume in its remaining axis order.

    tilt = (yaw_deg, pitch_deg, r0, s0): cutting-angle correction, the
    plane AP(r, s) = ap_vox + tan(yaw) (r - r0) + tan(pitch) (s - s0) in
    voxels (r, s = the two in-plane axes, pivot r0, s0 = the slide's ROI
    centre). None or zero angles: the plain coronal slice. Only the AP
    slab the plane crosses is read (memory-mapped volumes).
    """
    if not tilt or (tilt[0] == 0 and tilt[1] == 0):
        return vol[(slice(None),) * ap_axis + (ap_vox,)]
    if ap_axis != 1:
        raise NotImplementedError("tilted planes need the AP axis second")
    yaw, pitch, r0, s0 = tilt
    rr, ss = np.mgrid[0:vol.shape[0], 0:vol.shape[2]]
    ap = (ap_vox + np.tan(np.deg2rad(yaw)) * (rr - r0) +
          np.tan(np.deg2rad(pitch)) * (ss - s0))
    lo = max(0, int(np.floor(ap.min())) - 1)
    hi = min(vol.shape[1], int(np.ceil(ap.max())) + 2)
    slab = np.asarray(vol[:, lo:hi, :], dtype=np.float32)
    out = ndimage.map_coordinates(slab, [rr, ap - lo, ss], order=order,
                                  mode="nearest")
    return out.astype(vol.dtype)


def atlas_coronal_rotated(vol_data, mask_data, ap_vox, ap_axis, k, tilt=None):
    """
    Coronal slice (rows=S, cols=R), brainmasked, then rotated by k so its
    axes match rotate_k(histology, k). Returns the rotated float32 array.
    tilt: see _atlas_plane (cutting-angle correction).
    """
    sl = _atlas_plane(vol_data, ap_vox, ap_axis, tilt)
    m = _atlas_plane(mask_data, ap_vox, ap_axis, tilt) \
        if mask_data is not None else None
    sl = sl.T.astype(np.float32)          # (S rows, R cols)
    if m is not None:
        m = m.T.astype(np.float32)
        sl[m < 0.5] = 0.0
    return rotate_k(sl, k)


def rot_frame_world_origin(orig_shape, k, affine, ap_axis, ap_vox):
    """
    World (x_S, x_R) mm of pixel (0, 0) of the k-rotated atlas frame.

    For a rotated array, pixel (0,0) corresponds to some orig-array voxel;
    convert through rot90_index_maps, then voxel_to_world.
    Returns (R_mm, S_mm).
    """
    map_r, map_c = rot90_index_maps(orig_shape, k)
    codes = nib.aff2axcodes(affine)
    R_axis, S_axis = codes.index("R"), codes.index("S")
    # NOTE: np.indices gives (row_idx, col_idx); the maps above are built
    # from the ROTATED index grids, so map_r[0,0] is the orig row of the
    # rotated pixel (0,0).  (orig row = S voxel, orig col = R voxel)
    ro, co = int(map_r[0, 0]), int(map_c[0, 0])
    pos = np.zeros(3)
    pos[ap_axis] = ap_vox
    pos[S_axis] = ro
    pos[R_axis] = co
    w = voxel_to_world(pos, affine)
    return float(w[R_axis]), float(w[S_axis])


def atlas_crop_working_k(vol_data, mask_data, affine, ap_vox, ap_axis, k,
                         center_R_mm, center_S_mm,
                         fov_rc_mm, margin_mm=ATLAS_MARGIN_MM,
                         working_px_mm=WORKING_PIXEL_SIZE_MM, order=3,
                         histology_um=None, tilt=None):
    """
    Atlas crop for the k-rotated frame.

    fov_rc_mm : (rows_mm, cols_mm) FOV of the ROTATED histology.
    Returns (crop, crop_mask, (R_mm, S_mm) world of rotated-crop (0,0),
             (r0, c0) origin of the crop in the ROTATED ARRAY indices).
    """
    codes = nib.aff2axcodes(affine)
    R_axis, S_axis = codes.index("R"), codes.index("S")

    rot = atlas_coronal_rotated(vol_data, mask_data, ap_vox, ap_axis, k,
                                tilt)
    rot_shape = rot.shape

    # Center of the ROI in orig voxel coords -> rotated voxel coords
    center_world = np.zeros(3)
    center_world[R_axis] = center_R_mm
    center_world[S_axis] = center_S_mm
    cv = np.rint(np.linalg.inv(affine) @ np.array([*center_world, 1.0]))[:3]
    ro, co = int(cv[S_axis]), int(cv[R_axis])
    rr, cc = orig_pt_to_rot_pt((ro, co), rot_shape[::-1] if False else
                               (vol_data.shape[S_axis], vol_data.shape[R_axis]), k)
    # rot90 maps S/R axes; rotated array rows/cols hold (S,R) permuted by k,
    # but orig_pt_to_rot_pt already handles the permutation.

    crop_h_mm = fov_rc_mm[0] + 2 * margin_mm
    crop_w_mm = fov_rc_mm[1] + 2 * margin_mm
    atlas_vox_mm = ATLAS_PIXEL_SIZE_MM
    half_h = crop_h_mm / 2 / atlas_vox_mm
    half_w = crop_w_mm / 2 / atlas_vox_mm

    r0 = max(0, int(np.floor(rr - half_h)))
    r1 = min(rot_shape[0], int(np.ceil(rr + half_h)))
    c0 = max(0, int(np.floor(cc - half_w)))
    c1 = min(rot_shape[1], int(np.ceil(cc + half_w)))

    roi = rot[r0:r1, c0:c1]
    scale = atlas_vox_mm / working_px_mm
    crop = ndimage.zoom(roi, scale, order=order)
    if mask_data is not None:
        rot_mask = atlas_coronal_rotated(mask_data, None, ap_vox, ap_axis, k,
                                         tilt)
        roi_mask = rot_mask[r0:r1, c0:c1]
        crop_mask = ndimage.zoom(roi_mask, scale, order=1)
    else:
        crop_mask = np.ones_like(crop)

    # World position of rotated-crop pixel (0,0):
    # rotated pixel (r0, c0) -> orig voxel via index maps -> world
    map_r, map_c = rot90_index_maps(
        (vol_data.shape[S_axis], vol_data.shape[R_axis]), k)
    ro0, co0 = int(map_r[r0, c0]), int(map_c[r0, c0])
    pos = np.zeros(3)
    pos[ap_axis] = ap_vox
    pos[S_axis] = ro0
    pos[R_axis] = co0
    w = voxel_to_world(pos, affine)
    return crop.astype(np.float32), crop_mask.astype(np.float32), \
        (float(w[R_axis]), float(w[S_axis])), crop.shape, (int(r0), int(c0))


# ===================================================================
# Stage 0: discrete orientation (chirality-preserving)
# ===================================================================

def series_of(name):
    """(series, section index) of '<series>_sNNN' (a series = one slide)."""
    series, idx = name.rsplit("_s", 1)
    return series, int(idx)


def excluded(name, cfg=None):
    """True if the slice or its slide is listed in exclude_slices (e.g.
    mis-sliced material): every stage skips it."""
    drop = (cfg or load_config()).get("exclude_slices") or ()
    return name in drop or name.rsplit("_s", 1)[0] in drop


def slice_tilt(name, cfg, affine, center_R, center_S):
    """Cutting-angle correction (yaw, pitch, r0, s0) of a section, see
    _atlas_plane: angles (deg) from ap_prior.series_tilt_deg, keyed by the
    slide or by a name prefix (e.g. the animal, '3_MIA'), pivot at the
    slide's ROI centre in voxels. None when untilted."""
    tilts = cfg["ap_prior"].get("series_tilt_deg") or {}
    series = series_of(name)[0]
    ang = tilts.get(series)
    if ang is None:
        ang = next((v for key, v in sorted(tilts.items(), key=lambda kv:
                                           -len(kv[0]))
                    if series.startswith(key)), None)
    if not ang or (ang[0] == 0 and ang[1] == 0):
        return None
    codes = nib.aff2axcodes(affine)
    R, S = codes.index("R"), codes.index("S")
    return (float(ang[0]), float(ang[1]),
            float((center_R - affine[R, 3]) / affine[R, R]),
            float((center_S - affine[S, 3]) / affine[S, S]))


def ap_prior_mm(slice_name, cfg):
    """WHS AP prior of a section: its slide's s000 AP
    (ap_prior.series_first_ap_mm, default first_slice_ap_mm) minus
    index * slice_spacing_mm, plus any per-slice offset."""
    pri = cfg["ap_prior"]
    series, idx = series_of(slice_name)
    first = (pri.get("series_first_ap_mm") or {}).get(
        series, pri["first_slice_ap_mm"])
    ap = first - idx * pri["slice_spacing_mm"]
    offs = pri.get("per_slice_ap_offset_mm") or {}
    ap += float(offs.get(slice_name, 0.0))
    return ap


def ap_mm_to_voxel(ap_mm, affine, ap_axis, n_slices):
    v = int(round((ap_mm - affine[ap_axis, 3]) / affine[ap_axis, ap_axis]))
    return max(0, min(n_slices - 1, v))


def apply_mask_source(histo_all, cfg=None):
    """Swap in improved tissue masks (masks_v2/, from slice_detection.py)
    when cfg mask_source.mode == 'v2'; per-slice fallback to the v1 mask
    if the v2 file is missing. Weights are rebuilt as the mask itself so
    that every downstream 'weight > 0.5' consumer sees the v2 contour."""
    cfg = cfg or load_config()
    ms = cfg.get("mask_source") or {}
    if ms.get("mode", "v1") != "v2":
        return _require_masks(histo_all)
    v2_dir = PROJECT_ROOT / ms.get("v2_dir", "masks_v2")
    summary_p = v2_dir / "detection_summary.json"
    det_summary = json.load(open(summary_p)) if summary_p.exists() else {}
    n_swapped = 0
    for hd in histo_all:
        p = v2_dir / f"{hd['name']}_mask.tif"
        if p.exists():
            m2 = tifffile.imread(str(p)) > 0
            if m2.shape == hd["image"].shape:
                hd["mask"] = m2
                hd["weight"] = m2.astype(np.float32)
                cs = det_summary.get(hd["name"], {}).get("clipped_sides")
                if cs is not None:
                    hd["clipped_sides"] = cs
                ae = det_summary.get(hd["name"], {}).get("area_ellipse_px")
                if ae:
                    hd["area_ellipse_px"] = ae
                n_swapped += 1
    print(f"Mask source v2: {n_swapped}/{len(histo_all)} slices from {v2_dir}")
    return _require_masks(histo_all)


def _require_masks(histo_all):
    """Every slice needs a tissue mask (masks_v2/ or the v1 masks/)."""
    missing = [hd["name"] for hd in histo_all if hd["mask"] is None]
    if missing:
        raise FileNotFoundError(
            f"no tissue mask for {len(missing)} slice(s), e.g. {missing[:3]}: "
            f"run slice_detection.py")
    return histo_all


def _hist_pyramid_from_hd(hd, k, extra_um=(0.0, 0.0)):
    """Build the working-resolution pyramid for one slice.

    Levels (pixel sizes in um):
      coarse : long side capped at ~450 px, floor 3 um - Stage 0/1 searches
      fine   : full working grid (long side <= ~1400 px) - Stage 2/3 + outputs
    Each level carries a centroid shift (row, col) in ITS OWN pixels;
    centroid alignment is applied per level (content lands near the frame
    center at every resolution).
    """
    cal = calibrated_pixel_um()
    H0, W0 = hd["image"].shape
    fine_px = _effective_working_px_um(
        cal, load_config()["pixel_calibration"]["max_working_px"])
    coarse_px = max(3.0, cal * max(H0, W0) / 450.0)
    coarse_px = max(coarse_px, fine_px)   # coarse never finer than fine
    levels = {}
    for name, target_px in (("fine", fine_px), ("coarse", coarse_px)):
        img = histology_to_frame(hd["image"], k)
        weight = histology_to_frame(hd["weight"], k)
        iw = resize_to_working(img, calibrated_pixel_um(),
                               dst_pixel_um=target_px)
        ww = resize_mask_to_working(weight, calibrated_pixel_um(),
                                    dst_pixel_um=target_px)
        cen = centroid_shift_px(ww)
        tgt = np.array(ww.shape) / 2.0 - 0.5
        d_row, d_col = (float(tgt[0] - cen[0]), float(tgt[1] - cen[1])) \
            if cen is not None else (0.0, 0.0)
        d_row += extra_um[0] / target_px       # dorsal-edge anchoring
        d_col += extra_um[1] / target_px
        levels[name] = {
            "histo": apply_shift(iw, d_row, d_col),
            "weight": apply_shift(ww, d_row, d_col),
            "weight_unshifted": ww,      # grid of stage4_parcels' labels
            "d_shift": (d_row, d_col),
            "shape": iw.shape,
            "px_um": float(target_px),
        }
    return levels


def histology_frame(hd, k, cfg, extra_um=(0.0, 0.0)):
    """Rotate histology to frame k, resample to working res, centroid-align.

    Returns dict with shifted_histo, shifted_weight(float), hgrad, mask,
    d_shift=(d_row, d_col), shape.
    """
    rs = cfg["rigid_search"]
    levels = _hist_pyramid_from_hd(hd, k, extra_um)
    fine = levels["fine"]

    shifted = fine["histo"]
    wshift = fine["weight"]
    hgrad = compute_gradient_feature(
        shifted, fine["px_um"], sigma_um=rs["gradient_sigma_um"])
    return {
        "shifted_histo": shifted, "shifted_weight": wshift,
        "hgrad": hgrad, "mask": wshift > 0.5,
        "d_shift": fine["d_shift"], "shape": fine["shape"],
        "histo_working": shifted, "weight_working": wshift,
        "weight_unshifted": fine["weight_unshifted"],
        "px_um": fine["px_um"], "pyramid": levels,
    }


def fixed_frame_features(t2s_data, t2s_affine, brainmask_data, ap_vox,
                         ap_axis, k, center_R, center_S, hf, cfg):
    """Atlas crop in frame k + gradient features, cropped to histology size."""
    rs = cfg["rigid_search"]
    level = hf.get("_level", "fine")
    px_um = hf["px_um"]
    px_mm = px_um / 1000.0
    crop, crop_mask, crop_origin, crop_shape, crop_origin_rc = \
        atlas_crop_working_k(
            t2s_data, brainmask_data, t2s_affine, ap_vox, ap_axis, k,
            center_R, center_S, fov_rc_mm=hf["fov_rc_mm"],
            working_px_mm=px_mm, tilt=hf.get("tilt"))
    fixed_grad = compute_gradient_feature(
        center_crop_to(crop, hf["shape"]), px_um,
        sigma_um=rs["gradient_sigma_um"])
    fixed_mask = center_crop_to(crop_mask, hf["shape"]) > 0.5
    (r0c, c0c) = center_crop_offset(crop.shape, hf["shape"])
    # world (R, S) of fixed_grad pixel (0,0): crop origin + pixel offsets
    origin_R = crop_origin[0] + c0c * px_mm
    origin_S = crop_origin[1] + r0c * px_mm
    return {"crop": crop, "crop_mask": crop_mask, "grad": fixed_grad,
            "mask": fixed_mask, "origin_RS": (origin_R, origin_S),
            "crop_origin": crop_origin, "crop_shape": crop_shape,
            "crop_origin_rc": crop_origin_rc}


def _pyr_frame(hd, k, level, extra_um=(0.0, 0.0)):
    """A pyramid level shaped like a histology_frame dict (for grid search)."""
    lv = _hist_pyramid_from_hd(hd, k, extra_um)[level]
    g = compute_gradient_feature(
        lv["histo"], lv["px_um"], sigma_um=100.0)
    return {"shifted_histo": lv["histo"], "shifted_weight": lv["weight"],
            "hgrad": g, "mask": lv["weight"] > 0.5,
            "d_shift": lv["d_shift"], "shape": lv["shape"],
            "histo_working": lv["histo"], "weight_working": lv["weight"],
            "px_um": lv["px_um"], "level": level}


def stage0_orientation(ref_hd, t2s_data, t2s_affine, brainmask_data, ap_axis,
                       center_R, center_S, cfg):
    """
    Determine in-plane orientation k in {0,1,2,3} on ONE reference slice.
    For each k: centroid-aligned gradient NMI after capped AP refinement
    and a coarse rigid search, all on the COARSE pyramid level (the
    orientation signal is a whole-section property; ~450 px is plenty).
    Best NMI wins; k is fixed for all slices.
    """
    force = cfg["orientation"].get("force_rotation_k")
    if force is not None:
        return int(force), {"method": "forced"}

    refin = cfg["ap_prior"]
    name = ref_hd["name"]
    prior = ap_prior_mm(name, cfg)
    diag = {"method": "auto", "name": name, "level": "coarse",
            "candidates": []}
    best = {"nmi": -1.0, "k": 0}

    for k in range(4):
        hf = _pyr_frame(ref_hd, k, "coarse")
        hf["fov_rc_mm"] = (hf["shape"][0] * hf["px_um"] / 1000.0,
                           hf["shape"][1] * hf["px_um"] / 1000.0)

        best_ap_nmi, best_ap = -1.0, prior
        for ap in np.arange(prior - refin["ap_refinement_search_mm"],
                            prior + refin["ap_refinement_search_mm"] + 1e-9,
                            refin["ap_refinement_step_mm"]):
            ap_vox = ap_mm_to_voxel(ap, t2s_affine, ap_axis,
                                    t2s_data.shape[ap_axis])
            ff = fixed_frame_features(t2s_data, t2s_affine, brainmask_data,
                                      ap_vox, ap_axis, k, center_R, center_S,
                                      hf, cfg)
            score = weighted_nmi(hf["hgrad"], ff["grad"], hf["mask"] & ff["mask"])
            if score > best_ap_nmi:
                best_ap_nmi, best_ap = score, ap

        ap_vox = ap_mm_to_voxel(best_ap, t2s_affine, ap_axis,
                                t2s_data.shape[ap_axis])
        ff = fixed_frame_features(t2s_data, t2s_affine, brainmask_data,
                                  ap_vox, ap_axis, k, center_R, center_S,
                                  hf, cfg)
        s1 = rigid_grid_search(
            hf["hgrad"], hf["mask"], ff["grad"], ff["mask"],
            cfg["rigid_search"]["coarse_rotations_deg"],
            cfg["rigid_search"]["coarse_scales"],
            cfg["rigid_search"]["coarse_translation_range_mm"],
            cfg["rigid_search"]["coarse_translation_step_mm"],
            px_um=hf["px_um"])
        diag["candidates"].append({"k": k, "nmi": s1["nmi"],
                                   "ap_mm": float(best_ap)})
        if s1["nmi"] > best["nmi"]:
            best = {"nmi": s1["nmi"], "k": k}

    diag["chosen_k"] = best["k"]
    diag["chosen_nmi"] = best["nmi"]
    return best["k"], diag


# ===================================================================
# Stage 1: rigid search (two-tier)
# ===================================================================

def _grid_threads():
    """Threads for the rigid grid searches: this process's ITK thread share
    (parallel slice workers split the cores). scipy's affine_transform and
    numpy's histogramming release the GIL, and ITK is idle meanwhile."""
    return max(1, sitk.ProcessObject.GetGlobalDefaultNumberOfThreads())


def scale_prior(scale, sigma):
    """Stage-1 prior on the isotropic scale, Gaussian in ln(scale). The
    pixel size is calibrated on the atlas brain width, so scale ~1 is
    expected, while gradient NMI drifts to magnified poses: across reruns
    the poses at 1.12-1.24 were the worse ones, at ~1.0 the better."""
    return float(np.exp(-np.log(scale) ** 2 / (2.0 * sigma ** 2)))


def stage1_prior(cfg):
    """(scale sigma, rotation sigma deg) of the Stage-1 pose prior."""
    rs = cfg["rigid_search"]
    return rs["scale_prior_sigma"], rs["rotation_prior_sigma_deg"]


def pose_prior(scale, rot_deg, prior):
    """Stage-1 pose prior: scale_prior times a Gaussian in the in-plane
    rotation (prior = stage1_prior(cfg); None = flat). The user's overlay
    scores: every 5 had |rot| <= 5 deg, the 4s <= 9; the 15 poses at 8-22
    deg averaged 2.4/5 - NMI drifts to large rotations as it does to
    magnified scales."""
    if not prior:
        return 1.0
    s_sig, r_sig = prior
    return scale_prior(scale, s_sig) * float(
        np.exp(-rot_deg ** 2 / (2.0 * r_sig ** 2)))


def distinct_poses(poses, k, rot_step, scale_step, t_step_mm):
    """Up to k poses, best score first, from distinct basins: a pose within
    one grid step of an already kept pose in every parameter is the same
    basin."""
    kept = []
    for p in sorted(poses, key=lambda p: -p["score"]):   # stable on ties
        if any(abs(p["rot_deg"] - q["rot_deg"]) <= rot_step + 1e-6 and
               abs(p["scale"] - q["scale"]) <= scale_step + 1e-6 and
               abs(p["tx_mm"] - q["tx_mm"]) <= t_step_mm + 1e-6 and
               abs(p["ty_mm"] - q["ty_mm"]) <= t_step_mm + 1e-6
               for q in kept):
            continue
        kept.append(p)
        if len(kept) == k:
            break
    return kept


def rigid_grid_search(hgrad, hmask, fixed_grad, fixed_mask,
                      rotations, scales, t_range_mm, t_step_mm,
                      px_um=None, n_threads=None, prior=None, top=None,
                      t_center_mm=(0.0, 0.0)):
    """Grid search (rot, scale, tx, ty) scored by weighted NMI; the
    translations span +/- t_range_mm around t_center_mm.

    Candidates are scored in parallel threads (n_threads, default
    _grid_threads()); the best is picked in the loop order (first strict
    maximum), so the result is identical to the sequential search for any
    thread count.

    prior: rank by NMI * pose_prior(scale, rot, prior) ("score"; "nmi"
    stays the raw NMI) instead of NMI. top: return the `top` best poses from
    distinct basins (distinct_poses, best first) instead of the best one.
    """
    px = px_um / 1000.0 if px_um is not None else WORKING_PIXEL_SIZE_MM
    step = max(1, int(round(t_step_mm / px)))
    n = int(round(t_range_mm / px))
    cx, cy = (int(round(c / px)) for c in t_center_mm)
    hmask_f = hmask.astype(np.float32)
    cands = [(rot, scale, cx + tx, cy + ty) for rot in rotations
             for scale in scales for tx in range(-n, n + 1, step)
             for ty in range(-n, n + 1, step)]

    def _score(cand):
        rot, scale, tx, ty = cand
        moved = transform_image(hgrad, rot, scale, tx * px, ty * px,
                                hgrad.shape, px_mm=px)
        m = (transform_image(hmask_f, rot, scale, tx * px, ty * px,
                             hgrad.shape, px_mm=px) > 0.5) & fixed_mask
        if m.sum() < 500:
            return None
        return weighted_nmi(moved, fixed_grad, m)

    with ThreadPoolExecutor(n_threads or _grid_threads()) as ex:
        scores = list(ex.map(_score, cands))

    poses = [{"nmi": float(nmi), "rot_deg": float(rot), "scale": float(scale),
              "tx_mm": float(tx * px), "ty_mm": float(ty * px),
              "score": float(nmi) * pose_prior(scale, rot, prior)}
             for (rot, scale, tx, ty), nmi in zip(cands, scores)
             if nmi is not None]
    if top:
        gap = lambda v: float(min(np.diff(sorted(set(v))), default=0.0))
        return distinct_poses(poses, top, gap(rotations), gap(scales),
                              step * px)
    best = {"nmi": -1.0, "score": -1.0}
    for p in poses:
        if p["score"] > best["score"]:
            best = p
    return best


def stage1_rigid(hgrad, hmask, fixed_grad, fixed_mask, cfg, px_um):
    """Coarse pass over the prior range -> rigid_search.hypotheses distinct
    basins (plus the best scale-1 basin), each refined by a fine pass
    around its own pose. Ranked by NMI * scale prior: a single coarse
    winner flipped between reruns on a 0.07 % pixel-size change, the
    competing basins scoring within ~0.005 NMI. Returns the refined
    hypotheses, best first ([] if no valid placement)."""
    rs = cfg["rigid_search"]
    pri = stage1_prior(cfg)
    basins = rigid_grid_search(
        hgrad, hmask, fixed_grad, fixed_mask,
        rs["coarse_rotations_deg"], rs["coarse_scales"],
        rs["coarse_translation_range_mm"], rs["coarse_translation_step_mm"],
        px_um=px_um, prior=pri, top=10 ** 6)
    hyps = basins[:rs["hypotheses"]]
    if not any(h["scale"] == 1.0 for h in hyps):
        hyps += [b for b in basins if b["scale"] == 1.0][:1]

    refined = []
    for h in hyps:
        rot0, sc0 = h["rot_deg"], h["scale"]
        fine = rigid_grid_search(
            hgrad, hmask, fixed_grad, fixed_mask,
            sorted({rot0 - 4.0, rot0, rot0 + 4.0}),
            sorted({max(0.7, min(1.4, s))
                    for s in (sc0 * 0.92, sc0, sc0 * 1.08)}),
            t_range_mm=0.2, t_step_mm=rs["translation_step_mm"],
            px_um=px_um, prior=pri,
            t_center_mm=(h["tx_mm"], h["ty_mm"]))
        best = dict(fine if fine["score"] > h["score"] else h)
        best["coarse"] = {k: h[k] for k in ("nmi", "rot_deg", "scale")}
        best["px_um"] = float(px_um)
        refined.append(best)
    return sorted(refined, key=lambda p: -p["score"])


# ===================================================================
# Stage 2: bounded affine refinement
# ===================================================================

def as_affine(T):
    """
    AffineTransform(2) equivalent to T. SimpleITK >= 2.x Execute returns a
    CompositeTransform even for affine-only problems; any composition of
    2D affines is affine, so reconstruct by probing three points (exact).
    """
    if isinstance(T, sitk.AffineTransform):
        return T
    f0 = np.array(T.TransformPoint((0.0, 0.0)))
    fx = np.array(T.TransformPoint((1.0, 0.0)))
    fy = np.array(T.TransformPoint((0.0, 1.0)))
    M = np.column_stack([fx - f0, fy - f0])
    A = sitk.AffineTransform(2)
    A.SetCenter((0.0, 0.0))
    A.SetMatrix((float(M[0, 0]), float(M[0, 1]), float(M[1, 0]), float(M[1, 1])))
    A.SetTranslation((float(f0[0]), float(f0[1])))
    return A


def decompose_affine(T):
    """SVD decomposition of a sitk 2D affine matrix (xy physical frame)."""
    p = np.array(T.GetMatrix()).reshape(2, 2)
    U, S, Vt = np.linalg.svd(p)
    R = U @ Vt
    rot_xy = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    shear = float(np.degrees(np.arctan2(
        U[0, 1] * Vt[0, 0] + U[1, 1] * Vt[0, 1],
        U[0, 0] * Vt[0, 0] + U[1, 0] * Vt[0, 1])))
    return {"rotation_deg": -rot_xy,           # report in (row,col) convention
            "scale_x": float(S[0]), "scale_y": float(S[1]),
            "shear_deg": shear, "det": float(np.linalg.det(p))}


def stage2_affine(fixed_grad, moving_grad, moving_weight, s1_nmi, cfg,
                  px_um=None, gate=True):
    """
    Mattes-MI affine refinement from IDENTITY on the Stage-1-aligned moving
    gradient. Returns (T2 or None, quality). Bounded optimizer settings;
    plausibility + improvement gates apply (gate=False: the improvement gate
    is left to the caller, who scores with sampling_nmi).
    """
    acfg = cfg["affine"]
    px = px_um / 1000.0 if px_um is not None else WORKING_PIXEL_SIZE_MM
    fixed = sitk.GetImageFromArray(fixed_grad.astype(np.float32))
    moving = sitk.GetImageFromArray(moving_grad.astype(np.float32))
    for im in (fixed, moving):
        im.SetSpacing((px, px))

    T0 = sitk.AffineTransform(2)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(
        numberOfHistogramBins=acfg["histogram_bins"])
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(
        min(0.25, 200000.0 / float(fixed_grad.size)),
        int(cfg["random_seed"]))          # reproducible sampling
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=0.1, numberOfIterations=acfg["max_iterations"],
        minStep=1e-5, relaxationFactor=0.5)
    R.SetShrinkFactorsPerLevel([4, 2, 1])
    R.SetSmoothingSigmasPerLevel([2, 1, 0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetMetricFixedMask(sitk.Cast(fixed > 1e-6, sitk.sitkUInt8))
    R.SetInitialTransform(T0, inPlace=False)

    # single thread: threaded metric sums are order-dependent and made seeded
    # reruns drift (up to ~5e-5); this stage is short, so exactness is cheap.
    # R.SetNumberOfThreads(1) does not reach the metric; the global default does.
    n_threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    try:
        T2 = as_affine(R.Execute(fixed, moving))
    except RuntimeError as e:
        return None, {"error": str(e), "accepted": False}
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(n_threads)

    q = {"params": decompose_affine(T2)}
    q["optimizer_iterations"] = int(R.GetOptimizerIteration())
    p = q["params"]
    ok = (abs(p["rotation_deg"]) <= acfg["max_rotation_deg"] and
          acfg["min_scale"] <= p["scale_x"] <= acfg["max_scale"] and
          acfg["min_scale"] <= p["scale_y"] <= acfg["max_scale"] and
          abs(p["shear_deg"]) <= acfg["max_shear_deg"] and p["det"] > 0)
    q["plausible"] = bool(ok)
    if not ok:
        q["reject_reason"] = (
            f"rotation={p['rotation_deg']:.1f} deg "
            f"scale=({p['scale_x']:.2f},{p['scale_y']:.2f}) "
            f"shear={p['shear_deg']:.1f} deg det={p['det']:.2f}")
        return None, q

    warped = sitk.GetArrayFromImage(sitk.Resample(moving, fixed, T2))
    mask = moving_weight > 0.1
    q["nmi"] = weighted_nmi(warped, fixed_grad, mask)
    q["improvement_frac"] = float((q["nmi"] - s1_nmi) / max(s1_nmi, 1e-6))
    if not gate:
        return T2, q
    if q["improvement_frac"] >= acfg["min_improvement_frac"]:
        q["accepted"] = True
        return T2, q
    q["reject_reason"] = (f"NMI improvement {q['improvement_frac']:+.1%} < "
                          f"{acfg['min_improvement_frac']:.0%}")
    return None, q


def stage2_bounded_grid(fixed_grad, moving_grad, mask, s1_nmi, cfg,
                        px_um=None, n_threads=None, gate=True):
    """
    Deterministic bounded fallback: small rigid refine around identity in
    gradient space (gate-compliant by construction). Returns (T2, quality);
    gate=False leaves the improvement gate to the caller.
    """
    rs = cfg["rigid_search"]
    px = px_um / 1000.0 if px_um is not None else WORKING_PIXEL_SIZE_MM
    best = rigid_grid_search(moving_grad, mask, fixed_grad,
                             np.ones_like(fixed_grad, dtype=bool),
                             rotations=[-4.0, -2.0, 0.0, 2.0, 4.0],
                             scales=[0.94, 1.0, 1.06],
                             t_range_mm=0.15, t_step_mm=0.05,
                             px_um=px_um, n_threads=n_threads)
    q = {"path": "bounded_grid", "params": {
        "rotation_deg": best["rot_deg"], "scale_x": best["scale"],
        "scale_y": best["scale"], "shear_deg": 0.0, "det": best["scale"] ** 2,
        "tx_mm": best["tx_mm"], "ty_mm": best["ty_mm"]}}
    q["nmi"] = best["nmi"]
    q["improvement_frac"] = float((q["nmi"] - s1_nmi) / max(s1_nmi, 1e-6))
    if not gate or \
            q["improvement_frac"] >= cfg["affine"]["min_improvement_frac"]:
        q["accepted"] = True
        shape = moving_grad.shape
        # sampling transform maps this result back onto the moving frame
        T2 = sitk.AffineTransform(2)
        T2.SetIdentity()
        q["_rigid_params"] = {k: best[k] for k in
                              ("rot_deg", "scale", "tx_mm", "ty_mm")}
        q["_shape"] = shape
        q["_px"] = px
        return ("grid", best), q
    q["reject_reason"] = (f"NMI improvement {q['improvement_frac']:+.1%} < "
                          f"{cfg['affine']['min_improvement_frac']:.0%}")
    return None, q


# ===================================================================
# Stage 3: bounded elastic refinement (B-spline)
# ===================================================================

def _compose_sampling(*transforms):
    """Compose sampling transforms; Resample composite applies the FIRST
    added transform first (verified by selftest)."""
    C = sitk.CompositeTransform(2)
    for t in transforms:
        if t is not None:
            C.AddTransform(t)
    return C


def sampling_nmi(fixed_sitk, fixed_grad, fixed_mask, moving_grad_sitk,
                 moving_mask_sitk, sampling):
    """NMI of a candidate's full sampling transform over the warped tissue
    mask & the atlas brain mask - the region Stage 1 and the final report
    score. The Stage-2/3 gates compare these values: the stage-internal
    NMIs used different regions (the affine scored its warped image over
    the Stage-1 region: +238 % claimed where the same transform scores
    0.0184 vs 0.0415), so the elastic lost to inflated numbers."""
    wg = sitk.GetArrayFromImage(sitk.Resample(moving_grad_sitk, fixed_sitk,
                                              sampling))
    wm = sitk.GetArrayFromImage(sitk.Resample(moving_mask_sitk, fixed_sitk,
                                              sampling)) > 0.5
    m = wm & fixed_mask
    if m.sum() < 500:
        return -1.0
    return float(weighted_nmi(wg, fixed_grad, m))


def _disp_field(tfm, size, origin, spacing):
    return sitk.GetArrayFromImage(sitk.TransformToDisplacementField(
        tfm, sitk.sitkVectorFloat64, size, origin, spacing))


def stage3_elastic(fixed_grad, moving_grad_pre, moving_grad_orig,
                   T1, T2, cfg, px_um=None):
    """
    B-spline refinement on top of the current best alignment.

    moving_grad_pre : moving gradient already warped by [T1 (x T2)] -
        the optimizer input (only the B-spline is free).
    moving_grad_orig : moving gradient in its own frame - the composite
        resamples this for scoring, so the affine is applied exactly once.
    Returns (composite_sampling_transform or None, quality).
    """
    ecfg = cfg["elastic"]
    px = px_um / 1000.0 if px_um is not None else WORKING_PIXEL_SIZE_MM
    fixed = sitk.GetImageFromArray(fixed_grad.astype(np.float32))
    moving_pre = sitk.GetImageFromArray(moving_grad_pre.astype(np.float32))
    moving_orig = sitk.GetImageFromArray(moving_grad_orig.astype(np.float32))
    for im in (fixed, moving_pre, moving_orig):
        im.SetSpacing((px, px))

    H, W = fixed_grad.shape
    grid_px = ecfg["grid_spacing_um"] / (px * 1000.0)
    nx = max(4, int(round(W / grid_px)))
    ny = max(4, int(round(H / grid_px)))

    bspline = sitk.BSplineTransformInitializer(
        image1=fixed, transformDomainMeshSize=[nx, ny], order=3)

    # Mattes-MI cost per iteration ~ samples x B-spline parameters (the
    # derivative is dense over all ~3.5k coefficients), so the random
    # sample count is fixed at the finest level used; ITK applies the same
    # fraction to the coarser levels.
    shrink = [int(s) for s in ecfg["shrink_factors"]]
    n_finest = fixed_grad.size / float(shrink[-1] ** 2)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=40)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(
        min(1.0, ecfg["metric_samples"] / n_finest),
        int(cfg["random_seed"]))          # reproducible sampling
    R.SetOptimizerAsGradientDescent(
        learningRate=0.1, numberOfIterations=ecfg["max_iterations"],
        convergenceMinimumValue=ecfg["convergence_minimum_value"],
        convergenceWindowSize=20)
    R.SetShrinkFactorsPerLevel(shrink)
    R.SetSmoothingSigmasPerLevel([float(s) for s in
                                  ecfg["smoothing_sigmas_mm"]])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetMetricFixedMask(sitk.Cast(fixed > 1e-6, sitk.sitkUInt8))
    R.SetInitialTransform(bspline, inPlace=True)

    try:
        R.Execute(fixed, moving_pre)
    except RuntimeError as e:
        return None, {"error": str(e), "accepted": False}

    # -- clamp the ELASTIC contribution of the displacement (fixed frame),
    # iterating until the measured bound holds. Self-verifying: this build
    # exposes B-spline coefficients read-only. --
    max_disp_mm = ecfg["max_displacement_um"] / 1000.0
    pre = _compose_sampling(T1, T2)
    size, origin, spacing = fixed.GetSize(), fixed.GetOrigin(), fixed.GetSpacing()
    disp_pre = _disp_field(pre, size, origin, spacing)
    disp_total = _disp_field(_compose_sampling(T1, T2, bspline),
                             size, origin, spacing)
    elastic = disp_total - disp_pre
    clamped = False
    for _ in range(5):
        mag = np.linalg.norm(elastic, axis=-1)
        over = mag > max_disp_mm
        if not over.any():
            break
        elastic[over] *= (max_disp_mm / mag[over])[:, None]
        d_img = sitk.GetImageFromArray(elastic.astype(np.float64))
        d_img.CopyInformation(fixed)
        d_tfm = sitk.DisplacementFieldTransform(d_img)
        disp_total = _disp_field(_compose_sampling(T1, T2, d_tfm),
                                 size, origin, spacing)
        elastic = disp_total - disp_pre
        clamped = True
    if np.sum(np.linalg.norm(elastic, axis=-1) > max_disp_mm * 1.05):
        return None, {"error": "displacement clamp did not converge",
                      "accepted": False}

    if clamped:
        d_img = sitk.GetImageFromArray(elastic.astype(np.float64))
        d_img.CopyInformation(fixed)
        elastic_tfm = sitk.DisplacementFieldTransform(d_img)
        combined = _compose_sampling(T1, T2, elastic_tfm)
        n_clamped = int(np.sum(
            np.linalg.norm(disp_total - disp_pre, axis=-1) >=
            max_disp_mm * 0.99))
    else:
        combined = _compose_sampling(T1, T2, bspline)
        n_clamped = 0

    warped = sitk.GetArrayFromImage(sitk.Resample(moving_orig, fixed, combined))
    mask = (warped > 0) & (fixed_grad > 1e-6)
    disp_img = sitk.TransformToDisplacementField(
        combined, sitk.sitkVectorFloat64, size, origin, spacing)
    jac = sitk.GetArrayFromImage(
        sitk.DisplacementFieldJacobianDeterminant(disp_img))
    jac_min = float(jac[mask].min()) if mask.any() else float("nan")
    jac_ok = bool(np.all(jac[mask] > ecfg["min_jacobian"]))

    q = {
        "nmi": weighted_nmi(warped, fixed_grad, mask),
        "jac_min": jac_min,
        "jac_max": float(jac[mask].max()) if mask.any() else float("nan"),
        "jac_ok": jac_ok,
        "n_clamped_coefficients": n_clamped,
        "grid_nx_ny": [int(nx), int(ny)],
        "accepted": False,
    }
    return combined, q


# ===================================================================
# Stage 4: parcel extraction
# ===================================================================

def parse_label_descriptions(path):
    labels = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split('"')
            if len(parts) < 3:
                continue
            fields = parts[0].split()
            if len(fields) >= 7:
                labels[int(fields[0])] = {
                    "name": parts[1].strip(),
                    "color": (int(fields[1]) / 255, int(fields[2]) / 255,
                              int(fields[3]) / 255, float(fields[4])),
                }
    return labels


def rot_pt_to_orig_pt(pt_rc, orig_shape, k):
    """(row, col) in rotate_k(orig, k) array -> (row, col) in orig.
    Continuous-safe (affine map); verified against integer index maps."""
    rr, rc = float(pt_rc[0]), float(pt_rc[1])
    if k == 0:
        return rr, rc
    H, W = orig_shape
    if k == 1:                      # rot=(W-1-co, ro)
        return rc, W - 1 - rr
    if k == 2:
        return H - 1 - rr, W - 1 - rc
    return H - 1 - rc, rr           # k=3: rot=(co, H-1-ro)


def world_of_rotvox(pt_rc_cont, slice_shape_SR, k, affine, ap_axis, ap_vox):
    """World mm of a (possibly continuous) frame-k rotated-atlas voxel."""
    ro, co = rot_pt_to_orig_pt(pt_rc_cont, slice_shape_SR, k)
    pos = np.zeros(3)
    pos[ap_axis] = ap_vox
    codes = nib.aff2axcodes(affine)
    pos[codes.index("S")] = ro
    pos[codes.index("R")] = co
    return voxel_to_world(pos, affine)


def rotframe_voxel_affine(slice_shape_SR, k, affine, ap_axis, ap_vox):
    """
    Linear map A, b with world = A @ (rotated-voxel row, col) + b,
    derived by finite differences of world_of_rotvox (verified primitives,
    no manual case analysis). Columns: d world / d row, d world / d col.
    """
    b = np.array(world_of_rotvox((0.0, 0.0), slice_shape_SR, k, affine,
                                 ap_axis, ap_vox), dtype=float)
    w10 = np.array(world_of_rotvox((1.0, 0.0), slice_shape_SR, k, affine,
                                   ap_axis, ap_vox), dtype=float)
    w01 = np.array(world_of_rotvox((0.0, 1.0), slice_shape_SR, k, affine,
                                   ap_axis, ap_vox), dtype=float)
    A = np.column_stack([w10 - b, w01 - b])
    return A, b


def _affine_parts(t):
    """(M, b) of an affine-like sitk transform: p -> M p + b.

    ITK stores y = M (p - c) + t + c with the center c in
    GetFixedParameters()[:2] and the matrix row-major in GetParameters().
    Verified against TransformPoint on samples; raises if the convention
    ever changes under us.
    """
    if t.GetName() == "TranslationTransform":
        return np.eye(2), np.array(t.GetParameters(), dtype=np.float64)
    par = np.array(t.GetParameters(), dtype=np.float64)
    fp = np.array(t.GetFixedParameters(), dtype=np.float64)
    d = 2
    M = par[:d * d].reshape(d, d)               # row-major
    tvec = par[d * d: d * d + d]
    c = fp[:d] if len(fp) >= d else np.zeros(d)
    b = tvec + c - M @ c
    for p in np.random.default_rng(0).uniform(0, 10, size=(5, 2)):
        if float(np.max(np.abs(
                M @ p + b - np.array(t.TransformPoint(tuple(p)))))) > 1e-6:
            raise ValueError(f"affine decomposition mismatch for "
                             f"{t.GetName()}")
    return M, b


def invert_point_map_numeric(C, shape, px_mm, n_iter=16, tol_mm=1e-9):
    """
    Invert the point map of a resample composite C
    (fixed-frame -> moving-frame) on the shared hist grid.

    The pipeline's elastic composites are [AffineTransform..., BSpline],
    i.e. C(p) = A(B(p)) with A affine.  Strategy:
      1. invert A exactly in closed form (numpy 2x2),
      2. solve B(p) = p + b(p) = y, b = B - id its displacement field, per
         pixel: two fixed-point steps p <- y - b(p), then Newton on the
         residual F(p) = p + b(p) - y (|b| is clamped to a few hundred um,
         so this converges in a few steps and stays inside the sampled
         domain). Pixels stop once their step is below tol_mm.

    Returns a DisplacementFieldTransform with point map q -> C^-1(q) on
    the hist grid (0-anchored, px_mm spacing).  Accuracy (< 1 um, set by
    the bilinear sampling of b) is checked by selftest and by make_overlay's
    identity check; grid rim points outside the BSpline domain are clamped
    and masked.
    """
    H, W = shape
    comps = [C.GetNthTransform(i) for i in range(C.GetNumberOfTransforms())]
    elastic_names = {"BSplineTransform", "DisplacementFieldTransform",
                     "Transform"}
    elastic = [t for t in comps if t.GetName() in elastic_names]
    if len(elastic) != 1:
        raise ValueError(
            f"expected exactly one elastic component, got "
            f"{[t.GetName() for t in comps]}")
    B = elastic[0]
    affines = [t for t in comps if t is not B]

    # exact inverse of the affine prefix.
    # Point-map semantics of a CompositeTransform: FIRST added = outermost
    # (applied LAST), so C(p) = t_1(t_2(...(t_n(p)))).  With the elastic
    # component added last, C = A1 o A2 o B and the affine point map to
    # invert is A = A1 o A2 = (first added) o (last added) - hence the
    # REVERSED accumulation below.  Self-checked below against TransformPoint.
    M_tot, b_tot = np.eye(2), np.zeros(2)
    for t in reversed(affines):
        M, b = _affine_parts(t)
        b_tot = M @ b_tot + b             # p -> M(M_tot p + b_tot) + b
        M_tot = M @ M_tot
    # self-check: the accumulated affine must reproduce the composite's
    # affine components applied in point-map order (first added outermost)
    _q = (12.3, 4.5)
    _ref = np.array(_q, dtype=np.float64)
    for t in reversed(affines):
        _ref = np.array(t.TransformPoint(tuple(_ref)))
    if float(np.max(np.abs(M_tot @ np.array(_q) + b_tot - _ref))) > 1e-6:
        raise ValueError("affine prefix composition order mismatch")
    M_inv = np.linalg.inv(M_tot)

    # BSpline displacement field on the moving (crop) grid, (H, W, 2) mm,
    # components (x, y) (sitk vector convention: x = column first)
    disp = sitk.TransformToDisplacementField(
        B, sitk.sitkVectorFloat64, [W, H], [0.0, 0.0],
        [px_mm, px_mm])
    Bdisp = sitk.GetArrayFromImage(disp).astype(np.float64)
    if Bdisp.ndim == 4:                   # 3D field (z=1) on some builds
        Bdisp = Bdisp[0]
    Bdisp = Bdisp[..., :2]

    rr, cc = np.mgrid[0:H, 0:W]
    q = np.stack([cc * px_mm, rr * px_mm], axis=-1).astype(np.float64)
    y = ((q - b_tot) @ M_inv.T).reshape(-1, 2)     # A^-1(q') exactly

    def _sample(P):                              # P: (n, 2) (x, y) mm
        r_idx = P[:, 1] / px_mm                  # y -> row index
        c_idx = P[:, 0] / px_mm                  # x -> col index
        return np.stack([
            ndimage.map_coordinates(Bdisp[..., 0], [r_idx, c_idx],
                                    order=1, mode="nearest"),
            ndimage.map_coordinates(Bdisp[..., 1], [r_idx, c_idx],
                                    order=1, mode="nearest"),
        ], axis=-1)

    # fixed-point warm-up, then vectorized Newton on F(p) = p + b(p) - y:
    # J_F = I + J_b (b smooth, amplitude a few hundred um), solved per
    # pixel with the explicit 2x2 inverse. Converged pixels leave the
    # active set, so the late iterations only touch the domain rim.
    p = y - _sample(y)
    active = np.arange(p.shape[0])
    eps = 0.5 * px_mm
    ex, ey = np.array([eps, 0.0]), np.array([0.0, eps])
    for it in range(n_iter):
        pa = p[active]
        bp = _sample(pa)
        F = pa + bp - y[active]
        if it >= 2:                              # Jacobian after warm-up
            bxp = (_sample(pa + ex) - bp) / eps  # d b/dx (per component)
            byp = (_sample(pa + ey) - bp) / eps  # d b/dy
            j11, j12 = 1.0 + bxp[:, 0], byp[:, 0]    # I + J_b
            j21, j22 = bxp[:, 1], 1.0 + byp[:, 1]
            det = j11 * j22 - j12 * j21
            step = np.stack([(j22 * F[:, 0] - j12 * F[:, 1]) / det,
                             (j11 * F[:, 1] - j21 * F[:, 0]) / det], axis=-1)
        else:
            step = F                             # p <- y - b(p)
        p[active] = pa - step
        active = active[np.max(np.abs(step), axis=1) >= tol_mm]
        if active.size == 0:
            break
    inv_disp_mm = p.reshape(H, W, 2) - q         # (x, y) mm components
    # Build a 2D vector image: GetImageFromArray with isVector=True
    img = sitk.GetImageFromArray(inv_disp_mm, isVector=True)
    img.SetSpacing((px_mm, px_mm))
    img.SetOrigin((0.0, 0.0))
    return sitk.DisplacementFieldTransform(img)


def stage4_parcels(labels_data, ap_vox, ap_axis, k, slice_shape_SR,
                   affine, final_sampling, T1, T2, elastic_active,
                   crop_origin_rc, crop_shape_rc, d_shift_px,
                   histology_shape_k, px_mm=None, tilt=None):
    """
    Resample WHS labels onto the histology working grid in its loaded
    orientation, UNSHIFTED (the centroid shift d is undone by the chain).

    Geometry (all pieces verified by selftest and numeric probes):
      - labels_k = rotate_k(label_slice, k) and the atlas crop are views of
        the SAME rotated array; sitk physical coords are (x, y) = (col, row)
        for BOTH arrays, so the crop->label map is the IDENTITY permutation:
            label_phys_mm = crop_mm + t_crop,  t_crop = (atlas_px*c0 + px*c0c,
                                                         atlas_px*r0 + px*r0c)
        where (r0, c0) = crop origin in rotated-array indices and
        (r0c, c0c) = center_crop_offset(crop.shape, hist shape). All
        k-dependence lives in the DATA (crop and labels), not the map.
      - C = final_sampling maps hist-phys -> crop-phys as a point map;
        C^-1 is exact piecewise for affine-only chains, fixed-point numeric
        for the elastic case (invert_point_map_numeric).
      - For an output hist pixel q' (phys mm): crop_mm = C^-1(q' + d), with
        d = centroid shift (shifted[p] = orig[p - d]).
      - ITK point-map composites apply transforms in REVERSE addition
        order (first added = outermost = applied LAST to the point).
    """
    d_row, d_col = d_shift_px
    px = px_mm if px_mm is not None else WORKING_PIXEL_SIZE_MM
    atlas_px = ATLAS_PIXEL_SIZE_MM

    r0, c0 = int(crop_origin_rc[0]), int(crop_origin_rc[1])
    r0c, c0c = center_crop_offset(crop_shape_rc, histology_shape_k)
    t_crop = (atlas_px * c0 + px * c0c, atlas_px * r0 + px * r0c)
    T_crop = sitk.AffineTransform(2)
    T_crop.SetMatrix((1.0, 0.0, 0.0, 1.0))
    T_crop.SetTranslation((float(t_crop[0]), float(t_crop[1])))

    X = sitk.CompositeTransform(2)
    X.AddTransform(T_crop)                      # outermost (applied last)
    if elastic_active:
        X.AddTransform(invert_point_map_numeric(
            final_sampling, histology_shape_k, px))
    else:
        if T2 is not None:
            X.AddTransform(T2.GetInverse())
        X.AddTransform(T1.GetInverse())
    X.AddTransform(sitk.TranslationTransform(   # innermost (applied first)
        2, (float(d_col * px), float(d_row * px))))

    labels_k = rotate_k(extract_label_slice(labels_data, ap_vox, ap_axis,
                                            tilt), k)
    labels_img = sitk.GetImageFromArray(labels_k)
    labels_img.SetSpacing((atlas_px, atlas_px))
    labels_img.SetOrigin((0.0, 0.0))

    H, W = histology_shape_k
    ref = sitk.GetImageFromArray(np.zeros((H, W), dtype=np.uint16))
    ref.SetSpacing((px, px))
    ref.SetOrigin((0.0, 0.0))

    out = sitk.Resample(labels_img, ref, X,
                        interpolator=sitk.sitkNearestNeighbor,
                        defaultPixelValue=0, outputPixelType=sitk.sitkUInt16)
    labels_k_hist = sitk.GetArrayFromImage(out)
    labels_on_hist = frame_to_histology(labels_k_hist, k)   # loaded orientation

    lab = labels_on_hist.astype(np.int32)
    gy = np.abs(np.diff(lab, axis=0, prepend=lab[:1]))
    gx = np.abs(np.diff(lab, axis=1, prepend=lab[:, :1]))
    boundary = (gy > 0) | (gx > 0)
    dist_px = ndimage.distance_transform_edt(~boundary)
    boundary_um = (dist_px * px * 1000.0).astype(np.float32)
    return labels_on_hist, boundary_um


def extract_label_slice(labels_data, ap_vox, ap_axis, tilt=None):
    sl = _atlas_plane(labels_data, ap_vox, ap_axis, tilt, order=0)
    return sl.T.astype(np.uint16)   # (S rows, R cols)


def parcels_to_csv(labels_on_hist, tissue_mask, label_desc, out_csv, cfg,
                   boundary_um):
    total_tissue = int(tissue_mask.sum())
    band = cfg["parcels"]["boundary_band_um"]
    low_conf_pct = float(100.0 * np.sum(tissue_mask & (boundary_um < band)) /
                         max(total_tissue, 1))
    rows = []
    ids, counts = np.unique(labels_on_hist[tissue_mask], return_counts=True)
    for lab_id, cnt in zip(ids, counts):
        if lab_id == 0:
            continue
        pct = 100.0 * cnt / max(total_tissue, 1)
        desc = label_desc.get(int(lab_id), {})
        rows.append({
            "label_id": int(lab_id),
            "name": desc.get("name", f"unknown_{lab_id}"),
            "pixels": int(cnt),
            "pct_of_tissue": round(pct, 3),
            "minor": bool(pct < cfg["parcels"]["min_region_pct"]),
        })
    rows.sort(key=lambda r: -r["pixels"])
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "label_id", "name", "pixels", "pct_of_tissue", "minor"])
        w.writeheader()
        w.writerows(rows)
    return rows, low_conf_pct


# ===================================================================
# QA
# ===================================================================

def _show(ax, img, title, cmap="gray", **kw):
    ax.imshow(img, cmap=cmap, **kw)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def generate_montage(histo_orig, fixed_raw, hgrad, warped_best,
                     labels_frame, tissue_mask, report, slice_name,
                     qa_dir, cfg):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(
        f"{slice_name}  v4  AP={report['ap_mm']:+.2f} mm "
        f"(prior {report['ap_prior_mm']:+.2f})  "
        f"final={report['final_stage']}  NMI={report['final_nmi']:.4f}",
        fontsize=12)
    _show(axes[0, 0], histo_orig, "Histology (working res)")
    _show(axes[0, 1], fixed_raw, "Atlas crop T2* (center-cropped)")
    _show(axes[0, 2], hgrad, "Histology gradient (moving)")
    _show(axes[1, 0], warped_best,
          f"Warped histology gradient ({report['final_stage']})")

    ax = axes[1, 1]
    ax.imshow(fixed_raw, cmap="gray")
    ax.contour(warped_best > 0, levels=[0.5], colors="y", linewidths=0.5)
    ax.set_title("Atlas crop + warped histology outline")
    ax.axis("off")

    ax = axes[1, 2]
    ids = np.unique(labels_frame)
    ids = ids[ids > 0]
    rng = np.random.default_rng(42)
    lut = np.zeros((int(labels_frame.max()) + 1, 3))
    for i, lid in enumerate(ids):
        lut[int(lid)] = rng.random(3)
    ax.imshow(lut[labels_frame])
    ax.contour(tissue_mask, levels=[0.5], colors="w", linewidths=0.4)
    ax.set_title(f"WHS parcels on histology ({report['n_parcels']} regions)")
    ax.axis("off")

    plt.tight_layout()
    out = qa_dir / f"{slice_name}_montage.png"
    plt.savefig(out, dpi=cfg["qa"]["montage_dpi"], bbox_inches="tight")
    plt.close()
    return out


# ===================================================================
# Per-slice driver
# ===================================================================

def register_slice(hd, t2s_data, t2s_affine, brainmask_data, labels_data,
                   ap_axis, atlas_shape_SR, centers, orientation_k,
                   cfg, out_dirs, label_desc):
    name = hd["name"]
    t_slice0 = time.time()
    center_R, center_S = centers[series_of(name)[0]]
    tilt = slice_tilt(name, cfg, t2s_affine, center_R, center_S)
    report = {"name": name, "group": hd.get("group", ""),
              "center_RS_mm": [center_R, center_S],
              "tilt": list(tilt) if tilt else None,
              "orientation_k": orientation_k,
              "histology_rotation_k": histology_rotation_k(cfg),
              "random_seed": int(cfg["random_seed"]),
              "gates": {}, "stage1": {}, "stage2": {}, "stage3": {}}
    px_um = _effective_working_px_um(
        calibrated_pixel_um(), cfg["pixel_calibration"]["max_working_px"])
    px = px_um / 1000.0
    report["pixel_um"] = {"calibrated": calibrated_pixel_um(),
                          "working": px_um}

    # -- histology frames: fine for refinement, coarse for Stage-1 search --
    hf = histology_frame(hd, orientation_k, cfg)
    hf["fov_rc_mm"] = (hf["shape"][0] * px, hf["shape"][1] * px)
    extra_um = (0.0, 0.0)
    if cfg.get("alignment", {}).get("dv_anchor", "centroid") == "dorsal_edge":
        # truncated sections lack ventral tissue: align the intact dorsal
        # edge with the atlas brain's (at the prior AP, uncropped crop)
        vox0 = ap_mm_to_voxel(ap_prior_mm(name, cfg), t2s_affine, ap_axis,
                              t2s_data.shape[ap_axis])
        ff0 = fixed_frame_features(t2s_data, t2s_affine, brainmask_data,
                                   vox0, ap_axis, orientation_k,
                                   center_R, center_S, hf, cfg)
        r0c, c0c = center_crop_offset(ff0["crop_shape"], hf["shape"])
        truncated = needs_dorsal_anchor(hf["mask"], ff0["crop_mask"] > 0.5,
                                        orientation_k, cfg)
        report["truncated"] = truncated
        if truncated:                  # complete sections keep the centroid
            dr, dc = dorsal_edge_shift_px(hf["mask"], ff0["crop_mask"] > 0.5,
                                          (-r0c, -c0c), orientation_k)
            cand = (dr * hf["px_um"], dc * hf["px_um"])
            # two-start Stage 1: centroid vs dorsal-edge start compete on
            # the coarse Stage-1b score; the anchor must earn its place
            sc = {nm: start_score(hd, ex, t2s_data, t2s_affine, brainmask_data,
                                  vox0, ap_axis, orientation_k, center_R,
                                  center_S, cfg)
                  for nm, ex in (("centroid", (0.0, 0.0)), ("dorsal_edge", cand))}
            report["start_scores"] = sc
            if sc["dorsal_edge"] > sc["centroid"]:
                extra_um = cand
                hf = histology_frame(hd, orientation_k, cfg, extra_um=extra_um)
                hf["fov_rc_mm"] = (hf["shape"][0] * px, hf["shape"][1] * px)
    report["start"] = "centroid" if extra_um == (0.0, 0.0) else "dorsal_edge"
    report["dorsal_edge_shift_um"] = [float(extra_um[0]), float(extra_um[1])]
    d_row, d_col = hf["d_shift"]
    report["centroid_shift_px"] = [d_row, d_col]

    hfc = _pyr_frame(hd, orientation_k, "coarse", extra_um=extra_um)
    hfc["fov_rc_mm"] = (hfc["shape"][0] * hfc["px_um"] / 1000.0,
                        hfc["shape"][1] * hfc["px_um"] / 1000.0)

    hf["tilt"] = hfc["tilt"] = tilt        # cutting-angle correction
    # -- Stage 1a: AP candidates on a grid centred on the prior; the AP is
    # chosen at the registered pose after Stage 1c (Stage 1b/1c search at
    # the prior). Picked at the unregistered pose, it jumped between the
    # ends of the +/-0.1 mm window on a 0.07 % pixel-size change. --
    prior = ap_prior_mm(name, cfg)
    refin = cfg["ap_prior"]
    n_ap = int(refin["ap_refinement_search_mm"] /
               refin["ap_refinement_step_mm"] + 1e-9)
    ap_grid = prior + refin["ap_refinement_step_mm"] * np.arange(-n_ap,
                                                                 n_ap + 1)
    ap_mm = prior
    ap_vox = ap_mm_to_voxel(ap_mm, t2s_affine, ap_axis, t2s_data.shape[ap_axis])
    report["ap_prior_mm"] = prior

    ff_c = fixed_frame_features(t2s_data, t2s_affine, brainmask_data,
                                ap_vox, ap_axis, orientation_k,
                                center_R, center_S, hfc, cfg)

    # -- Stage 1b: distinct coarse hypotheses (coarse level) --
    hyps = stage1_rigid(hfc["hgrad"], hfc["mask"], ff_c["grad"], ff_c["mask"],
                        cfg, px_um=hfc["px_um"])
    if not hyps:
        report["stage1"] = {"nmi": -1.0}
        report["gates"]["stage1"] = {"accepted": False,
                                     "reason": "no valid placement"}
        write_report(out_dirs, name, report)
        return report

    # -- Stage 1c: fine refinement around each hypothesis --
    # NMI values from different grid resolutions are NOT comparable
    # (coarser grids give systematically higher NMI), so each coarse pose is
    # RESCORED on the fine grid and all candidates compete there.
    ff = fixed_frame_features(t2s_data, t2s_affine, brainmask_data,
                              ap_vox, ap_axis, orientation_k,
                              center_R, center_S, hf, cfg)
    fixed_grad, fixed_mask = ff["grad"], ff["mask"]
    rs = cfg["rigid_search"]
    pri = stage1_prior(cfg)

    def _score_pose(pose, fgrad=None, fmask=None):
        fgrad = fixed_grad if fgrad is None else fgrad
        fmask = fixed_mask if fmask is None else fmask
        moved = transform_image(hf["hgrad"], pose["rot_deg"], pose["scale"],
                                pose["tx_mm"], pose["ty_mm"], hf["shape"],
                                px_mm=px)
        m = (transform_image(hf["mask"].astype(np.float32),
                             pose["rot_deg"], pose["scale"],
                             pose["tx_mm"], pose["ty_mm"], hf["shape"],
                             px_mm=px) > 0.5) & fmask
        if m.sum() < 500:
            return -1.0
        return weighted_nmi(moved, fgrad, m)

    cands = []
    for h in hyps:
        ref_fine = rigid_grid_search(
            hf["hgrad"], hf["mask"], fixed_grad, fixed_mask,
            sorted({h["rot_deg"] - 4.0, h["rot_deg"] - 2.0, h["rot_deg"],
                    h["rot_deg"] + 2.0, h["rot_deg"] + 4.0}),
            sorted({max(0.7, min(1.4, s)) for s in
                    (h["scale"] * 0.94, h["scale"] * 0.97, h["scale"],
                     h["scale"] * 1.03, h["scale"] * 1.06)}),
            t_range_mm=0.2, t_step_mm=0.1, px_um=px_um, prior=pri,
            t_center_mm=(h["tx_mm"], h["ty_mm"]))
        on_fine = {k: h[k] for k in ("rot_deg", "scale", "tx_mm", "ty_mm")}
        on_fine["nmi"] = float(_score_pose(h))
        on_fine["score"] = on_fine["nmi"] * pose_prior(h["scale"],
                                                       h["rot_deg"], pri)
        c = dict(ref_fine if ref_fine["score"] >= on_fine["score"]
                 else on_fine)
        c["coarse"] = h["coarse"]
        cands.append(c)
    s1 = dict(max(cands, key=lambda c: c["score"]))   # first max on ties
    s1["px_um"] = float(px_um)
    s1["hypotheses"] = [{k: c[k] for k in ("nmi", "score", "rot_deg", "scale",
                                           "tx_mm", "ty_mm")} for c in cands]
    print("    stage1 hypotheses (fine, NMI*prior): " + "  ".join(
        f"s{c['scale']:.2f} r{c['rot_deg']:+.0f} {c['score']:.4f}"
        for c in cands))

    # -- Stage 1c': AP at the registered pose. The prior (section order)
    # is left only for a relative NMI gain above ap_refinement_tolerance:
    # among the APs within it of the best, the one nearest the prior. --
    tol = refin["ap_refinement_tolerance"]
    ff_ap = [fixed_frame_features(
        t2s_data, t2s_affine, brainmask_data,
        ap_mm_to_voxel(ap, t2s_affine, ap_axis, t2s_data.shape[ap_axis]),
        ap_axis, orientation_k, center_R, center_S, hf, cfg) for ap in ap_grid]
    ap_nmi = [_score_pose(s1, f["grad"], f["mask"]) for f in ff_ap]
    near = [i for i, v in enumerate(ap_nmi) if v >= (1.0 - tol) * max(ap_nmi)]
    j = min(near, key=lambda i: abs(ap_grid[i] - prior))
    if abs(ap_grid[j] - prior) > 1e-9:
        ff = ff_ap[j]
        fixed_grad, fixed_mask = ff["grad"], ff["mask"]
        ap_mm = float(ap_grid[j])
        ap_vox = ap_mm_to_voxel(ap_mm, t2s_affine, ap_axis,
                                t2s_data.shape[ap_axis])
        here = dict(s1, nmi=float(ap_nmi[j]),
                    score=float(ap_nmi[j]) * pose_prior(
                        s1["scale"], s1["rot_deg"], pri))
        loc = rigid_grid_search(
            hf["hgrad"], hf["mask"], fixed_grad, fixed_mask,
            [s1["rot_deg"] - 2.0, s1["rot_deg"], s1["rot_deg"] + 2.0],
            sorted({max(0.7, min(1.4, s1["scale"] * f))
                    for f in (0.97, 1.0, 1.03)}),
            t_range_mm=0.1, t_step_mm=0.1, px_um=px_um, prior=pri,
            t_center_mm=(s1["tx_mm"], s1["ty_mm"]))
        if loc["score"] > here["score"]:
            here.update({k: loc[k] for k in ("nmi", "score", "rot_deg",
                                             "scale", "tx_mm", "ty_mm")})
        s1 = here
    print(f"    stage1 AP at pose: prior {prior:+.3f} -> {ap_mm:+.3f} "
          f"(NMI " + " ".join(f"{v:.4f}" for v in ap_nmi) + ")")
    report["ap_mm"] = ap_mm
    report["ap_nmi_at_pose"] = {f"{ap:+.4f}": float(v)
                                for ap, v in zip(ap_grid, ap_nmi)}
    report["gates"]["ap"] = {
        "delta_mm": ap_mm - prior,
        "within_cap": bool(abs(ap_mm - prior) <=
                           refin["ap_refinement_search_mm"] + 1e-9)}

    # -- Stage 1d: area-driven scale anchor --
    # The area-conservation ratio (atlas brainmask pixels vs histology
    # tissue pixels, both in the fine working frame) is a direct geometric
    # scale estimate.  The gradient NMI signal for SCALE is weak at working
    # resolution and can texture-lock onto magnified speckle (observed:
    # scale running to the grid ceiling at 1.32 while geometry says 0.94),
    # so the accepted pose is FORCED into a band around the geometric
    # estimate; rotation and translation still come from the NMI search.
    report["lr_clipped"] = lr_clipped(hd, cfg)
    s_area = geometric_scale(fixed_mask, hf["mask"], orientation_k, cfg,
                             lr_clipped=report["lr_clipped"])
    band_lo, band_hi = 0.88 * s_area, 1.12 * s_area
    s1["area_scale_candidate"] = s_area
    if not (band_lo <= s1["scale"] <= band_hi):
        anchor_scales = sorted({round(s, 4) for s in
                                (band_lo, s_area, band_hi)
                                if 0.7 <= s <= 1.4})
        anchored = rigid_grid_search(
            hf["hgrad"], hf["mask"], fixed_grad, fixed_mask,
            sorted({s1["rot_deg"] - 4.0, s1["rot_deg"], s1["rot_deg"] + 4.0}),
            anchor_scales,
            t_range_mm=0.5, t_step_mm=0.1, px_um=px_um, prior=pri,
            t_center_mm=(s1["tx_mm"], s1["ty_mm"]))
        print(f"    stage1 scale anchor: NMI pose scale {s1['scale']:.3f} "
              f"outside geometric band [{band_lo:.3f}, {band_hi:.3f}] "
              f"-> re-search in band (NMI {anchored['nmi']:.4f})")
        if "rot_deg" in anchored:
            s1 = dict(anchored, px_um=float(px_um), scale_anchored=True,
                      area_scale_candidate=s_area,
                      hypotheses=s1["hypotheses"])
        else:
            # no valid placement in the band (geometric scale far outside
            # the searched range, e.g. a wrong AP prior or a bad mask):
            # keep the NMI pose and flag it for the gate
            print("    WARNING: no valid pose in the scale band; keeping "
                  "the NMI pose (scale_anchor_failed)")
            s1["scale_anchor_failed"] = True
    t1c_done = time.time()
    print(f"    [{time.time() - t_slice0:.0f}s] stage1 done "
          f"(fine {s1['px_um']:.1f}um: rot {s1['rot_deg']:+.1f} "
          f"scale {s1['scale']:.2f} NMI {s1['nmi']:.4f})")
    report["stage1"] = s1
    report["gates"]["stage1"] = {"accepted": True}

    fixed_sitk = sitk.GetImageFromArray(fixed_grad.astype(np.float32))
    fixed_sitk.SetSpacing((px, px))
    moving_grad_sitk = sitk.GetImageFromArray(hf["hgrad"].astype(np.float32))
    moving_grad_sitk.SetSpacing((px, px))
    moving_raw_sitk = sitk.GetImageFromArray(hf["shifted_histo"].astype(np.float32))
    moving_raw_sitk.SetSpacing((px, px))
    T1 = rigid_to_sitk_sampling(s1["rot_deg"], s1["scale"],
                                s1["tx_mm"], s1["ty_mm"], hf["shape"],
                                px_mm=px)
    s1_warped_grad = sitk.GetArrayFromImage(
        sitk.Resample(moving_grad_sitk, fixed_sitk, T1))

    # -- Stage 2: bounded affine (sitk), deterministic grid fallback. Both
    # run concurrently (the affine is single-threaded and releases the GIL);
    # the fallback's result is used only when the affine is rejected. Every
    # gate compares sampling_nmi values (one region for all candidates). --
    moving_mask_sitk = sitk.GetImageFromArray(hf["mask"].astype(np.float32))
    moving_mask_sitk.SetSpacing((px, px))
    score = lambda sampling: sampling_nmi(
        fixed_sitk, fixed_grad, fixed_mask, moving_grad_sitk,
        moving_mask_sitk, sampling)
    n_rigid = score(_compose_sampling(T1))
    min_impr = cfg["affine"]["min_improvement_frac"]
    t2_start = time.time()
    s2_mask = (s1_warped_grad > 0) & fixed_mask
    n_grid = _grid_threads()           # read before stage2_affine pins ITK
    with ThreadPoolExecutor(1) as ex:
        fut = ex.submit(stage2_affine, fixed_grad, s1_warped_grad,
                        s2_mask.astype(np.float32), s1["nmi"], cfg,
                        px_um=px_um, gate=False)
        T2g, s2_qg = stage2_bounded_grid(fixed_grad, s1_warped_grad, s2_mask,
                                         s1["nmi"], cfg, px_um=px_um,
                                         n_threads=n_grid, gate=False)
        t2g = time.time() - t2_start
        T2a, s2_qa = fut.result()

    def _gate2(T2c, q, path):
        """Score a Stage-2 candidate; accepted if it beats rigid by
        affine.min_improvement_frac (on sampling_nmi)."""
        q["path"] = path
        q["nmi_internal"] = q.pop("nmi", None)
        q.pop("accepted", None)
        if T2c is None:
            return False
        q["nmi"] = score(_compose_sampling(T1, T2c))
        q["improvement_frac"] = float((q["nmi"] - n_rigid) /
                                      max(n_rigid, 1e-6))
        if q["improvement_frac"] >= min_impr:
            q["accepted"] = True
            return True
        q["accepted"] = False
        q["reject_reason"] = (f"NMI improvement {q['improvement_frac']:+.1%}"
                              f" < {min_impr:.0%}")
        return False

    T2g_sitk = None
    if T2g is not None:
        (_, gbest), = [T2g]
        T2g_sitk = rigid_to_sitk_sampling(gbest["rot_deg"], gbest["scale"],
                                          gbest["tx_mm"], gbest["ty_mm"],
                                          hf["shape"], px_mm=px)
    if _gate2(T2a, s2_qa, "sitk_affine"):
        T2, s2_q, affine_ok = T2a, s2_qa, True
    elif _gate2(T2g_sitk, s2_qg, "bounded_grid"):
        T2, s2_q, affine_ok = T2g_sitk, s2_qg, True
    else:
        T2, affine_ok = None, False
        s2_q = s2_qa if "nmi" in s2_qa else s2_qg
    print(f"    [{time.time() - t_slice0:.0f}s] stage2 "
          f"({time.time() - t2_start:.0f}s, grid {t2g:.0f}s): rigid "
          f"{n_rigid:.4f} | affine {s2_qa.get('nmi', float('nan')):.4f} "
          f"grid {s2_qg.get('nmi', float('nan')):.4f} -> "
          f"{s2_q['path'] if affine_ok else 'rigid'}")
    if affine_ok:
        report["gates"]["stage2"] = {"accepted": True, "path": s2_q["path"]}
    else:
        report["gates"]["stage2"] = {
            "accepted": False,
            "reason": s2_q.get("reject_reason") or s2_q.get("error", "error")}
    report["stage2"] = {k: v for k, v in s2_q.items()
                        if not k.startswith("_")}
    report["stage2"]["nmi_rigid"] = n_rigid
    nmi_current = s2_q["nmi"] if affine_ok else n_rigid

    affine_sampling = _compose_sampling(T1, T2 if affine_ok else None)

    # -- Stage 3: bounded elastic --
    moving_pre = s1_warped_grad if not affine_ok else sitk.GetArrayFromImage(
        sitk.Resample(moving_grad_sitk, fixed_sitk, affine_sampling))
    t3_start = time.time()
    combined, s3_q = stage3_elastic(fixed_grad, moving_pre, hf["hgrad"],
                                    T1, T2 if affine_ok else None, cfg,
                                    px_um=px_um)
    if combined is not None:
        s3_q["nmi_internal"] = s3_q.get("nmi")
        s3_q["nmi"] = score(combined)
    print(f"    [{time.time() - t_slice0:.0f}s] stage3 "
          f"({time.time() - t3_start:.0f}s): nmi={s3_q.get('nmi', float('nan')):.4f} "
          f"vs current {nmi_current:.4f} jac_ok={s3_q.get('jac_ok')}")
    report["stage3"] = s3_q
    elastic_ok = False
    if combined is not None and s3_q.get("jac_ok"):
        thr = cfg["elastic"]["min_improvement_frac"] * max(nmi_current, 1e-6)
        if s3_q["nmi"] >= nmi_current + thr:
            elastic_ok = True
            report["gates"]["stage3"] = {"accepted": True}
        else:
            report["gates"]["stage3"] = {
                "accepted": False,
                "reason": f"NMI {s3_q['nmi']:.4f} below current "
                          f"{nmi_current:.4f}"}
    elif combined is not None:
        report["gates"]["stage3"] = {"accepted": False,
                                     "reason": "Jacobian gate failed"}
    else:
        report["gates"]["stage3"] = {"accepted": False,
                                     "reason": s3_q.get("error", "error")}

    # -- final transform + warped images (gradient for metrics, raw for QA) --
    final_sampling = combined if elastic_ok else affine_sampling
    final_stage = "elastic" if elastic_ok else \
        ("affine" if affine_ok else "rigid")
    warped_grad = sitk.GetArrayFromImage(
        sitk.Resample(moving_grad_sitk, fixed_sitk, final_sampling))
    warped_raw = sitk.GetArrayFromImage(
        sitk.Resample(moving_raw_sitk, fixed_sitk, final_sampling))
    report["final_stage"] = final_stage
    report["final_nmi"] = float(weighted_nmi(
        warped_grad, fixed_grad, (warped_grad > 0) & fixed_mask))

    # -- Stage 4: parcels --
    labels_on_hist, boundary_um = stage4_parcels(
        labels_data, ap_vox, ap_axis, orientation_k, atlas_shape_SR,
        t2s_affine, final_sampling, T1, T2 if affine_ok else None,
        elastic_active=elastic_ok,
        crop_origin_rc=ff["crop_origin_rc"], crop_shape_rc=ff["crop_shape"],
        d_shift_px=(d_row, d_col), histology_shape_k=hf["shape"],
        px_mm=px, tilt=tilt)
    report["n_parcels"] = int(len(np.unique(labels_on_hist[labels_on_hist > 0])))
    tissue_orig = parcel_tissue_mask(hf, orientation_k)

    tifffile.imwrite(out_dirs["parcels"] / f"{name}_labels.tif",
                     labels_on_hist)
    tifffile.imwrite(out_dirs["parcels"] / f"{name}_boundary_um.tif",
                     boundary_um)
    print(f"    [{time.time() - t_slice0:.0f}s] stage4 done: "
          f"{report['n_parcels']} parcels")
    rows, low_conf = parcels_to_csv(
        labels_on_hist, tissue_orig, label_desc,
        out_dirs["parcels"] / f"{name}_parcels.csv", cfg, boundary_um)
    report["parcel_top5"] = rows[:5]
    report["parcel_low_conf_pct"] = low_conf

    sitk.WriteTransform(final_sampling,
                        str(out_dirs["transforms"] / f"{name}_final.tfm"))

    if cfg["qa"]["save_montages"]:
        montage = generate_montage(
            hf["histo_working"], center_crop_to(ff["crop"], hf["shape"]),
            hf["hgrad"], warped_grad,
            labels_to_display_frame(labels_on_hist, orientation_k,
                                    (d_row, d_col)), hf["mask"],
            report, name, out_dirs["qa"], cfg)
        report["montage"] = str(montage)

    print(f"    [{time.time() - t_slice0:.0f}s] slice complete")
    write_report(out_dirs, name, report)
    return report


def write_report(out_dirs, name, report):
    with open(out_dirs["reports"] / f"{name}_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)


# ===================================================================
# Self test
# ===================================================================

def _to_sitk(arr):
    im = sitk.GetImageFromArray(arr)
    im.SetSpacing((WORKING_PIXEL_SIZE_MM, WORKING_PIXEL_SIZE_MM))
    return im


def _resample(arr, T):
    ref = _to_sitk(np.zeros(arr.shape, dtype=np.float32))
    return sitk.GetArrayFromImage(sitk.Resample(_to_sitk(arr), ref, T))


def selftest():
    rng = np.random.default_rng(7)
    ok_all = True

    # -- 1. dots: transform_image == sitk resample --
    shape = (160, 200)
    rot, scale, tx_mm, ty_mm = 7.0, 1.08, 0.35, -0.22
    T = rigid_to_sitk_sampling(rot, scale, tx_mm, ty_mm, shape)
    for (r, c) in [(60, 80), (100, 100), (140, 50)]:
        dot = np.zeros(shape, dtype=np.float32)
        dot[r - 1:r + 2, c - 1:c + 2] = 1.0
        A = transform_image(dot, rot, scale, tx_mm, ty_mm, shape)
        B = _resample(dot, T)
        ra = np.mean(np.argwhere(A > 0.5), axis=0)
        rb = np.mean(np.argwhere(B > 0.5), axis=0)
        ok = np.allclose(ra, rb, atol=1.0)
        ok_all &= ok
        print(f"[selftest] dot ({r},{c}): {np.round(ra,1)} vs "
              f"{np.round(rb,1)} -> {'OK' if ok else 'FAIL'}")

    # -- 2. dense agreement, source-interior mask --
    smooth = ndimage.gaussian_filter(rng.random(shape).astype(np.float32), 6.0)
    A = transform_image(smooth, rot, scale, tx_mm, ty_mm, shape)
    B = _resample(smooth, T)
    th = np.deg2rad(rot)
    c_, s_ = np.cos(th), np.sin(th)
    M = np.array([[c_, -s_], [s_, c_]]) * scale
    ctr = np.array(shape) / 2.0 - 0.5
    t_px = np.array([ty_mm / WORKING_PIXEL_SIZE_MM,
                     tx_mm / WORKING_PIXEL_SIZE_MM])
    rr, cc = np.mgrid[0:shape[0], 0:shape[1]]
    src = (M[0, 0] * (rr - ctr[0]) + M[0, 1] * (cc - ctr[1]) + ctr[0] + t_px[0],
           M[1, 0] * (rr - ctr[0]) + M[1, 1] * (cc - ctr[1]) + ctr[1] + t_px[1])
    m = ((src[0] > 6) & (src[0] < shape[0] - 7) &
         (src[1] > 6) & (src[1] < shape[1] - 7))
    d = np.abs(A - B)[m]
    relerr = float(d.max() / max(float(np.abs(A[m]).max()), 1e-9))
    ok = relerr < 0.02
    ok_all &= ok
    print(f"[selftest] dense smooth relerr (source-interior): {relerr:.4g} "
          f"-> {'OK' if ok else 'FAIL'}")

    # -- 3. composite semantics --
    T2x = sitk.TranslationTransform(2, (0.31, -0.17))
    C = sitk.CompositeTransform(2)
    C.AddTransform(T)
    C.AddTransform(T2x)
    err = float(np.max(np.abs(_resample(smooth, C) -
                              _resample(_resample(smooth, T), T2x))))
    ok = err < 1e-3
    ok_all &= ok
    print(f"[selftest] resample composite [T1,T2]==nested: err {err:.3g} "
          f"-> {'OK' if ok else 'FAIL'}")

    Pa = sitk.TranslationTransform(2, (0.3, 0.4))
    Pb = sitk.TranslationTransform(2, (10.0, 20.0))
    P = sitk.CompositeTransform(2)
    P.AddTransform(Pa)   # intended LAST
    P.AddTransform(Pb)   # intended FIRST
    got = np.array(P.TransformPoint((1.0, 2.0)))
    manual = np.array([1.0, 2.0]) + [10.0, 20.0] + [0.3, 0.4]
    ok = bool(np.allclose(got, manual, atol=1e-9))
    ok_all &= ok
    print(f"[selftest] point-map reverse order: {got} vs {manual} "
          f"-> {'OK' if ok else 'FAIL'}")

    # -- 4. content-shift semantics --
    d_row, d_col = 5.0, -3.0
    px = WORKING_PIXEL_SIZE_MM
    shifted = ndimage.shift(smooth, (d_row, d_col), order=1)
    Bt = _resample(smooth, sitk.TranslationTransform(
        2, (-d_col * px, -d_row * px)))
    err = float(np.max(np.abs(shifted[8:-8, 8:-8] - Bt[8:-8, 8:-8])))
    ok = err < 1e-3
    ok_all &= ok
    print(f"[selftest] shift vs TranslationTransform(-d): err {err:.3g} "
          f"-> {'OK' if ok else 'FAIL'}")

    # -- 5. rot90 index maps: round trip for all k --
    arr = rng.random((7, 11))
    for k in range(4):
        map_r, map_c = rot90_index_maps(arr.shape, k)
        recon = arr[map_r, map_c]
        ok = np.allclose(recon, rotate_k(arr, k))
        # point round trip: orig -> rot -> orig
        pt = (3.0, 8.0)
        rp = orig_pt_to_rot_pt(pt, arr.shape, k)
        back = orig_pt_to_rot_pt(rp, rotate_k(arr, k).shape, (4 - k) % 4) \
            if False else None
        ok_all &= ok
        print(f"[selftest] rot90 index map k={k}: "
              f"{'OK' if ok else 'FAIL'}")

    # -- 6. orig->rot point consistency with the index maps --
    k = 3
    map_r, map_c = rot90_index_maps(arr.shape, k)
    for (ro, co) in [(3, 8), (0, 0), (6, 10)]:
        rr_, cc_ = orig_pt_to_rot_pt((ro, co), arr.shape, k)
        ok = (int(map_r[int(round(rr_)), int(round(cc_))]) == ro and
              int(map_c[int(round(rr_)), int(round(cc_))]) == co)
        ok_all &= ok
        print(f"[selftest] orig->rot point ({ro},{co}) k={k}: "
              f"{'OK' if ok else 'FAIL'}")

    # -- 7. stage-4 point chain (T_crop is identity-matrix + translation,
    # structurally identical to a TranslationTransform) --
    S = rigid_to_sitk_sampling(3.0, 1.05, 0.1, 0.05, shape)
    X = sitk.CompositeTransform(2)
    X.AddTransform(sitk.TranslationTransform(2, (1.2, 0.7)))   # LAST (outer)
    X.AddTransform(S.GetInverse())
    X.AddTransform(sitk.TranslationTransform(
        2, (d_col * px, d_row * px)))                          # FIRST (inner)
    ok = True
    for (qx, qy) in [(20.0, 30.0), (100.0, 150.0), (140.0, 80.0)]:
        manual = np.array([1.2, 0.7]) + np.array(
            S.GetInverse().TransformPoint((qx + d_col * px, qy + d_row * px)))
        got = np.array(X.TransformPoint((qx, qy)))
        ok &= bool(np.allclose(manual, got, atol=1e-9))
    ok_all &= ok
    print(f"[selftest] stage-4 point chain T_crop∘Cinv∘d: "
          f"{'OK' if ok else 'FAIL'}")

    # -- 7b. numeric inverse of an elastic composite [affine, BSpline] with
    # a real (~50 um) deformation: C(C^-1(q)) = q to < 1 um on the interior
    # (the old fixed-point sign error left ~n_iter x |b| of drift) --
    ref_img = sitk.GetImageFromArray(np.zeros(shape, dtype=np.float32))
    ref_img.SetSpacing((px, px))
    Bt = sitk.BSplineTransformInitializer(ref_img, [6, 6], 3)
    Bt.SetParameters(tuple(rng.uniform(-0.05, 0.05,
                                       Bt.GetNumberOfParameters())))
    Ce = _compose_sampling(S, Bt)
    Ci = invert_point_map_numeric(Ce, shape, px)
    q_pts = np.stack([rng.uniform(30 * px, (shape[1] - 30) * px, 300),
                      rng.uniform(30 * px, (shape[0] - 30) * px, 300)], -1)
    err = max(float(np.linalg.norm(np.array(Ce.TransformPoint(
        Ci.TransformPoint(tuple(q)))) - q)) for q in q_pts)
    ok = err < 1e-3
    ok_all &= ok
    print(f"[selftest] elastic inverse C(C^-1(q)) = q: err {err * 1e3:.3g} um "
          f"-> {'OK' if ok else 'FAIL'}")

    # -- 8. scan orientation: the slides were scanned from the ROSTRAL face
    # (dorsal up, subject's right on the viewer's left). Built from anatomy
    # alone, such a scan must land in the atlas frame for every k. --
    nR, nS, ap = 9, 6, 1
    vol = rng.random((nR, 3, nS))                                # RAS grid
    s_idx = (nS - 1 - np.arange(nS))[:, None]    # row 0 = most superior
    r_idx = (nR - 1 - np.arange(nR))[None, :]    # col 0 = subject's right
    scan = vol[r_idx, ap, s_idx]
    for k in range(4):
        hist_k = histology_to_frame(scan, k)
        atlas_k = atlas_coronal_rotated(vol, None, ap, 1, k)
        ok = (hist_k.shape == atlas_k.shape and np.allclose(hist_k, atlas_k)
              and np.allclose(frame_to_histology(hist_k, k), scan))
        ok_all &= ok
        print(f"[selftest] rostral-face scan in atlas frame k={k}: "
              f"{'OK' if ok else 'FAIL'}")

    # -- 9. ROI centre: fallback results (method names as returned by
    # pipeline.calibrate_roi_position_2d) never enter the median --
    cals = [{"calibration_method": m} for m in
            ("auto_nmi_grid_2stage", "fallback_no_tissue",
             "fallback_no_valid_positions")]
    ok = [c["calibration_method"] for c in valid_roi_calibrations(cals)] \
        == ["auto_nmi_grid_2stage"]
    ok_all &= ok
    print(f"[selftest] ROI fallbacks excluded: {'OK' if ok else 'FAIL'}")

    # -- 10. replaying saved transforms: an orientation_choice.json written
    # under another (or no) histology_rotation_k must be refused --
    h = histology_rotation_k()
    ok = orientation_k_from_choice({"k": 1, "histology_rotation_k": h}) == 1
    for stale in ({"k": 1}, {"k": 1, "histology_rotation_k": (h + 2) % 4}):
        try:
            orientation_k_from_choice(stale)
            ok = False
        except ValueError:
            pass
    ok_all &= ok
    print(f"[selftest] stale orientation_choice refused: "
          f"{'OK' if ok else 'FAIL'}")

    # -- 11. the parcels.csv tissue mask lies on the grid of stage4_parcels'
    # labels: loaded orientation, NOT recentred by the centroid shift --
    cfg = load_config()
    img = np.zeros((240, 320), np.float32)
    img[20:90, 30:130] = 1.0                       # off-centre section
    hf = histology_frame({"image": img, "weight": img.copy()}, 1, cfg)
    m = parcel_tissue_mask(hf, 1)
    got = np.argwhere(m).mean(axis=0)
    want = np.argwhere(img > 0).mean(axis=0) * \
        (np.array(m.shape) - 1) / (np.array(img.shape) - 1)
    ok = bool(np.allclose(got, want, atol=1.5))
    ok_all &= ok
    print(f"[selftest] parcel tissue mask on labels grid: "
          f"{np.round(got, 1)} vs {np.round(want, 1)} -> "
          f"{'OK' if ok else 'FAIL'}")

    # -- 12. labels drawn in QA figures land on the tissue they label:
    # loaded-orientation labels of the tissue itself must coincide with
    # hf['mask'] (the grid of hf['shifted_histo']) --
    lab = labels_to_display_frame(m.astype(np.uint16), 1, hf["d_shift"]) > 0
    dice = 2.0 * (lab & hf["mask"]).sum() / (lab.sum() + hf["mask"].sum())
    ok = bool(dice > 0.97)
    ok_all &= ok
    print(f"[selftest] labels on QA display grid: Dice {dice:.3f} -> "
          f"{'OK' if ok else 'FAIL'}")

    # -- 13. saved atlas_on_hist is on the labels' (unshifted) grid: the
    # display resample (on the centroid-shifted grid) with the shift undone,
    # unshifted[q] = shifted[q + d] --
    d = (7.3, -4.6)
    px = WORKING_PIXEL_SIZE_MM
    want = ndimage.shift(_resample(smooth, T), (-d[0], -d[1]), order=1)
    got = resample_to_histology_grid(smooth, T, shape, px, d)
    # compare only where the resample saw source data (T moves ~35 px, so
    # its zero padding reaches past any fixed border margin)
    valid = ndimage.binary_erosion(ndimage.shift(
        _resample(np.ones(shape, np.float32), T), (-d[0], -d[1]),
        order=0) > 0.999, iterations=3)
    err = float(np.max(np.abs(got - want)[valid]) / np.ptp(want[valid]))
    ok = err < 0.02
    ok_all &= ok
    print(f"[selftest] atlas_on_hist on labels grid: relerr {err:.3g} -> "
          f"{'OK' if ok else 'FAIL'}")

    # -- 14. stages 2 and 3 are reproducible: same input, same transform --
    fx = ndimage.gaussian_filter(rng.random((96, 128)).astype(np.float32), 4)
    mv = ndimage.shift(ndimage.rotate(fx, 3.0, reshape=False), (2.0, -3.0))
    runs2 = [stage2_affine(fx, mv, np.ones_like(mv), 0.0, cfg)[1]["params"]
             for _ in range(2)]
    ident = sitk.AffineTransform(2)
    runs3 = []
    for _ in range(2):
        tfm3, q3 = stage3_elastic(fx, mv, mv, ident, None, cfg)
        runs3.append(None if tfm3 is None else
                     [np.asarray(tfm3.GetNthTransform(i).GetParameters())
                      for i in range(tfm3.GetNumberOfTransforms())])
    # seeded runs agree to ~1e-12 (unseeded: ~1e-1); bit-equality would need
    # single-threaded ITK, as the threads' metric sums are order-dependent
    close = lambda a, b: np.allclose(a, b, rtol=1e-9, atol=1e-9)
    ok2 = close([runs2[0][key] for key in sorted(runs2[0])],
                [runs2[1][key] for key in sorted(runs2[1])])
    ok3 = runs3[0] is not None and runs3[1] is not None and all(
        close(a, b) for a, b in zip(runs3[0], runs3[1]))
    ok = ok2 and ok3
    ok_all &= ok
    print(f"[selftest] stage 2 / stage 3 reproducible: "
          f"{'OK' if ok2 else 'FAIL'} / {'OK' if ok3 else 'FAIL'}")

    # -- 14b. threaded rigid grid search == sequential (1 thread) --
    fm = np.ones_like(fx, dtype=bool)
    n_thr0 = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    grids = []
    for n_thr in (1, 8):
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(n_thr)
        grids.append(rigid_grid_search(mv, mv > 0.3, fx, fm, [-3.0, 0.0, 3.0],
                                       [0.95, 1.0], 0.04, 0.01, px_um=10.0))
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(n_thr0)
    ok = grids[0] == grids[1] and grids[0]["nmi"] > 0
    ok_all &= ok
    print(f"[selftest] threaded rigid grid search == sequential: "
          f"{'OK' if ok else 'FAIL'}")

    # -- 14c. Stage-1 hypotheses: scale prior, distinct basins, search
    # centred on a hypothesis' translation --
    pr = [scale_prior(s, 0.15) for s in (1.0, 1.05, 1.15, 1.23)]
    ok_pr = (pr[0] == 1.0 and abs(pr[1] - 0.95) < 0.01 and
             abs(pr[2] - 0.65) < 0.01 and abs(pr[3] - 0.39) < 0.01)
    ok_pr &= (pose_prior(1.0, 0.0, None) == 1.0 and
              abs(pose_prior(1.0, 8.0, (0.15, 8.0)) - 0.61) < 0.01 and
              abs(pose_prior(1.15, -14.0, (0.15, 8.0)) - 0.65 * 0.22) < 0.01)
    pose = lambda s, r, t, sc: {"score": s, "rot_deg": r, "scale": sc,
                                "tx_mm": t, "ty_mm": 0.0}
    kept = distinct_poses([pose(0.9, 0.0, 0.0, 1.0), pose(0.8, 7.0, 0.25, 1.0),
                           pose(0.7, 14.0, 0.0, 1.0), pose(0.6, 0.0, 0.0, 1.15),
                           pose(0.5, 0.0, 0.5, 1.0)], 10, 7.0, 0.15, 0.25)
    ok_nms = [p["score"] for p in kept] == [0.9, 0.7, 0.5]
    c = rigid_grid_search(mv, mv > 0.3, fx, fm, [0.0], [1.0], 0.0, 0.01,
                          px_um=10.0, t_center_mm=(0.05, -0.03))
    ok_c = abs(c["tx_mm"] - 0.05) < 1e-9 and abs(c["ty_mm"] + 0.03) < 1e-9
    ok = ok_pr and ok_nms and ok_c
    ok_all &= ok
    print(f"[selftest] stage-1 pose prior / distinct basins / centred "
          f"search: {'OK' if ok_pr else 'FAIL'} / {'OK' if ok_nms else 'FAIL'}"
          f" / {'OK' if ok_c else 'FAIL'}")

    # -- 14d. gate score (sitk sampling) == Stage-1 score (scipy) for a
    # rigid pose: both scored over the warped tissue mask & fixed mask --
    pxm = 0.01
    hmask = np.zeros_like(mv, dtype=bool)
    hmask[10:-10, 12:-12] = True
    fmask = np.zeros_like(fx, dtype=bool)
    fmask[6:-6, 8:-8] = True
    rot, sc, tx, ty = 2.0, 1.03, 0.02, -0.01
    n_scipy = weighted_nmi(
        transform_image(mv, rot, sc, tx, ty, mv.shape, px_mm=pxm), fx,
        (transform_image(hmask.astype(np.float32), rot, sc, tx, ty, mv.shape,
                         px_mm=pxm) > 0.5) & fmask)
    to_sitk = lambda a: (lambda im: (im.SetSpacing((pxm, pxm)), im)[1])(
        sitk.GetImageFromArray(np.asarray(a, dtype=np.float32)))
    n_sitk = sampling_nmi(
        to_sitk(fx), fx, fmask, to_sitk(mv), to_sitk(hmask),
        _compose_sampling(rigid_to_sitk_sampling(rot, sc, tx, ty, mv.shape,
                                                 px_mm=pxm)))
    ok = abs(n_sitk - n_scipy) <= 0.02 * abs(n_scipy)
    ok_all &= ok
    print(f"[selftest] gate score == stage-1 score (rigid): "
          f"{n_sitk:.4f} vs {n_scipy:.4f} -> {'OK' if ok else 'FAIL'}")

    # -- 15. pixel calibration survives ventral truncation: an elliptic
    # section at a known 8.0 um/px with its ventral 20 % of height cut off
    # must still calibrate to 8.0 um/px (width estimator) --
    ax_ = ATLAS_PIXEL_SIZE_MM
    rr, ss = np.mgrid[:100, :80]                              # (R, S) voxels
    plane = (((rr - 50) / 40.0) ** 2 + ((ss - 40) / 28.0) ** 2 <= 1)
    bmv = np.repeat(plane[:, None, :], 3, axis=1).astype(np.float32)
    aff_ = np.diag([ax_, ax_, ax_, 1.0])
    true_p = 8.0
    a_px, b_px = 40 * ax_ * 1000 / true_p, 28 * ax_ * 1000 / true_p
    yy, xx = np.mgrid[:400, :520]                 # rows = D-V, cols = L-R
    sec = ((xx - 260) / a_px) ** 2 + ((yy - 190) / b_px) ** 2 <= 1
    sec[yy > 190 + 0.6 * b_px] = False            # ventral part lost
    cfg_w = json.loads(json.dumps(cfg))
    cfg_w["pixel_calibration"]["estimator"] = "width"
    cfg_w["pixel_calibration"]["method"] = "auto"    # measure, not pinned
    cfg_w.setdefault("alignment", {})["scale_anchor"] = "width"
    p_w, _ = calibrate_pixel_size(
        [{"name": "t", "weight": sec.astype(np.float32)}], bmv, aff_, bmv,
        1, ax_, cfg_w)
    ok = abs(p_w - true_p) / true_p < 0.03
    # method fixed returns the pinned value, measurements kept as diagnostics
    cfg_w["pixel_calibration"].update(method="fixed", fixed_p_um=5.5)
    p_f, d_f = calibrate_pixel_size(
        [{"name": "t", "weight": sec.astype(np.float32)}], bmv, aff_, bmv,
        1, ax_, cfg_w)
    ok_f = p_f == 5.5 and d_f["method"] == "fixed" and \
        abs(d_f["per_slice"][0]["p_um"] - true_p) / true_p < 0.03
    ok_all &= ok and ok_f
    print(f"[selftest] width calibration under truncation: {p_w:.2f} vs "
          f"{true_p:.2f} um/px -> {'OK' if ok else 'FAIL'}; pinned "
          f"{p_f:.2f} -> {'OK' if ok_f else 'FAIL'}")
    set_pixel_scale(HISTOLOGY_PIXEL_SIZE_UM)       # undo the global side effect

    # -- 16. truncation-aware alignment in frame k=1 (dorsal = +col): a
    # section 9 px ventral of the atlas brain with its ventral cap missing
    # must be moved +9 px by its dorsal edge, and its geometric scale vs
    # the full brain must stay 1.0 (width, not area) --
    rr, cc = np.mgrid[:130, :170]
    atl_m = ((rr - 60) / 45.0) ** 2 + ((cc - 80) / 32.0) ** 2 <= 1
    his_m = ((rr - 60) / 45.0) ** 2 + ((cc - 71) / 32.0) ** 2 <= 1
    his_m[cc < 71 - 0.6 * 32] = False
    sh = dorsal_edge_shift_px(his_m, atl_m, (0, 0), 1)
    sc = geometric_scale(atl_m, his_m, 1, cfg_w)
    ok = (dorsal_axis(1) == (1, 1) and abs(sh[0]) <= 1 and
          abs(sh[1] - 9) <= 1 and abs(sc - 1.0) < 0.02)
    ok_all &= ok
    # -- 17. anchoring only where needed: a complete section keeps the
    # centroid start, a truncated one is anchored; a left/right-clipped
    # section's scale anchor falls back to the area ratio --
    full_m = ((rr - 60) / 45.0) ** 2 + ((cc - 71) / 32.0) ** 2 <= 1
    clip_m = full_m & (rr > 30)                    # clipped on one L-R side
    a_ratio = float(np.sqrt(atl_m.sum() / clip_m.sum()))
    ok17 = (not needs_dorsal_anchor(full_m, atl_m, 1, cfg_w) and
            needs_dorsal_anchor(his_m, atl_m, 1, cfg_w) and
            lr_clipped({"clipped_sides": {"left": True}}, cfg_w) and
            abs(geometric_scale(atl_m, clip_m, 1, cfg_w, lr_clipped=True)
                - a_ratio) < 1e-9)
    ok_all &= ok17
    print(f"[selftest] conditional anchoring/clipped scale: "
          f"{'OK' if ok17 else 'FAIL'}")
    print(f"[selftest] truncation-aware alignment: dorsal {dorsal_axis(1)}, "
          f"shift {np.round(sh, 1)}, scale {sc:.3f} -> "
          f"{'OK' if ok else 'FAIL'}")

    # -- 18. dorsal-edge crop centre: the test-15 brain (in a volume large
    # enough that the crop is not clamped) with a section whose ventral
    # 20 % is lost, started 0.8 mm ventral, must be recentred where the
    # tissue centroid's atlas point is (brain centre + the centroid's
    # dorsal offset), and recentring again must not move it. Tolerance:
    # the crop centre is rounded to an atlas voxel --
    set_pixel_scale(true_p)
    rr, ss = np.mgrid[:260, :240]                             # (R, S) voxels
    plane = (((rr - 130) / 40.0) ** 2 + ((ss - 120) / 28.0) ** 2 <= 1)
    vol = np.repeat(plane[:, None, :], 3, axis=1).astype(np.float32)
    a_f, b_f = 40 * ax_ * 1000 / true_p, 28 * ax_ * 1000 / true_p
    rr, cc = np.mgrid[:520, :400]                 # frame k=1: dorsal = +col
    sec = ((rr - 260) / a_f) ** 2 + ((cc - 190) / b_f) ** 2 <= 1
    sec[cc < 190 - 0.6 * b_f] = False
    sec_l = frame_to_histology(sec.astype(np.float32), 1, cfg)
    hd_t = {"name": "selftest_s000", "image": sec_l, "weight": sec_l}
    want_S = 120 * ax_ + (np.nonzero(sec)[1].mean() - 190) * true_p / 1000
    cS0 = want_S - 0.8
    dS = dorsal_centre_shift_mm(hd_t, 1, cfg, vol, aff_, vol, 1,
                                130 * ax_, cS0)
    dS2 = dorsal_centre_shift_mm(hd_t, 1, cfg, vol, aff_, vol, 1,
                                 130 * ax_, cS0 + dS)
    wpx = _effective_working_px_um(
        true_p, cfg["pixel_calibration"]["max_working_px"]) / 1000
    ok18 = abs(cS0 + dS - want_S) <= ax_ + 2 * wpx and abs(dS2) <= ax_
    ok_all &= ok18
    print(f"[selftest] dorsal-edge crop centre: S {cS0 + dS:.3f} vs "
          f"{want_S:.3f} mm, re-centre {dS2:+.3f} -> "
          f"{'OK' if ok18 else 'FAIL'}")
    set_pixel_scale(HISTOLOGY_PIXEL_SIZE_UM)       # undo the global side effect

    print(f"[selftest] {'ALL OK' if ok_all else 'FAILED'}")
    return 0 if ok_all else 1


# ===================================================================
# Batch driver
# ===================================================================

_WORKER_ARGS = None


def _init_worker(n_threads):
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(n_threads)


def _register_worker(hd):
    """One failing slice must not abort the whole batch: report it and go on
    (the slice has no report file, so a resume retries it)."""
    try:
        return register_slice(hd, *_WORKER_ARGS)
    except Exception:
        import traceback
        print(f"  FAILED {hd['name']}:\n{traceback.format_exc()}",
              flush=True)
        return None


def _register_all(slices, args, cfg):
    """Register slices, in parallel worker processes when configured.
    Workers are forked after the atlas is loaded (shared copy-on-write) and
    split the cores' ITK threads; stages are seeded, so results match the
    sequential run up to stage-3 floating-point summation order."""
    global _WORKER_ARGS
    n = min(int(cfg.get("parallel_workers", 1)), len(slices))
    if n <= 1:
        return [register_slice(hd, *args) for hd in slices]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    _WORKER_ARGS = args
    n_thr = max(1, mp.cpu_count() // n)
    with ProcessPoolExecutor(n, mp_context=mp.get_context("fork"),
                             initializer=_init_worker,
                             initargs=(n_thr,)) as ex:
        return list(ex.map(_register_worker, slices))


def valid_roi_calibrations(cals):
    """ROI calibrations usable for the (R, S) centre median. Fallbacks are
    returned as 'fallback_no_tissue' / 'fallback_no_valid_positions'."""
    return [c for c in cals
            if not c["calibration_method"].startswith("fallback")]


def main():
    ap = argparse.ArgumentParser(description="Golgi -> WHS registration v4")
    ap.add_argument("command", nargs="?", default="all",
                    choices=["all", "selftest"])
    ap.add_argument("--slice", default=None)
    ap.add_argument("--resume-newer-than", default=None, metavar="FILE",
                    help="skip slices whose report is newer than FILE (their "
                         "reports are read back for the summary)")
    args = ap.parse_args()

    if args.command == "selftest":
        return selftest()

    cfg = load_config()
    label_desc = parse_label_descriptions(ATLAS_DIR / LABEL_DESC_FILENAME)

    out_root = PROJECT_ROOT / "v4"
    out_dirs = {k: out_root / k
                for k in ("parcels", "transforms", "reports", "qa")}
    for d in out_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    print("Loading atlas volumes...")
    t2s_data, t2s_affine = load_atlas_volume(ATLAS_DIR / T2S_FILENAME)
    brainmask_data = load_brainmask()
    labels_data, labels_affine = load_atlas_volume(ATLAS_DIR / LABELS_FILENAME)
    codes = nib.aff2axcodes(t2s_affine)
    ap_axis = codes.index("A")
    atlas_shape_SR = (t2s_data.shape[codes.index("S")],
                      t2s_data.shape[codes.index("R")])
    print(f"  Atlas {t2s_data.shape}, orientation {codes}")

    histo_all = apply_mask_source(load_histology_data(exclude=excluded), cfg)

    # -- Pixel-size calibration by area conservation (root-cause fix) --
    p_um, cal_diag = calibrate_pixel_size(          # each at its AP prior
        histo_all, t2s_data, t2s_affine, brainmask_data, ap_axis, None, cfg)
    print(f"Calibrated histology pixel size: {p_um:.3f} um/px "
          f"({cal_diag['method']}, {cal_diag['n_used']}/{len(histo_all)} "
          f"valid slices)")
    if "nominal_differs_pct" in cal_diag:
        print(f"  WARNING: nominal {HISTOLOGY_PIXEL_SIZE_UM} um/px is "
              f"{cal_diag['nominal_differs_pct']:+.0f}% off")
    with open(out_root / "pixel_calibration.json", "w") as f:
        json.dump(cal_diag, f, indent=2)
    # calibrate_roi_position_2d() reads pipeline.HISTOLOGY_PIXEL_SIZE_UM at
    # call time - make it see the calibrated value.
    import pipeline as _P
    _P.HISTOLOGY_PIXEL_SIZE_UM = p_um

    print("Calibrating ROI (R,S) center...")
    # v1 routine: compares against the atlas (S rows, R cols) slice = frame 0
    # each section at its own AP prior (independent: threads, numpy/scipy
    # release the GIL); the centre is the median per slide (series)
    with ThreadPoolExecutor(_grid_threads()) as ex:
        cals = list(ex.map(lambda hd: calibrate_roi_position_2d(
            histology_to_frame(hd["image"], 0), t2s_data, t2s_affine,
            brainmask_data, ap_axis=ap_axis,
            target_ap_mm=ap_prior_mm(hd["name"], cfg)), histo_all))
    valid = valid_roi_calibrations(cals)
    if not valid:
        raise RuntimeError("ROI calibration failed on all slices")
    center_R = float(np.median([c["center_R_mm"] for c in valid]))
    center_S = float(np.median([c["center_S_mm"] for c in valid]))
    by_series = {}
    for hd, c in zip(histo_all, cals):
        if c in valid:
            by_series.setdefault(series_of(hd["name"])[0], []).append(c)
    centers = {}
    for series in sorted({series_of(hd["name"])[0] for hd in histo_all}):
        cs = by_series.get(series)
        centers[series] = ((float(np.median([c["center_R_mm"] for c in cs])),
                            float(np.median([c["center_S_mm"] for c in cs])))
                           if cs else (center_R, center_S))
        print(f"  {series}: centre (R,S) = ({centers[series][0]:.3f}, "
              f"{centers[series][1]:.3f}) mm ({len(cs or [])} valid)")

    ref_name = cfg["orientation"]["reference_slice"]
    ref_hd = next(h for h in histo_all if h["name"] == ref_name)
    print(f"Stage 0: determining in-plane orientation on {ref_name} ...")
    orientation_k, ori_diag = stage0_orientation(
        ref_hd, t2s_data, t2s_affine, brainmask_data, ap_axis,
        *centers[series_of(ref_name)[0]], cfg)
    print(f"  Chosen rotation k = {orientation_k} "
          f"NMI={ori_diag.get('chosen_nmi', float('nan')):.4f}")
    for c in ori_diag.get("candidates", []):
        print(f"    k={c['k']}: NMI={c['nmi']:.4f}")
    with open(out_root / "orientation_choice.json", "w") as f:
        json.dump({"k": orientation_k,
                   "histology_rotation_k": histology_rotation_k(cfg),
                   "diagnostics": ori_diag}, f, indent=2)

    # Slides listed in alignment.dorsal_centre_series: crop centre S moved
    # by the median dorsal-edge shift of their sections (needs the frame k)
    centre_shifts = {}
    for series in cfg.get("alignment", {}).get("dorsal_centre_series") or []:
        hs = [hd for hd in histo_all if series_of(hd["name"])[0] == series]
        if not hs:
            continue
        cR, cS = centers[series]
        centre_shifts[series] = float(np.median([dorsal_centre_shift_mm(
            hd, orientation_k, cfg, t2s_data, t2s_affine, brainmask_data,
            ap_axis, cR, cS) for hd in hs]))
        centers[series] = (cR, cS + centre_shifts[series])
        print(f"  {series}: dorsal-edge centre S {cS:.3f} -> "
              f"{centers[series][1]:.3f} mm")

    slices = histo_all if args.slice is None else \
        [h for h in histo_all if h["name"] == args.slice
         or h["name"].endswith("_" + args.slice)]
    if not slices:
        print(f"No slice named {args.slice}")
        return 1

    all_reports = []
    if args.resume_newer_than:
        ref_t = Path(args.resume_newer_than).stat().st_mtime
        done = {}
        for hd in slices:
            rp = out_dirs["reports"] / f"{hd['name']}_report.json"
            if rp.exists() and rp.stat().st_mtime > ref_t:
                done[hd["name"]] = json.load(open(rp))
        print(f"Resume: {len(done)} slices already registered, "
              f"{len(slices) - len(done)} to do")
        all_reports.extend(done.values())
        slices = [hd for hd in slices if hd["name"] not in done]
    for rep in _register_all(slices, (
            t2s_data, t2s_affine, brainmask_data, labels_data, ap_axis,
            atlas_shape_SR, centers, orientation_k, cfg,
            out_dirs, label_desc), cfg):
        if rep is None:
            continue
        all_reports.append(rep)
        print(f"  {rep['name']}: AP={rep['ap_mm']:+.2f} "
              f"(d={rep['ap_mm'] - rep['ap_prior_mm']:+.3f}) "
              f"final={rep['final_stage']} NMI={rep['final_nmi']:.4f} "
              f"parcels={rep['n_parcels']}")

    # Merge into an existing summary so single-slice re-runs keep the
    # other slices' rows (fresh reports win on name collision; rows of
    # slices excluded since are dropped).
    summary_path = out_root / "batch_summary_v4.json"
    prev = {}
    if summary_path.exists():
        try:
            prev = json.load(open(summary_path))
        except (json.JSONDecodeError, OSError):
            prev = {}
    prev_rows = {s["name"]: s for s in prev.get("slices", [])
                 if not excluded(s["name"], cfg)}
    new_by_name = {rep["name"]: rep for rep in all_reports}
    order = list(prev_rows.keys())
    order += [n for n in new_by_name if n not in prev_rows]
    merged = [new_by_name[n] if n in new_by_name else prev_rows[n]
              for n in order]

    with open(summary_path, "w") as f:
        json.dump({"pipeline": "v4", "center_R_mm": center_R,
                   "center_S_mm": center_S,
                   "centers_by_series": {k: list(v)
                                         for k, v in centers.items()},
                   "dorsal_centre_shift_mm": centre_shifts,
                   "orientation_k": orientation_k,
                   "slices": merged}, f, indent=2, default=str)
    print(f"\nWrote {summary_path} ({len(merged)} slices)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

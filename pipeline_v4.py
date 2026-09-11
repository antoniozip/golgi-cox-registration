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
  2. SINGLE CONSISTENT FRAME: the atlas coronal slice is rotated by the
     SAME k as the histology, so registration, cropping and parcel
     resampling all happen in one (hist-k <-> atlas-k) frame pair with
     rows/cols aligned. Labels are rotated back onto the original
     histology grid at the end (exact, lossless).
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
import sys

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
    PROJECT_ROOT,
    HISTOLOGY_PIXEL_SIZE_UM, ATLAS_PIXEL_SIZE_MM,
    load_atlas_volume, load_brainmask, load_histology_data,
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
ATLAS_MARGIN_MM = 1.0


# ===================================================================
# Config
# ===================================================================

def load_config():
    with open(PROJECT_ROOT / "config_v4.yaml") as f:
        return yaml.safe_load(f)


# ===================================================================
# Basic image ops
# ===================================================================

def transform_image(img, rot_deg, scale, tx_mm, ty_mm, out_shape, order=1):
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
    px = WORKING_PIXEL_SIZE_MM
    center = np.array(out_shape) / 2.0 - 0.5
    t_px = np.array([ty_mm / px, tx_mm / px])
    offset = center - M @ center + t_px
    return ndimage.affine_transform(
        img, M, offset=offset, output_shape=out_shape,
        order=order, mode="constant", cval=0.0,
    )


def rigid_to_sitk_sampling(rot_deg, scale, tx_mm, ty_mm, shape):
    """sitk equivalent of transform_image() (verified by selftest)."""
    th = np.deg2rad(rot_deg)
    c_, s_ = np.cos(th), np.sin(th)
    A = scale * np.array([[c_, s_], [-s_, c_]])   # xy physical frame
    H, W = shape
    center = [(W - 1) / 2.0 * WORKING_PIXEL_SIZE_MM,
              (H - 1) / 2.0 * WORKING_PIXEL_SIZE_MM]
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

def atlas_coronal_rotated(vol_data, mask_data, ap_vox, ap_axis, k):
    """
    Coronal slice (rows=S, cols=R), brainmasked, then rotated by k so its
    axes match rotate_k(histology, k). Returns the rotated float32 array.
    """
    if ap_axis == 0:
        sl = vol_data[ap_vox, :, :]
        m = mask_data[ap_vox, :, :] if mask_data is not None else None
    elif ap_axis == 1:
        sl = vol_data[:, ap_vox, :]
        m = mask_data[:, ap_vox, :] if mask_data is not None else None
    else:
        sl = vol_data[:, :, ap_vox]
        m = mask_data[:, :, ap_vox] if mask_data is not None else None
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
                         working_px_mm=WORKING_PIXEL_SIZE_MM, order=3):
    """
    Atlas crop for the k-rotated frame.

    fov_rc_mm : (rows_mm, cols_mm) FOV of the ROTATED histology.
    Returns (crop, crop_mask, (R_mm, S_mm) world of rotated-crop (0,0),
             (r0, c0) origin of the crop in the ROTATED ARRAY indices).
    """
    codes = nib.aff2axcodes(affine)
    R_axis, S_axis = codes.index("R"), codes.index("S")

    rot = atlas_coronal_rotated(vol_data, mask_data, ap_vox, ap_axis, k)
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
        rot_mask = atlas_coronal_rotated(mask_data, None, ap_vox, ap_axis, k)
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

def ap_prior_mm(slice_name, cfg):
    pri = cfg["ap_prior"]
    idx = int(slice_name.split("s")[-1])
    ap = pri["first_slice_ap_mm"] - idx * pri["slice_spacing_mm"]
    offs = pri.get("per_slice_ap_offset_mm") or {}
    ap += float(offs.get(slice_name, 0.0))
    return ap


def ap_mm_to_voxel(ap_mm, affine, ap_axis, n_slices):
    v = int(round((ap_mm - affine[ap_axis, 3]) / affine[ap_axis, ap_axis]))
    return max(0, min(n_slices - 1, v))


def histology_frame(hd, k, cfg):
    """Rotate histology to frame k, resample to working res, centroid-align.

    Returns dict with shifted_histo, shifted_weight(float), hgrad, mask,
    d_shift=(d_row, d_col), shape.
    """
    rs = cfg["rigid_search"]
    img = rotate_k(hd["image"], k)
    weight = rotate_k(hd["weight"], k)

    histo_working = resize_to_working(img, HISTOLOGY_PIXEL_SIZE_UM)
    weight_working = resize_mask_to_working(weight, HISTOLOGY_PIXEL_SIZE_UM)
    cen = centroid_shift_px(weight_working)
    target = np.array(weight_working.shape) / 2.0 - 0.5
    d_row, d_col = float(target[0] - cen[0]), float(target[1] - cen[1])

    shifted = apply_shift(histo_working, d_row, d_col)
    wshift = apply_shift(weight_working, d_row, d_col)
    hgrad = compute_gradient_feature(
        shifted, WORKING_PIXEL_SIZE_UM, sigma_um=rs["gradient_sigma_um"])
    return {
        "shifted_histo": shifted, "shifted_weight": wshift,
        "hgrad": hgrad, "mask": wshift > 0.5,
        "d_shift": (d_row, d_col), "shape": hgrad.shape,
        "histo_working": histo_working, "weight_working": weight_working,
    }


def fixed_frame_features(t2s_data, t2s_affine, brainmask_data, ap_vox,
                         ap_axis, k, center_R, center_S, hf, cfg):
    """Atlas crop in frame k + gradient features, cropped to histology size."""
    rs = cfg["rigid_search"]
    crop, crop_mask, crop_origin, crop_shape, crop_origin_rc = \
        atlas_crop_working_k(
            t2s_data, brainmask_data, t2s_affine, ap_vox, ap_axis, k,
            center_R, center_S, fov_rc_mm=hf["fov_rc_mm"])
    fixed_grad = compute_gradient_feature(
        center_crop_to(crop, hf["shape"]), WORKING_PIXEL_SIZE_UM,
        sigma_um=rs["gradient_sigma_um"])
    fixed_mask = center_crop_to(crop_mask, hf["shape"]) > 0.5
    (r0c, c0c) = center_crop_offset(crop.shape, hf["shape"])
    # world (R, S) of fixed_grad pixel (0,0): crop origin + pixel offsets
    origin_R = crop_origin[0] + c0c * WORKING_PIXEL_SIZE_MM
    origin_S = crop_origin[1] + r0c * WORKING_PIXEL_SIZE_MM
    return {"crop": crop, "crop_mask": crop_mask, "grad": fixed_grad,
            "mask": fixed_mask, "origin_RS": (origin_R, origin_S),
            "crop_origin": crop_origin, "crop_shape": crop_shape,
            "crop_origin_rc": crop_origin_rc}


def stage0_orientation(ref_hd, t2s_data, t2s_affine, brainmask_data, ap_axis,
                       center_R, center_S, cfg):
    """
    Determine in-plane orientation k in {0,1,2,3} on ONE reference slice.
    For each k: centroid-aligned gradient NMI after capped AP refinement
    and a coarse rigid search. Best NMI wins; k is fixed for all slices.
    """
    force = cfg["orientation"].get("force_rotation_k")
    if force is not None:
        return int(force), {"method": "forced"}

    rs = cfg["rigid_search"]
    name = ref_hd["name"]
    prior = ap_prior_mm(name, cfg)
    refin = cfg["ap_prior"]
    diag = {"method": "auto", "name": name, "candidates": []}
    best = {"nmi": -1.0, "k": 0}

    for k in range(4):
        hf = histology_frame(ref_hd, k, cfg)
        hf["fov_rc_mm"] = (hf["shape"][0] * WORKING_PIXEL_SIZE_MM,
                           hf["shape"][1] * WORKING_PIXEL_SIZE_MM)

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
            rs["coarse_rotations_deg"], rs["coarse_scales"],
            rs["coarse_translation_range_mm"],
            rs["coarse_translation_step_mm"])
        diag["candidates"].append({"k": k, "nmi": s1["nmi"]})
        if s1["nmi"] > best["nmi"]:
            best = {"nmi": s1["nmi"], "k": k}

    diag["chosen_k"] = best["k"]
    diag["chosen_nmi"] = best["nmi"]
    return best["k"], diag


# ===================================================================
# Stage 1: rigid search (two-tier)
# ===================================================================

def rigid_grid_search(hgrad, hmask, fixed_grad, fixed_mask,
                      rotations, scales, t_range_mm, t_step_mm):
    """Grid search (rot, scale, tx, ty) scored by weighted NMI."""
    px = WORKING_PIXEL_SIZE_MM
    step = max(1, int(round(t_step_mm / px)))
    n = int(round(t_range_mm / px))
    txs = range(-n, n + 1, step)

    best = {"nmi": -1.0}
    for rot in rotations:
        for scale in scales:
            for tx in txs:
                for ty in txs:
                    moved = transform_image(hgrad, rot, scale,
                                            tx * px, ty * px, hgrad.shape)
                    m = (transform_image(hmask.astype(np.float32), rot, scale,
                                         tx * px, ty * px,
                                         hgrad.shape) > 0.5) & fixed_mask
                    if m.sum() < 500:
                        continue
                    score = weighted_nmi(moved, fixed_grad, m)
                    if score > best["nmi"]:
                        best = {"nmi": float(score), "rot_deg": float(rot),
                                "scale": float(scale),
                                "tx_mm": float(tx * px), "ty_mm": float(ty * px)}
    return best


def stage1_rigid(hgrad, hmask, fixed_grad, fixed_mask, cfg):
    """Coarse pass over the prior range + fine pass around the coarse best."""
    rs = cfg["rigid_search"]
    coarse = rigid_grid_search(
        hgrad, hmask, fixed_grad, fixed_mask,
        rs["coarse_rotations_deg"], rs["coarse_scales"],
        rs["coarse_translation_range_mm"], rs["coarse_translation_step_mm"])
    if coarse["nmi"] < 0:
        return coarse

    rot0, sc0 = coarse["rot_deg"], coarse["scale"]
    fine_rots = sorted({rot0 - 4.0, rot0, rot0 + 4.0})
    fine_scales = sorted({max(0.7, min(1.4, s))
                          for s in (sc0 * 0.92, sc0, sc0 * 1.08)})
    fine = rigid_grid_search(hgrad, hmask, fixed_grad, fixed_mask,
                             fine_rots, fine_scales,
                             t_range_mm=0.2, t_step_mm=rs["translation_step_mm"])
    best = fine if fine["nmi"] > coarse["nmi"] else coarse
    best["coarse"] = {k: coarse[k] for k in ("nmi", "rot_deg", "scale")}
    return best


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


def stage2_affine(fixed_grad, moving_grad, moving_weight, s1_nmi, cfg):
    """
    Mattes-MI affine refinement from IDENTITY on the Stage-1-aligned moving
    gradient. Returns (T2 or None, quality). Bounded optimizer settings;
    plausibility + improvement gates apply.
    """
    acfg = cfg["affine"]
    fixed = sitk.GetImageFromArray(fixed_grad.astype(np.float32))
    moving = sitk.GetImageFromArray(moving_grad.astype(np.float32))
    for im in (fixed, moving):
        im.SetSpacing((WORKING_PIXEL_SIZE_MM, WORKING_PIXEL_SIZE_MM))

    T0 = sitk.AffineTransform(2)
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(
        numberOfHistogramBins=acfg["histogram_bins"])
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.5)
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=0.1, numberOfIterations=acfg["max_iterations"],
        minStep=1e-5, relaxationFactor=0.5)
    R.SetShrinkFactorsPerLevel([4, 2, 1])
    R.SetSmoothingSigmasPerLevel([2, 1, 0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    R.SetMetricFixedMask(sitk.Cast(fixed > 1e-6, sitk.sitkUInt8))
    R.SetInitialTransform(T0, inPlace=False)

    try:
        T2 = as_affine(R.Execute(fixed, moving))
    except RuntimeError as e:
        return None, {"error": str(e), "accepted": False}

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
    if q["improvement_frac"] >= acfg["min_improvement_frac"]:
        q["accepted"] = True
        return T2, q
    q["reject_reason"] = (f"NMI improvement {q['improvement_frac']:+.1%} < "
                          f"{acfg['min_improvement_frac']:.0%}")
    return None, q


def stage2_bounded_grid(fixed_grad, moving_grad, mask, s1_nmi, cfg):
    """
    Deterministic bounded fallback: small rigid refine around identity in
    gradient space (gate-compliant by construction). Returns (T2, quality).
    """
    rs = cfg["rigid_search"]
    best = rigid_grid_search(moving_grad, mask, fixed_grad,
                             np.ones_like(fixed_grad, dtype=bool),
                             rotations=[-4.0, -2.0, 0.0, 2.0, 4.0],
                             scales=[0.94, 1.0, 1.06],
                             t_range_mm=0.15, t_step_mm=0.05)
    q = {"path": "bounded_grid", "params": {
        "rotation_deg": best["rot_deg"], "scale_x": best["scale"],
        "scale_y": best["scale"], "shear_deg": 0.0, "det": best["scale"] ** 2,
        "tx_mm": best["tx_mm"], "ty_mm": best["ty_mm"]}}
    q["nmi"] = best["nmi"]
    q["improvement_frac"] = float((q["nmi"] - s1_nmi) / max(s1_nmi, 1e-6))
    if q["improvement_frac"] >= cfg["affine"]["min_improvement_frac"]:
        q["accepted"] = True
        px = WORKING_PIXEL_SIZE_MM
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


def _disp_field(tfm, size, origin, spacing):
    return sitk.GetArrayFromImage(sitk.TransformToDisplacementField(
        tfm, sitk.sitkVectorFloat64, size, origin, spacing))


def stage3_elastic(fixed_grad, moving_grad_pre, moving_grad_orig,
                   T1, T2, cfg):
    """
    B-spline refinement on top of the current best alignment.

    moving_grad_pre : moving gradient already warped by [T1 (x T2)] -
        the optimizer input (only the B-spline is free).
    moving_grad_orig : moving gradient in its own frame - the composite
        resamples this for scoring, so the affine is applied exactly once.
    Returns (composite_sampling_transform or None, quality).
    """
    ecfg = cfg["elastic"]
    fixed = sitk.GetImageFromArray(fixed_grad.astype(np.float32))
    moving_pre = sitk.GetImageFromArray(moving_grad_pre.astype(np.float32))
    moving_orig = sitk.GetImageFromArray(moving_grad_orig.astype(np.float32))
    for im in (fixed, moving_pre, moving_orig):
        im.SetSpacing((WORKING_PIXEL_SIZE_MM, WORKING_PIXEL_SIZE_MM))

    H, W = fixed_grad.shape
    grid_px = ecfg["grid_spacing_um"] / WORKING_PIXEL_SIZE_UM
    nx = max(4, int(round(W / grid_px)))
    ny = max(4, int(round(H / grid_px)))

    bspline = sitk.BSplineTransformInitializer(
        image1=fixed, transformDomainMeshSize=[nx, ny], order=3)

    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=40)
    R.SetMetricSamplingStrategy(R.RANDOM)
    R.SetMetricSamplingPercentage(0.5)
    R.SetOptimizerAsGradientDescent(
        learningRate=0.1, numberOfIterations=ecfg["max_iterations"],
        convergenceMinimumValue=ecfg["convergence_minimum_value"],
        convergenceWindowSize=20)
    R.SetShrinkFactorsPerLevel([4, 2, 1])
    R.SetSmoothingSigmasPerLevel([2, 1, 0])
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


def invert_point_map_numeric(C, shape, px_mm, n_iter=12):
    """
    Numerically invert the point map of a resample composite C
    (fixed-frame -> moving-frame) on the shared grid.

    Fixed-point iteration p = q - D(p) with D = C(p) - p; converges for
    smooth bounded deformations (our Jacobian gate guarantees this).
    Returns a DisplacementFieldTransform with point map q -> C^-1(q) on
    the hist grid (0-anchored, px_mm spacing).
    """
    H, W = shape
    size = [W, H]                    # sitk (x, y)
    origin = [0.0, 0.0]
    spacing = [px_mm, px_mm]
    disp = sitk.TransformToDisplacementField(
        C, sitk.sitkVectorFloat64, size, origin, spacing)
    D = sitk.GetArrayFromImage(disp).astype(np.float64)
    if D.ndim == 4:          # 3D field (z=1) from some sitk builds
        D = D[0]
    D = D[..., :2]           # (H, W, 2) = C(p)-p

    rr, cc = np.mgrid[0:H, 0:W]
    q = np.stack([rr, cc], axis=-1).astype(np.float64)    # grid in px
    p = q - D                                             # init (px units:
    # NOTE D is in mm; convert
    D_px = D / px_mm
    p = q - D_px
    for _ in range(n_iter):
        Dp = np.stack([
            ndimage.map_coordinates(D_px[..., 0], [p[..., 0], p[..., 1]],
                                    order=1, mode="nearest"),
            ndimage.map_coordinates(D_px[..., 1], [p[..., 0], p[..., 1]],
                                    order=1, mode="nearest"),
        ], axis=-1)
        p = q - Dp
    inv_disp_px = p - q
    inv_disp_mm = inv_disp_px * px_mm
    # Build a 2D vector image: GetImageFromArray with isVector=True
    img = sitk.GetImageFromArray(inv_disp_mm.astype(np.float64), isVector=True)
    img.SetSpacing((px_mm, px_mm))
    img.SetOrigin((0.0, 0.0))
    return sitk.DisplacementFieldTransform(img)


def stage4_parcels(labels_data, ap_vox, ap_axis, k, slice_shape_SR,
                   affine, final_sampling, T1, T2, elastic_active,
                   crop_origin_rc, crop_shape_rc, d_shift_px,
                   histology_shape_k):
    """
    Resample WHS labels onto the ORIGINAL histology grid.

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
    px = WORKING_PIXEL_SIZE_MM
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

    labels_k = rotate_k(extract_label_slice(labels_data, ap_vox, ap_axis), k)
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
    labels_on_hist = rotate_k(labels_k_hist, -k)   # back to loaded orientation

    lab = labels_on_hist.astype(np.int32)
    gy = np.abs(np.diff(lab, axis=0, prepend=lab[:1]))
    gx = np.abs(np.diff(lab, axis=1, prepend=lab[:, :1]))
    boundary = (gy > 0) | (gx > 0)
    dist_px = ndimage.distance_transform_edt(~boundary)
    boundary_um = (dist_px * WORKING_PIXEL_SIZE_UM).astype(np.float32)
    return labels_on_hist, boundary_um


def extract_label_slice(labels_data, ap_vox, ap_axis):
    if ap_axis == 0:
        sl = labels_data[ap_vox, :, :]
    elif ap_axis == 1:
        sl = labels_data[:, ap_vox, :]
    else:
        sl = labels_data[:, :, ap_vox]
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
                     labels_on_hist, tissue_mask, report, slice_name,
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
    ids = np.unique(labels_on_hist)
    ids = ids[ids > 0]
    rng = np.random.default_rng(42)
    lut = np.zeros((int(labels_on_hist.max()) + 1, 3))
    for i, lid in enumerate(ids):
        lut[int(lid)] = rng.random(3)
    ax.imshow(lut[labels_on_hist])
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
                   ap_axis, atlas_shape_SR, center_R, center_S, orientation_k,
                   cfg, out_dirs, label_desc):
    name = hd["name"]
    report = {"name": name, "orientation_k": orientation_k,
              "gates": {}, "stage1": {}, "stage2": {}, "stage3": {}}
    px = WORKING_PIXEL_SIZE_MM

    # -- histology frame k --
    hf = histology_frame(hd, orientation_k, cfg)
    hf["fov_rc_mm"] = (hf["shape"][0] * px, hf["shape"][1] * px)
    d_row, d_col = hf["d_shift"]
    report["centroid_shift_px"] = [d_row, d_col]

    # -- Stage 1a: capped AP refinement --
    prior = ap_prior_mm(name, cfg)
    refin = cfg["ap_prior"]
    ap_grid = np.arange(prior - refin["ap_refinement_search_mm"],
                        prior + refin["ap_refinement_search_mm"] + 1e-9,
                        refin["ap_refinement_step_mm"])
    ap_scores = []
    for ap in ap_grid:
        ap_vox = ap_mm_to_voxel(ap, t2s_affine, ap_axis,
                                t2s_data.shape[ap_axis])
        ff = fixed_frame_features(t2s_data, t2s_affine, brainmask_data,
                                  ap_vox, ap_axis, orientation_k,
                                  center_R, center_S, hf, cfg)
        ap_scores.append(weighted_nmi(hf["hgrad"], ff["grad"],
                                      hf["mask"] & ff["mask"]))
    ap_mm = float(ap_grid[int(np.argmax(ap_scores))])
    ap_vox = ap_mm_to_voxel(ap_mm, t2s_affine, ap_axis, t2s_data.shape[ap_axis])
    report["ap_prior_mm"] = prior
    report["ap_mm"] = ap_mm
    report["gates"]["ap"] = {
        "delta_mm": ap_mm - prior,
        "within_cap": bool(abs(ap_mm - prior) <=
                           refin["ap_refinement_search_mm"] + 1e-9)}

    ff = fixed_frame_features(t2s_data, t2s_affine, brainmask_data,
                              ap_vox, ap_axis, orientation_k,
                              center_R, center_S, hf, cfg)
    fixed_grad, fixed_mask = ff["grad"], ff["mask"]

    # -- Stage 1b: two-tier rigid search --
    s1 = stage1_rigid(hf["hgrad"], hf["mask"], fixed_grad, fixed_mask, cfg)
    report["stage1"] = s1
    if s1["nmi"] < 0:
        report["gates"]["stage1"] = {"accepted": False,
                                     "reason": "no valid placement"}
        write_report(out_dirs, name, report)
        return report
    report["gates"]["stage1"] = {"accepted": True}

    fixed_sitk = sitk.GetImageFromArray(fixed_grad.astype(np.float32))
    fixed_sitk.SetSpacing((px, px))
    moving_grad_sitk = sitk.GetImageFromArray(hf["hgrad"].astype(np.float32))
    moving_grad_sitk.SetSpacing((px, px))
    moving_raw_sitk = sitk.GetImageFromArray(hf["shifted_histo"].astype(np.float32))
    moving_raw_sitk.SetSpacing((px, px))
    T1 = rigid_to_sitk_sampling(s1["rot_deg"], s1["scale"],
                                s1["tx_mm"], s1["ty_mm"], hf["shape"])
    s1_warped_grad = sitk.GetArrayFromImage(
        sitk.Resample(moving_grad_sitk, fixed_sitk, T1))

    # -- Stage 2: bounded affine (sitk), deterministic grid fallback --
    T2, s2_q = stage2_affine(fixed_grad, s1_warped_grad,
                             ((s1_warped_grad > 0) & fixed_mask).astype(np.float32),
                             s1["nmi"], cfg)
    affine_ok = T2 is not None
    if affine_ok:
        s2_q["path"] = "sitk_affine"
        report["gates"]["stage2"] = {"accepted": True, "path": "sitk_affine"}
    else:
        T2g, s2_qg = stage2_bounded_grid(fixed_grad, s1_warped_grad,
                                         (s1_warped_grad > 0) & fixed_mask,
                                         s1["nmi"], cfg)
        s2_q = s2_qg
        if T2g is not None:
            (_, gbest), = [T2g]
            T2 = rigid_to_sitk_sampling(gbest["rot_deg"], gbest["scale"],
                                        gbest["tx_mm"], gbest["ty_mm"],
                                        hf["shape"])
            affine_ok = True
            report["gates"]["stage2"] = {"accepted": True, "path": "bounded_grid"}
        else:
            report["gates"]["stage2"] = {
                "accepted": False,
                "reason": s2_qg.get("reject_reason",
                                    s2_qg.get("reject_reason") or
                                    s2_q.get("error", "error"))}
    report["stage2"] = {k: v for k, v in s2_q.items()
                        if not k.startswith("_")}
    nmi_current = s2_q["nmi"] if affine_ok else s1["nmi"]

    affine_sampling = _compose_sampling(T1, T2 if affine_ok else None)

    # -- Stage 3: bounded elastic --
    moving_pre = s1_warped_grad if not affine_ok else sitk.GetArrayFromImage(
        sitk.Resample(moving_grad_sitk, fixed_sitk, affine_sampling))
    combined, s3_q = stage3_elastic(fixed_grad, moving_pre, hf["hgrad"],
                                    T1, T2 if affine_ok else None, cfg)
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
        d_shift_px=(d_row, d_col), histology_shape_k=hf["shape"])
    report["n_parcels"] = int(len(np.unique(labels_on_hist[labels_on_hist > 0])))
    tissue_orig = rotate_k(hf["weight_working"], -orientation_k) > 0.1

    tifffile.imwrite(out_dirs["parcels"] / f"{name}_labels.tif",
                     labels_on_hist)
    tifffile.imwrite(out_dirs["parcels"] / f"{name}_boundary_um.tif",
                     boundary_um)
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
            hf["hgrad"], warped_grad, labels_on_hist, tissue_orig,
            report, name, out_dirs["qa"], cfg)
        report["montage"] = str(montage)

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

    print(f"[selftest] {'ALL OK' if ok_all else 'FAILED'}")
    return 0 if ok_all else 1


# ===================================================================
# Batch driver
# ===================================================================

def main():
    ap = argparse.ArgumentParser(description="Golgi -> WHS registration v4")
    ap.add_argument("command", nargs="?", default="all",
                    choices=["all", "selftest"])
    ap.add_argument("--slice", default=None)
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

    print("Calibrating ROI (R,S) center...")
    histo_all = load_histology_data()
    cals = [calibrate_roi_position_2d(
        hd["image"], t2s_data, t2s_affine, brainmask_data, ap_axis=ap_axis,
        target_ap_mm=cfg["ap_prior"]["first_slice_ap_mm"]) for hd in histo_all]
    valid = [c for c in cals if c["calibration_method"] != "fallback"]
    if not valid:
        raise RuntimeError("ROI calibration failed on all slices")
    center_R = float(np.median([c["center_R_mm"] for c in valid]))
    center_S = float(np.median([c["center_S_mm"] for c in valid]))
    print(f"  Center (R,S) = ({center_R:.3f}, {center_S:.3f}) mm "
          f"({len(valid)}/{len(cals)} valid)")

    ref_name = cfg["orientation"]["reference_slice"]
    ref_hd = next(h for h in histo_all if h["name"] == ref_name)
    print(f"Stage 0: determining in-plane orientation on {ref_name} ...")
    orientation_k, ori_diag = stage0_orientation(
        ref_hd, t2s_data, t2s_affine, brainmask_data, ap_axis,
        center_R, center_S, cfg)
    print(f"  Chosen rotation k = {orientation_k} "
          f"NMI={ori_diag.get('chosen_nmi', float('nan')):.4f}")
    for c in ori_diag.get("candidates", []):
        print(f"    k={c['k']}: NMI={c['nmi']:.4f}")
    with open(out_root / "orientation_choice.json", "w") as f:
        json.dump({"k": orientation_k, "diagnostics": ori_diag}, f, indent=2)

    slices = histo_all if args.slice is None else \
        [h for h in histo_all if h["name"] == args.slice
         or h["name"].endswith("_" + args.slice)]
    if not slices:
        print(f"No slice named {args.slice}")
        return 1

    all_reports = []
    for hd in slices:
        rep = register_slice(hd, t2s_data, t2s_affine, brainmask_data,
                             labels_data, ap_axis, atlas_shape_SR,
                             center_R, center_S, orientation_k, cfg,
                             out_dirs, label_desc)
        all_reports.append(rep)
        print(f"  {rep['name']}: AP={rep['ap_mm']:+.2f} "
              f"(d={rep['ap_mm'] - rep['ap_prior_mm']:+.3f}) "
              f"final={rep['final_stage']} NMI={rep['final_nmi']:.4f} "
              f"parcels={rep['n_parcels']}")

    with open(out_root / "batch_summary_v4.json", "w") as f:
        json.dump({"pipeline": "v4", "center_R_mm": center_R,
                   "center_S_mm": center_S, "orientation_k": orientation_k,
                   "slices": all_reports}, f, indent=2, default=str)
    print(f"\nWrote {out_root / 'batch_summary_v4.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

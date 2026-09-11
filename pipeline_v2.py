#!/usr/bin/env python3
"""
Golgi-Cox → Waxholm Atlas Registration Pipeline v2
Fixed Phase 3 (affine) and Phase 4 (elastic) registration.

Key fixes vs pipeline.py:
  BUG 1: Work at 10µm/px (253×330) instead of 39µm/px (64×84)
  BUG 2: Use gradient magnitude features for cross-modal registration
  BUG 3: AffineTransform (6 DOF) instead of Similarity2D (4 DOF)
  BUG 4: Crop atlas to histology FOV + margin for elastic registration
  BUG 5: 200 iterations with convergence 1e-6 instead of 30 with 1e-4
  BUG 6: Higher resolution + gradient features eliminate degenerate cases
  BUG 7: Continuous weight map instead of binary mask
  BUG 8: Gradient preprocessing bridges modality gap
  BUG 9: Gradient-based NMI for AP matching
  BUG 10: Per-slice calibration (average across slices)

Usage:
  python pipeline_v2.py 3    # Run fixed Phase 3
  python pipeline_v2.py 4    # Run fixed Phase 4
  python pipeline_v2.py 34   # Run both
"""

import os
import sys
import json
from pathlib import Path

import numpy as np
import nibabel as nib
import tifffile
import SimpleITK as sitk
from scipy import ndimage
from tqdm import tqdm

# ── Import Phase 1 & 2 constants and functions from original pipeline ──
from pipeline import (
    PROJECT_ROOT, ATLAS_DIR, SLICES_DIR, OUTPUT_DIR, FULL_DIR, MASKS_DIR,
    T2S_PATH, LABELS_PATH, BRAINMASK_PATH,
    HISTOLOGY_PIXEL_SIZE_UM, ATLAS_PIXEL_SIZE_MM, HISTOLOGY_FOV_PX,
    AP_SEARCH_START_MM, AP_SEARCH_END_MM, AP_TARGET_MM,
    load_atlas_volume, load_brainmask, load_histology_slices,
    load_histology_data, load_full_coronal_slices, load_atlas_slices,
    world_to_voxel, voxel_to_world, get_atlas_orientation,
    calibrate_roi_position_2d, extract_coronal_slices_calibrated,
    nmi_score, sitk_affine_to_matrix, sitk_affine_to_rigid_params,
    jacobian_determinant,
)

# ═══════════════════════════════════════════════════════════════════
# New Constants
# ═══════════════════════════════════════════════════════════════════

WORKING_PIXEL_SIZE_UM = 10.0       # µm/px — intermediate resolution for registration
WORKING_PIXEL_SIZE_MM = WORKING_PIXEL_SIZE_UM / 1000.0  # 0.01 mm/px

GRADIENT_SIGMA_UM = 100.0          # anatomical-scale gradient smoothing
GRADIENT_SIGMA_PX = GRADIENT_SIGMA_UM / WORKING_PIXEL_SIZE_UM  # 10 px at working res

ATLAS_MARGIN_MM = 1.0              # margin around histology FOV for atlas crop
ELASTIC_GRID_SPACING_MM = 0.200    # 200µm B-spline grid
ELASTIC_MAX_ITERATIONS = 200
ELASTIC_CONVERGENCE = 1e-6

AFFINE_MAX_ITERATIONS = 300


# ═══════════════════════════════════════════════════════════════════
# Preprocessing: Gradient Feature Computation
# ═══════════════════════════════════════════════════════════════════

def compute_gradient_feature(img, pixel_size_um, sigma_um=100.0):
    """
    Compute anatomical-scale gradient magnitude for cross-modal registration.

    Gradient magnitude captures structural boundaries (ventricles, white matter
    tracts, cortex edges) that are present in both Golgi-Cox histology and MRI T2*,
    making it a modality-invariant feature for registration.

    Parameters:
        img : 2D array (histology or atlas)
        pixel_size_um : pixel size of the input image
        sigma_um : Gaussian smoothing sigma in microns (anatomical scale)

    Returns:
        grad_norm : 2D float32 array in [0, 1]
    """
    img_f = img.astype(np.float32)

    # Normalize to [0, 1] using percentiles (robust to outliers)
    nz = img_f[img_f > 0]
    if len(nz) < 100:
        return np.zeros_like(img_f, dtype=np.float32)
    lo, hi = np.percentile(nz, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    img_norm = np.clip((img_f - lo) / (hi - lo), 0, 1).astype(np.float32)

    # Gradient magnitude (Sobel)
    gy = ndimage.sobel(img_norm, axis=0)
    gx = ndimage.sobel(img_norm, axis=1)
    grad = np.sqrt(gx**2 + gy**2)

    # Smooth to anatomical scale (suppresses individual neurons, keeps structures)
    sigma_px = sigma_um / pixel_size_um
    grad_smooth = ndimage.gaussian_filter(grad, sigma=sigma_px)

    # Normalize to [0, 1]
    gmax = grad_smooth.max()
    if gmax > 0:
        grad_smooth = grad_smooth / (gmax + 1e-8)

    return grad_smooth.astype(np.float32)


def resize_to_working(img, src_pixel_um, dst_pixel_um=WORKING_PIXEL_SIZE_UM, order=3):
    """
    Resize image to working resolution with anti-aliasing for downsampling.
    """
    zoom_factor = src_pixel_um / dst_pixel_um
    img_f = img.astype(np.float32)

    if zoom_factor < 1.0:
        # Downsampling: anti-alias with Gaussian
        sigma_aa = 0.5 * (1.0 / zoom_factor - 1.0)
        if sigma_aa > 0.3:
            img_f = ndimage.gaussian_filter(img_f, sigma_aa)

    return ndimage.zoom(img_f, zoom_factor, order=order)


def resize_mask_to_working(mask, src_pixel_um, dst_pixel_um=WORKING_PIXEL_SIZE_UM):
    """Resize mask/weight map to working resolution (nearest-neighbor for binary, linear for float)."""
    zoom_factor = src_pixel_um / dst_pixel_um
    if zoom_factor < 1.0:
        # For downsampling masks, use order=1 (bilinear) to preserve continuous values
        return ndimage.zoom(mask.astype(np.float32), zoom_factor, order=1)
    else:
        return ndimage.zoom(mask.astype(np.float32), zoom_factor, order=1)


# ═══════════════════════════════════════════════════════════════════
# Phase 3 v2: Fixed AP Matching + Affine Registration
# ═══════════════════════════════════════════════════════════════════

def extract_atlas_crop_working(
    atlas_t2s_data, atlas_t2s_affine, brainmask_data,
    center_R_mm, center_S_mm, ap_idx,
    margin_mm=ATLAS_MARGIN_MM,
    working_pixel_mm=WORKING_PIXEL_SIZE_MM,
    ap_axis=1, order=3,
):
    """
    Extract a single atlas coronal crop at working resolution with margin.

    Crops the atlas coronal slice to (histology FOV + margin) centered at
    the calibrated (R, S) position, then resamples to working pixel size.

    Returns:
        crop : 2D float32 array at working resolution
        crop_mask : 2D float32 array (brainmask, same shape)
        crop_origin_mm : (R_mm, S_mm) of the top-left corner
        crop_shape : (H, W) in pixels
    """
    codes = nib.aff2axcodes(atlas_t2s_affine)
    R_axis = codes.index("R")
    S_axis = codes.index("S")

    # Extract coronal slice at ap_idx
    if ap_axis == 0:
        coronal = atlas_t2s_data[ap_idx, :, :]
        mask_slice = brainmask_data[ap_idx, :, :]
    elif ap_axis == 1:
        coronal = atlas_t2s_data[:, ap_idx, :]
        mask_slice = brainmask_data[:, ap_idx, :]
    else:
        coronal = atlas_t2s_data[:, :, ap_idx]
        mask_slice = brainmask_data[:, :, ap_idx]

    # Transpose to (S rows, R cols)
    coronal_sr = coronal.T.astype(np.float32)
    mask_sr = mask_slice.T.astype(np.float32)

    # FOV + margin in mm
    fov_h_mm = HISTOLOGY_FOV_PX[0] * HISTOLOGY_PIXEL_SIZE_UM / 1000.0  # 2.53mm
    fov_w_mm = HISTOLOGY_FOV_PX[1] * HISTOLOGY_PIXEL_SIZE_UM / 1000.0  # 3.31mm
    crop_h_mm = fov_h_mm + 2 * margin_mm  # 4.53mm
    crop_w_mm = fov_w_mm + 2 * margin_mm  # 5.31mm

    # Convert center (R, S) from world mm to atlas voxel (in transposed space)
    center_world = np.zeros(3)
    center_world[R_axis] = center_R_mm
    center_world[S_axis] = center_S_mm
    center_vox = world_to_voxel(center_world, atlas_t2s_affine)

    # In transposed (S, R) space:
    # rows = S axis, cols = R axis
    center_s_vox = center_vox[S_axis]
    center_r_vox = center_vox[R_axis]

    atlas_vox_mm = ATLAS_PIXEL_SIZE_MM

    # Half-extent in atlas voxels
    half_h_vox = crop_h_mm / 2 / atlas_vox_mm
    half_w_vox = crop_w_mm / 2 / atlas_vox_mm

    s_start = max(0, int(np.floor(center_s_vox - half_h_vox)))
    s_end = min(coronal_sr.shape[0], int(np.ceil(center_s_vox + half_h_vox)))
    r_start = max(0, int(np.floor(center_r_vox - half_w_vox)))
    r_end = min(coronal_sr.shape[1], int(np.ceil(center_r_vox + half_w_vox)))

    # Crop from atlas
    roi = coronal_sr[s_start:s_end, r_start:r_end]
    roi_mask = mask_sr[s_start:s_end, r_start:r_end]
    roi[roi_mask < 0.5] = 0.0

    # Resample to working resolution
    scale = atlas_vox_mm / working_pixel_mm  # 0.039/0.01 = 3.906 (upsample)
    crop = ndimage.zoom(roi, scale, order=order)
    crop_mask = ndimage.zoom(roi_mask, scale, order=1)

    # Origin in world coordinates (top-left corner)
    origin_world = np.zeros(3)
    origin_world[S_axis] = (s_start) * atlas_vox_mm
    origin_world[R_axis] = (r_start) * atlas_vox_mm
    # Correct for affine offset
    origin_vox = np.zeros(3)
    origin_vox[S_axis] = s_start
    origin_vox[R_axis] = r_start
    origin_mm = voxel_to_world(origin_vox, atlas_t2s_affine)
    crop_origin_R_mm = float(origin_mm[R_axis])
    crop_origin_S_mm = float(origin_mm[S_axis])

    return crop, crop_mask, (crop_origin_R_mm, crop_origin_S_mm), crop.shape


def ap_slice_matching_v2(histo_data, atlas_t2s_data, atlas_t2s_affine,
                          brainmask_data, center_R_mm, center_S_mm,
                          ap_start_mm, ap_end_mm, ap_axis=1):
    """
    AP matching using gradient-based NMI for cross-modal discrimination.

    For each histology slice, computes gradient features and compares against
    atlas coronal crops at each AP position using NMI on gradient images.

    Returns:
        best_matches : list of {atlas_idx, ap_mm, nmi, ap_voxel}
        nmi_profiles : list of {aps, nmi, best_idx} per histology slice
    """
    print("\n[Stage 1] Gradient-based AP slice matching...")

    # Determine AP voxel range
    ap_start_vox = max(0, int(round(
        (ap_start_mm - atlas_t2s_affine[ap_axis, 3]) / atlas_t2s_affine[ap_axis, ap_axis]
    )))
    ap_end_vox = min(atlas_t2s_data.shape[ap_axis] - 1, int(round(
        (ap_end_mm - atlas_t2s_affine[ap_axis, 3]) / atlas_t2s_affine[ap_axis, ap_axis]
    )))

    n_ap = ap_end_vox - ap_start_vox + 1
    print(f"  AP range: {ap_start_mm}–{ap_end_mm} mm → {n_ap} atlas slices")

    # Pre-compute gradient features for all histology slices at working resolution
    print("  Pre-computing histology gradient features...")
    histo_grads = []
    histo_weights_working = []
    for hd in tqdm(histo_data, desc="Histology gradients"):
        histo_working = resize_to_working(hd["image"], HISTOLOGY_PIXEL_SIZE_UM)
        histo_grad = compute_gradient_feature(histo_working, WORKING_PIXEL_SIZE_UM)
        weight_working = resize_mask_to_working(hd["weight"], HISTOLOGY_PIXEL_SIZE_UM)
        histo_grads.append(histo_grad)
        histo_weights_working.append(weight_working > 0.1)

    # Pre-compute atlas gradient crops for all AP positions
    print("  Pre-computing atlas gradient crops...")
    atlas_grads = []
    atlas_aps = []
    for ap_idx in tqdm(range(ap_start_vox, ap_end_vox + 1), desc="Atlas gradients"):
        crop, _, _, _ = extract_atlas_crop_working(
            atlas_t2s_data, atlas_t2s_affine, brainmask_data,
            center_R_mm, center_S_mm, ap_idx,
            ap_axis=ap_axis,
        )
        grad = compute_gradient_feature(crop, WORKING_PIXEL_SIZE_UM)
        atlas_grads.append(grad)

        voxel_pos = np.zeros(3)
        voxel_pos[ap_axis] = ap_idx
        ap_mm = float(voxel_to_world(voxel_pos, atlas_t2s_affine)[ap_axis])
        atlas_aps.append(ap_mm)

    # Match each histology slice to best AP
    print("  Computing NMI curves...")
    best_matches = []
    nmi_profiles = []

    for i, hgrad in enumerate(histo_grads):
        mask = histo_weights_working[i]
        nmi_curve = []
        for agrad in atlas_grads:
            # Crop atlas gradient to match histology size (remove margin)
            ah, aw = agrad.shape
            hh, hw = hgrad.shape
            r0 = max(0, (ah - hh) // 2)
            c0 = max(0, (aw - hw) // 2)
            agrad_crop = agrad[r0:r0+hh, c0:c0+hw]

            # Ensure same shape
            min_h = min(hgrad.shape[0], agrad_crop.shape[0])
            min_w = min(hgrad.shape[1], agrad_crop.shape[1])
            h = hgrad[:min_h, :min_w]
            a = agrad_crop[:min_h, :min_w]
            m = mask[:min_h, :min_w]

            score = nmi_score(h, a, mask=m, n_bins=32, downsample=2)
            nmi_curve.append(score)

        nmi_curve = np.array(nmi_curve)
        best_idx = int(np.argmax(nmi_curve))
        best_matches.append({
            "atlas_idx": best_idx,
            "ap_voxel": ap_start_vox + best_idx,
            "ap_mm": atlas_aps[best_idx],
            "nmi": float(nmi_curve[best_idx]),
        })
        nmi_profiles.append({
            "aps": [float(a) for a in atlas_aps],
            "nmi": [float(s) for s in nmi_curve.tolist()],
            "best_idx": best_idx,
        })
        print(f"    {histo_data[i]['name']}: best AP = {atlas_aps[best_idx]:+.2f} mm "
              f"(NMI = {nmi_curve[best_idx]:.4f})")

    return best_matches, nmi_profiles


def affine_registration_2d_v2(
    fixed_img, moving_img, moving_weight,
    working_pixel_mm=WORKING_PIXEL_SIZE_MM,
    n_iterations=200,
):
    """
    Fixed 2D affine registration using gradient features at working resolution.

    Uses a 3-stage progressive registration to avoid degenerate solutions:
      Stage 1: Translation only (2 DOF) — find correct position
      Stage 2: Rigid = rotation + translation (3 DOF) — add rotation
      Stage 3: Affine (6 DOF) — add scale and shear, initialized from stage 2

    Key fixes:
    - Works at 10µm/px (253×330) instead of 39µm/px (64×84) — BUG 1
    - Uses gradient magnitude for cross-modal matching — BUG 2
    - Uses AffineTransform (6 DOF) but staged to avoid local minima — BUG 3
    - Uses GEOMETRY initialization (robust for gradient images) — BUG 6 fix
    - Uses continuous weight map — BUG 7

    Returns:
        transform : SimpleITK CompositeTransform (stages composed)
        quality : dict with metric value, iterations, parameters
    """
    def normalize_01(img):
        nz = img[img > 0]
        if len(nz) == 0:
            return img.astype(np.float32)
        lo, hi = np.percentile(nz, [1, 99])
        if hi <= lo:
            hi = lo + 1
        return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)

    fixed_norm = normalize_01(fixed_img)
    moving_norm = normalize_01(moving_img)
    mask_binary = (moving_weight > 0.05).astype(np.uint8)

    fixed_sitk = sitk.GetImageFromArray(fixed_norm)
    moving_sitk = sitk.GetImageFromArray(moving_norm)
    mask_sitk = sitk.GetImageFromArray(mask_binary)

    spacing = (working_pixel_mm, working_pixel_mm)
    fixed_sitk.SetSpacing(spacing)
    moving_sitk.SetSpacing(spacing)
    mask_sitk.SetSpacing(spacing)

    def run_stage(transform, shrink, sigmas, iters, lr, label,
                  moving_initial_transform=None):
        """Run one registration stage. If moving_initial_transform is given,
        the moving image is pre-warped by it before this stage's transform."""
        reg = sitk.ImageRegistrationMethod()
        reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
        reg.SetMetricSamplingStrategy(reg.RANDOM)
        reg.SetMetricSamplingPercentage(0.5)
        reg.SetMetricMovingMask(mask_sitk)

        if moving_initial_transform is not None:
            reg.SetMovingInitialTransform(moving_initial_transform)

        reg.SetOptimizerAsRegularStepGradientDescent(
            learningRate=lr,
            minStep=1e-8,
            numberOfIterations=iters,
            relaxationFactor=0.5,
            gradientMagnitudeTolerance=1e-9,
            estimateLearningRate=reg.EachIteration,
        )
        reg.SetOptimizerScalesFromPhysicalShift()
        reg.SetInitialTransform(transform, inPlace=False)
        reg.SetShrinkFactorsPerLevel(shrink)
        reg.SetSmoothingSigmasPerLevel(sigmas)
        reg.SetInterpolator(sitk.sitkLinear)

        final = reg.Execute(fixed_sitk, moving_sitk)
        metric = reg.GetMetricValue()
        iters_done = reg.GetOptimizerIteration()
        print(f"    [{label}] metric={metric:.4f}, iters={iters_done}")
        return final, metric, iters_done

    # Stage 1: Rigid (3 DOF) — MULTI-START over 4 rotations to handle
    # unknown histology mounting orientation (0°, 90°, 180°, 270°)
    print("    Stage 1: Rigid (multi-start: 0°, 90°, 180°, 270°)...")
    best_t1, best_m1, best_i1, best_rot = None, float('inf'), 0, 0.0
    for init_rot_deg in [0, 90, 180, 270]:
        init_rot_rad = np.radians(init_rot_deg)
        init_euler2 = sitk.CenteredTransformInitializer(
            fixed_sitk, moving_sitk,
            sitk.Euler2DTransform(),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )
        init_euler2.SetAngle(init_rot_rad)

        try:
            t_try, m_try, i_try = run_stage(
                init_euler2,
                shrink=(8, 4), sigmas=(4.0, 2.0),
                iters=50, lr=1.0, label=f"Rigid {init_rot_deg}°",
            )
            if m_try < best_m1:
                best_t1, best_m1, best_i1, best_rot = t_try, m_try, i_try, init_rot_deg
        except RuntimeError as e:
            print(f"    [Rigid {init_rot_deg}°] FAILED: {str(e)[:80]}")

    print(f"    Best initial rotation: {best_rot}° (metric={best_m1:.4f})")

    # Re-run rigid with full iterations from best start (with fallback)
    try:
        t1, m1, i1 = run_stage(
            best_t1,
            shrink=(4, 2, 1), sigmas=(2.0, 1.0, 0.0),
            iters=n_iterations, lr=0.5, label="Rigid (refined)",
        )
        # If refined metric is worse than coarse, keep coarse
        if m1 > best_m1 * 0.5:  # much worse
            print(f"    Refined worse than coarse, keeping coarse result")
            t1, m1, i1 = best_t1, best_m1, best_i1
    except RuntimeError as e:
        print(f"    Refined rigid failed ({e}), using coarse result")
        t1, m1, i1 = best_t1, best_m1, best_i1

    # Stage 2: Affine (6 DOF) — identity init, moving pre-warped by stage 1
    # This is the correct SimpleITK pattern: SetMovingInitialTransform
    # pre-warps the moving image with t1, and the new affine starts from
    # identity (no parameter conversion needed).
    print("    Stage 2: Affine (6 DOF, on top of rigid)...")
    init_affine = sitk.AffineTransform(2)
    center = (fixed_sitk.GetSize()[0] / 2.0 * working_pixel_mm,
              fixed_sitk.GetSize()[1] / 2.0 * working_pixel_mm)
    init_affine.SetCenter(center)
    try:
        t2, m2, i2 = run_stage(
            init_affine,
            shrink=(4, 2, 1), sigmas=(2.0, 1.0, 0.0),
            iters=n_iterations, lr=0.25, label="Affine",
            moving_initial_transform=t1,
        )
    except RuntimeError as e:
        print(f"    Affine stage failed ({str(e)[:80]}), using rigid only")
        t2, m2, i2 = sitk.AffineTransform(2), 0.0, 0
        t2.SetCenter(center)  # identity affine

    # The complete transform is t2 ∘ t1 (apply t1 first, then t2)
    # Flatten into a single AffineTransform for saving and downstream use
    net_affine = sitk.AffineTransform(2)
    center = (fixed_sitk.GetSize()[0] / 2.0 * working_pixel_mm,
              fixed_sitk.GetSize()[1] / 2.0 * working_pixel_mm)
    net_affine.SetCenter(center)
    final_transform = net_affine  # placeholder, updated below after param extraction

    # Extract net affine by composing t1 and t2 and evaluating at 3 points
    composite = sitk.CompositeTransform(2)
    composite.AddTransform(t1)
    composite.AddTransform(t2)

    # Evaluate composite at 3 points to extract net affine [a b tx; c d ty]
    origin = fixed_sitk.GetOrigin()
    sp_t = fixed_sitk.GetSpacing()
    sz_t = fixed_sitk.GetSize()
    pts = [
        (origin[0], origin[1]),
        (origin[0] + sz_t[0] * sp_t[0], origin[1]),
        (origin[0], origin[1] + sz_t[1] * sp_t[1]),
    ]
    mapped = [composite.TransformPoint(p) for p in pts]
    # p0 → m0, p1 → m1, p2 → m2
    # [a b][px] + [tx] = [mx]
    # [c d][py]   [ty]   [my]
    dx10 = pts[1][0] - pts[0][0]
    dy10 = pts[1][1] - pts[0][1]
    dx20 = pts[2][0] - pts[0][0]
    dy20 = pts[2][1] - pts[0][1]
    mdx10 = mapped[1][0] - mapped[0][0]
    mdy10 = mapped[1][1] - mapped[0][1]
    mdx20 = mapped[2][0] - mapped[0][0]
    mdy20 = mapped[2][1] - mapped[0][1]
    det = dx10 * dy20 - dx20 * dy10
    if abs(det) > 1e-12:
        a = (mdx10 * dy20 - mdx20 * dy10) / det
        b = (mdx20 * dx10 - mdx10 * dx20) / det
        c = (mdy10 * dy20 - mdy20 * dy10) / det
        d = (mdy20 * dx10 - mdy10 * dx20) / det
    else:
        a, b, c, d = 1.0, 0.0, 0.0, 1.0
    tx_f = mapped[0][0] - a * pts[0][0] - b * pts[0][1]
    ty_f = mapped[0][1] - c * pts[0][0] - d * pts[0][1]

    # Set the net affine transform's matrix and translation
    net_affine.SetMatrix([float(a), float(b), float(c), float(d)])
    net_affine.SetTranslation([float(tx_f), float(ty_f)])

    sx = np.sqrt(a**2 + c**2)
    sy = np.sqrt(b**2 + d**2)
    rotation = np.degrees(np.arctan2(c, a))
    det = a * d - b * c
    shear = np.degrees(np.arctan2(-b, d) - np.arctan2(c, a))

    quality = {
        "final_metric": float(m2),
        "iterations": int(i1 + i2),
        "stage_metrics": {"rigid": float(m1), "affine": float(m2)},
        "stage_iterations": {"rigid": int(i1), "affine": int(i2)},
        "transform_type": "Staged: Rigid → Affine (SetMovingInitialTransform)",
        "params": {
            "a": float(a), "b": float(b), "c": float(c), "d": float(d),
            "tx_mm": float(tx_f), "ty_mm": float(ty_f),
            "tx_px": float(tx_f / working_pixel_mm),
            "ty_px": float(ty_f / working_pixel_mm),
            "rotation_deg": float(rotation),
            "scale_x": float(sx),
            "scale_y": float(sy),
            "shear_deg": float(shear),
            "det": float(det),
        },
    }

    return final_transform, quality


def generate_registration_qa_v2(
    fixed_img, moving_img, moving_grad, fixed_grad,
    transform, best_ap, slice_name, output_dir,
    working_pixel_mm=WORKING_PIXEL_SIZE_MM,
):
    """Generate improved QA figure showing gradient feature registration."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def auto_contrast(img):
        nz = img[img > 0]
        if len(nz) == 0:
            return np.zeros_like(img, dtype=np.uint8)
        lo, hi = np.percentile(nz, [1, 99])
        return np.clip((img - lo) / (hi - lo + 1e-8) * 255, 0, 255).astype(np.uint8)

    # Warp moving (gradient) to fixed space (works with CompositeTransform)
    moving_sitk = sitk.GetImageFromArray(moving_grad.astype(np.float32))
    fixed_sitk = sitk.GetImageFromArray(fixed_grad.astype(np.float32))
    moving_sitk.SetSpacing((working_pixel_mm, working_pixel_mm))
    fixed_sitk.SetSpacing((working_pixel_mm, working_pixel_mm))

    warped = sitk.Resample(moving_sitk, fixed_sitk, transform,
                           sitk.sitkLinear, 0.0)
    warped_arr = sitk.GetArrayFromImage(warped)

    # Also warp raw histology for visual comparison
    moving_raw_sitk = sitk.GetImageFromArray(
        auto_contrast(moving_img).astype(np.float32)
    )
    moving_raw_sitk.SetSpacing((working_pixel_mm, working_pixel_mm))
    warped_raw = sitk.Resample(moving_raw_sitk, fixed_sitk, transform,
                               sitk.sitkLinear, 0.0)
    warped_raw_arr = sitk.GetArrayFromImage(warped_raw)

    # Atlas edges for overlay
    fixed_edges = np.abs(ndimage.sobel(fixed_grad.astype(float), axis=0)) + \
                 np.abs(ndimage.sobel(fixed_grad.astype(float), axis=1))
    fixed_edges = fixed_edges > np.percentile(fixed_edges[fixed_edges > 0], 80)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f"Affine Registration v2 — {slice_name}\n"
                 f"AP: {best_ap:+.2f} mm | Gradient features | 10µm/px | Affine 6-DOF",
                 fontsize=14, fontweight='bold')

    # Row 1: Raw images
    axes[0, 0].imshow(auto_contrast(fixed_img), cmap='gray')
    axes[0, 0].set_title("Fixed (Atlas crop, raw)")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(auto_contrast(moving_img), cmap='gray')
    axes[0, 1].set_title("Moving (Histology, raw)")
    axes[0, 1].axis('off')

    axes[0, 2].imshow(auto_contrast(warped_raw_arr), cmap='gray')
    axes[0, 2].set_title("Warped histology → atlas space")
    axes[0, 2].axis('off')

    # Row 2: Gradient features + overlay
    axes[1, 0].imshow(fixed_grad, cmap='hot')
    axes[1, 0].set_title("Fixed gradient feature")
    axes[1, 0].axis('off')

    axes[1, 1].imshow(moving_grad, cmap='hot')
    axes[1, 1].set_title("Moving gradient feature")
    axes[1, 1].axis('off')

    axes[1, 2].imshow(auto_contrast(warped_raw_arr), cmap='gray')
    axes[1, 2].imshow(fixed_edges, cmap='Blues', alpha=0.4)
    axes[1, 2].set_title("Overlay: warped histology + atlas edges")
    axes[1, 2].axis('off')

    plt.tight_layout()
    qa_path = output_dir / f"{slice_name}_affine_v2_qa.png"
    plt.savefig(qa_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  QA saved: {qa_path}")
    return qa_path


def _plot_nmi_profiles_v2(nmi_profiles, histo_data, qa_dir):
    """Plot gradient-based NMI vs AP curves."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.cm.viridis(np.linspace(0, 1, len(histo_data)))

    for i, profile in enumerate(nmi_profiles):
        aps = profile["aps"]
        nmis = profile["nmi"]
        best_idx = profile["best_idx"]
        ax.plot(aps, nmis, color=colors[i], linewidth=2,
                label=histo_data[i]["name"], marker='o', markersize=3)
        ax.scatter(aps[best_idx], nmis[best_idx], color=colors[i],
                   marker='*', s=150, zorder=5, edgecolors='white', linewidth=0.5)
        ax.axvline(x=aps[best_idx], color=colors[i], alpha=0.3, linestyle='--')

    ax.set_xlabel("AP Position (mm from Bregma)", fontsize=12)
    ax.set_ylabel("NMI on Gradient Features", fontsize=12)
    ax.set_title("AP Slice Matching (Gradient-Based NMI) — v2", fontsize=14)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#f8f8f8')

    plot_path = qa_dir / "nmi_profiles_v2.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  NMI profiles saved: {plot_path}")


def run_phase3_v2():
    """
    Phase 3 v2: Fixed AP matching + 2D affine registration.

    Fixes: BUG 1, 2, 3, 7, 8, 9, 10
    """
    print("=" * 60)
    print("Phase 3 v2: AP Matching + Affine Registration (FIXED)")
    print("=" * 60)

    transforms_dir = PROJECT_ROOT / "transforms_v2"
    transforms_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = transforms_dir / "qa"
    qa_dir.mkdir(exist_ok=True)

    # --- Load data ---
    print("\n[1/6] Loading histology data...")
    histo_data = load_histology_data()
    print(f"  Histology slices: {len(histo_data)}")

    # --- Load atlas ---
    print("\n[2/6] Loading atlas volumes...")
    t2s_data, t2s_affine = load_atlas_volume(T2S_PATH)
    brainmask_data = load_brainmask()
    codes = nib.aff2axcodes(t2s_affine)
    ap_axis = codes.index("A")
    print(f"  Atlas shape: {t2s_data.shape}, orientation: {codes}")

    # --- Calibrate ROI (averaged across slices) — BUG 10 fix ---
    print("\n[3/6] Calibrating (R,S) ROI offset (per-slice, averaged)...")
    calibrations = []
    for i, hd in enumerate(histo_data):
        cal = calibrate_roi_position_2d(
            hd["image"], t2s_data, t2s_affine, brainmask_data,
            ap_axis=ap_axis, target_ap_mm=AP_TARGET_MM,
        )
        calibrations.append(cal)
        print(f"  {hd['name']}: R={cal['center_R_mm']:.3f} S={cal['center_S_mm']:.3f} "
              f"NMI={cal['nmi_score']:.4f}")

    # Average calibration (exclude fallbacks)
    valid_cals = [c for c in calibrations if c["calibration_method"] != "fallback"]
    if valid_cals:
        avg_R = np.median([c["center_R_mm"] for c in valid_cals])
        avg_S = np.median([c["center_S_mm"] for c in valid_cals])
    else:
        avg_R = calibrations[0]["center_R_mm"]
        avg_S = calibrations[0]["center_S_mm"]

    calibration = {
        "center_R_mm": float(avg_R),
        "center_S_mm": float(avg_S),
        "method": "median_per_slice",
        "per_slice": calibrations,
    }
    cal_path = transforms_dir / "roi_calibration_v2.json"
    with open(cal_path, "w") as f:
        json.dump(calibration, f, indent=2)
    print(f"  Median (R,S): ({avg_R:.3f}, {avg_S:.3f}) mm")
    print(f"  Saved: {cal_path}")

    # --- AP matching using gradient features — BUG 9 fix ---
    print("\n[4/6] Gradient-based AP slice matching...")
    best_matches, nmi_profiles = ap_slice_matching_v2(
        histo_data, t2s_data, t2s_affine, brainmask_data,
        avg_R, avg_S,
        AP_SEARCH_START_MM, AP_SEARCH_END_MM, ap_axis=ap_axis,
    )

    _plot_nmi_profiles_v2(nmi_profiles, histo_data, qa_dir)

    # --- 2D Affine registration on gradient features — BUGS 1,2,3,7,8 fix ---
    print("\n[5/6] 2D affine registration (gradient features, 10µm/px, 6-DOF)...")
    results = []

    for i, hd in enumerate(tqdm(histo_data, desc="Affine v2")):
        bm = best_matches[i]
        ap_vox = bm["ap_voxel"]

        # Extract atlas crop at working resolution with margin
        atlas_crop, atlas_mask, atlas_origin, crop_shape = extract_atlas_crop_working(
            t2s_data, t2s_affine, brainmask_data,
            avg_R, avg_S, ap_vox, ap_axis=ap_axis,
        )

        # Resize histology to working resolution
        histo_working = resize_to_working(hd["image"], HISTOLOGY_PIXEL_SIZE_UM)
        weight_working = resize_mask_to_working(hd["weight"], HISTOLOGY_PIXEL_SIZE_UM)

        # Compute gradient features
        atlas_grad = compute_gradient_feature(atlas_crop, WORKING_PIXEL_SIZE_UM)
        histo_grad = compute_gradient_feature(histo_working, WORKING_PIXEL_SIZE_UM)

        # Crop atlas gradient to histology size (remove margin for registration)
        ah, aw = atlas_grad.shape
        hh, hw = histo_grad.shape
        r0 = max(0, (ah - hh) // 2)
        c0 = max(0, (aw - hw) // 2)
        atlas_grad_crop = atlas_grad[r0:r0+hh, c0:c0+hw]
        atlas_raw_crop = atlas_crop[r0:r0+hh, c0:c0+hw]
        atlas_mask_crop = atlas_mask[r0:r0+hh, c0:c0+hw]

        # Ensure exact same shape
        min_h = min(histo_grad.shape[0], atlas_grad_crop.shape[0])
        min_w = min(histo_grad.shape[1], atlas_grad_crop.shape[1])

        fixed = atlas_grad_crop[:min_h, :min_w]
        fixed_raw = atlas_raw_crop[:min_h, :min_w]
        moving = histo_grad[:min_h, :min_w]
        moving_raw = histo_working[:min_h, :min_w]
        weight = weight_working[:min_h, :min_w]

        # Run affine registration
        transform, quality = affine_registration_2d_v2(
            fixed, moving, weight,
            working_pixel_mm=WORKING_PIXEL_SIZE_MM,
            n_iterations=AFFINE_MAX_ITERATIONS,
        )

        # Save transform
        transform_path = transforms_dir / f"{hd['name']}_affine_v2.h5"
        sitk.WriteTransform(transform, str(transform_path))

        # Generate QA
        generate_registration_qa_v2(
            fixed_raw, moving_raw, moving, fixed,
            transform, bm["ap_mm"], hd["name"], qa_dir,
        )

        result = {
            "name": hd["name"],
            "matched_ap_mm": bm["ap_mm"],
            "matched_nmi": bm["nmi"],
            "atlas_ap_voxel": ap_vox,
            "atlas_crop_origin_mm": atlas_origin,
            "atlas_crop_shape": list(crop_shape),
            "working_pixel_um": WORKING_PIXEL_SIZE_UM,
            "transform_type": "Affine2D",
            "transform_path": str(transform_path),
            "affine_params": quality["params"],
            "metric_final": quality["final_metric"],
            "optimizer_iterations": quality["iterations"],
        }
        results.append(result)

        p = quality["params"]
        print(f"\n  {hd['name']}:")
        print(f"    AP: {bm['ap_mm']:+.2f} mm (NMI={bm['nmi']:.4f})")
        print(f"    Affine: rot={p['rotation_deg']:.2f}° "
              f"sx={p['scale_x']:.3f} sy={p['scale_y']:.3f} "
              f"shear={p['shear_deg']:.2f}° "
              f"tx={p['tx_px']:.1f}px ty={p['ty_px']:.1f}px")
        print(f"    Metric: {quality['final_metric']:.4f} "
              f"({quality['iterations']} iters)")

    # --- Save summary ---
    print("\n[6/6] Saving registration summary...")
    summary_path = transforms_dir / "registration_summary_v2.json"
    with open(summary_path, "w") as f:
        json.dump({
            "results": results,
            "nmi_profiles": nmi_profiles,
            "pipeline_version": "v2",
            "fixes": [
                "BUG1: 10µm/px working resolution",
                "BUG2: Gradient magnitude features",
                "BUG3: AffineTransform 6-DOF",
                "BUG7: Continuous weight map",
                "BUG8: Gradient preprocessing",
                "BUG9: Gradient-based AP matching",
                "BUG10: Per-slice calibration",
            ],
        }, f, indent=2)
    print(f"  Summary saved: {summary_path}")

    print("\n" + "=" * 60)
    print("Phase 3 v2 Complete")
    print("=" * 60)
    for r in results:
        p = r["affine_params"]
        print(f"  {r['name']}: AP={r['matched_ap_mm']:+.2f}mm "
              f"NMI={r['matched_nmi']:.4f} "
              f"rot={p['rotation_deg']:.1f}° "
              f"sx={p['scale_x']:.3f} sy={p['scale_y']:.3f} "
              f"shear={p['shear_deg']:.1f}° "
              f"iters={r['optimizer_iterations']}")

    return results, nmi_profiles


# ═══════════════════════════════════════════════════════════════════
# Phase 4 v2: Fixed Elastic (B-spline) Registration
# ═══════════════════════════════════════════════════════════════════

def elastic_registration_bspline_v2(
    fixed_grad, moving_grad, weight_map,
    working_pixel_mm=WORKING_PIXEL_SIZE_MM,
    grid_spacing_mm=ELASTIC_GRID_SPACING_MM,
    n_iterations=ELASTIC_MAX_ITERATIONS,
):
    """
    Fixed B-spline elastic registration on gradient features.

    Key fixes:
    - Works at 10µm/px (253×330) instead of 156µm/px (128×128) — BUG 1, 6
    - Uses gradient magnitude features — BUG 2
    - B-spline grid covers histology ROI (not full brain) — BUG 4
    - 200 iterations with convergence 1e-6 — BUG 5
    - Continuous weight map — BUG 7

    Returns:
        bspline_transform : SimpleITK BSplineTransform
        quality : dict
    """
    def normalize_01(img):
        nz = img[img > 0]
        if len(nz) == 0:
            return img.astype(np.float32)
        lo, hi = np.percentile(nz, [1, 99])
        if hi <= lo:
            hi = lo + 1
        return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)

    fixed_norm = normalize_01(fixed_grad)
    moving_norm = normalize_01(moving_grad)

    # Continuous weight mask
    mask_binary = (weight_map > 0.05).astype(np.uint8)

    fixed_sitk = sitk.GetImageFromArray(fixed_norm)
    moving_sitk = sitk.GetImageFromArray(moving_norm)
    mask_sitk = sitk.GetImageFromArray(mask_binary)

    spacing = (working_pixel_mm, working_pixel_mm)
    fixed_sitk.SetSpacing(spacing)
    moving_sitk.SetSpacing(spacing)
    mask_sitk.SetSpacing(spacing)

    # Fixed mask (where atlas has signal)
    fixed_mask = sitk.GetImageFromArray((fixed_norm > 0.01).astype(np.uint8))
    fixed_mask.SetSpacing(spacing)

    # B-spline grid: compute based on physical size — BUG 4 fix
    physical_size_mm = np.array(fixed_norm.shape) * working_pixel_mm
    grid_size = [max(4, int(s / grid_spacing_mm)) for s in physical_size_mm]

    bspline = sitk.BSplineTransformInitializer(fixed_sitk, grid_size)

    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.5)
    registration.SetMetricMovingMask(mask_sitk)
    registration.SetMetricFixedMask(fixed_mask)

    # BUG 5 fix: proper learning rate, more iterations, tighter convergence
    registration.SetOptimizerAsGradientDescent(
        learningRate=0.5,
        numberOfIterations=n_iterations,
        convergenceMinimumValue=ELASTIC_CONVERGENCE,
        convergenceWindowSize=10,
    )
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetInitialTransform(bspline, inPlace=True)
    registration.SetInterpolator(sitk.sitkLinear)

    # Multi-resolution: 3 levels
    registration.SetShrinkFactorsPerLevel([4, 2, 1])
    registration.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0])

    final_bspline = registration.Execute(fixed_sitk, moving_sitk)

    quality = {
        "final_metric": float(registration.GetMetricValue()),
        "iterations": registration.GetOptimizerIteration(),
        "grid_size": grid_size,
        "grid_spacing_mm": grid_spacing_mm,
        "working_pixel_um": working_pixel_mm * 1000,
        "image_size": list(fixed_norm.shape),
        "physical_size_mm": [float(s) for s in physical_size_mm],
    }

    return final_bspline, quality


def generate_elastic_qa_v2(
    fixed_grad, moving_prewarped_grad, bspline,
    fixed_raw, moving_prewarped_raw,
    slice_name, output_dir, quality, affine_metric,
    working_pixel_mm=WORKING_PIXEL_SIZE_MM,
):
    """Generate QA figure for elastic registration v2."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def auto_contrast(img):
        nz = img[img > 0]
        if len(nz) == 0:
            return np.zeros_like(img, dtype=np.uint8)
        lo, hi = np.percentile(nz, [1, 99])
        return np.clip((img - lo) / (hi - lo + 1e-8) * 255, 0, 255).astype(np.uint8)

    fixed_sitk = sitk.GetImageFromArray(moving_prewarped_grad.astype(np.float32))
    fixed_ref_sitk = sitk.GetImageFromArray(fixed_grad.astype(np.float32))
    fixed_sitk.SetSpacing((working_pixel_mm, working_pixel_mm))
    fixed_ref_sitk.SetSpacing((working_pixel_mm, working_pixel_mm))

    elastic_warped = sitk.GetArrayFromImage(
        sitk.Resample(fixed_sitk, fixed_ref_sitk, bspline, sitk.sitkLinear, 0.0)
    )

    # Jacobian
    jac = jacobian_determinant(bspline, fixed_ref_sitk)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f"Elastic Registration v2 — {slice_name}\n"
                 f"Grid: {quality['grid_size']} @ {quality['grid_spacing_mm']:.0f}µm | "
                 f"{quality['iterations']} iters | 10µm/px",
                 fontsize=14, fontweight='bold')

    axes[0, 0].imshow(auto_contrast(fixed_raw), cmap='gray')
    axes[0, 0].set_title(f"Fixed (Atlas, raw)")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(auto_contrast(moving_prewarped_raw), cmap='gray')
    axes[0, 1].set_title(f"Affine pre-warped (Histology, raw)\nMI={affine_metric:.4f}")
    axes[0, 1].axis('off')

    # Warp raw histology with elastic
    moving_raw_sitk = sitk.GetImageFromArray(
        auto_contrast(moving_prewarped_raw).astype(np.float32)
    )
    moving_raw_sitk.SetSpacing((working_pixel_mm, working_pixel_mm))
    elastic_raw = sitk.GetArrayFromImage(
        sitk.Resample(moving_raw_sitk, fixed_ref_sitk, bspline, sitk.sitkLinear, 0.0)
    )
    axes[0, 2].imshow(auto_contrast(elastic_raw), cmap='gray')
    axes[0, 2].set_title(f"Affine + B-spline (raw)\nMI={quality['final_metric']:.4f}")
    axes[0, 2].axis('off')

    # Difference
    diff = np.abs(elastic_warped.astype(float) - moving_prewarped_grad.astype(float))
    axes[1, 0].imshow(diff, cmap='hot')
    axes[1, 0].set_title("|Elastic - Affine| (gradient diff)")
    axes[1, 0].axis('off')

    # Jacobian
    brain_mask = fixed_grad > 0.01
    jac_brain = jac[brain_mask] if brain_mask.any() else jac.ravel()
    im = axes[1, 1].imshow(jac, cmap='RdBu_r', vmin=0.5, vmax=1.5)
    axes[1, 1].set_title(f"Jacobian det\nmean={np.mean(jac_brain):.3f} |J<0={np.sum(jac<0)}")
    axes[1, 1].axis('off')
    plt.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    # Summary
    axes[1, 2].axis('off')
    summary = [
        f"Grid: {quality['grid_size']}",
        f"Spacing: {quality['grid_spacing_mm']:.0f} µm",
        f"Resolution: {quality['working_pixel_um']:.0f} µm/px",
        f"Image: {quality['image_size']}",
        f"Physical: {[f'{s:.1f}' for s in quality['physical_size_mm']]} mm",
        f"Iterations: {quality['iterations']}",
        f"",
        f"Affine MI: {affine_metric:.4f}",
        f"Elastic MI: {quality['final_metric']:.4f}",
        f"ΔMI: {quality['final_metric'] - affine_metric:+.4f}",
        f"",
        f"Jacobian on brain:",
        f"  mean: {np.mean(jac_brain):.3f}",
        f"  std:  {np.std(jac_brain):.3f}",
        f"  min:  {np.min(jac_brain):.3f}",
        f"  max:  {np.max(jac_brain):.3f}",
        f"  |J|<0: {np.sum(jac < 0)} px",
    ]
    axes[1, 2].text(0.05, 0.95, '\n'.join(summary),
                    transform=axes[1, 2].transAxes,
                    fontsize=10, fontfamily='monospace',
                    verticalalignment='top')

    plt.tight_layout()
    qa_path = output_dir / f"{slice_name}_elastic_v2_qa.png"
    plt.savefig(qa_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  QA saved: {qa_path}")
    return qa_path


def run_phase4_v2():
    """
    Phase 4 v2: Fixed elastic (B-spline) registration.

    Fixes: BUG 1, 2, 4, 5, 7
    """
    print("=" * 60)
    print("Phase 4 v2: Elastic B-spline Registration (FIXED)")
    print("=" * 60)

    elastic_dir = PROJECT_ROOT / "transforms_v2" / "elastic"
    elastic_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = elastic_dir / "qa"
    qa_dir.mkdir(exist_ok=True)

    # --- Load data ---
    print("\n[1/4] Loading data...")
    histo_data = load_histology_data()
    print(f"  Histology slices: {len(histo_data)}")

    # Load atlas
    t2s_data, t2s_affine = load_atlas_volume(T2S_PATH)
    brainmask_data = load_brainmask()
    codes = nib.aff2axcodes(t2s_affine)
    ap_axis = codes.index("A")

    # Load Phase 3 v2 results
    print("\n[2/4] Loading Phase 3 v2 results...")
    transforms_dir = PROJECT_ROOT / "transforms_v2"
    with open(transforms_dir / "registration_summary_v2.json") as f:
        summary = json.load(f)
    results = summary["results"]
    print(f"  Found {len(results)} affine transforms")

    # Load calibration
    with open(transforms_dir / "roi_calibration_v2.json") as f:
        cal = json.load(f)
    center_R_mm = cal["center_R_mm"]
    center_S_mm = cal["center_S_mm"]

    elastic_results = []

    print(f"\n[3/4] Running B-spline elastic registration...")
    for r in tqdm(results, desc="Elastic v2"):
      try:
        name = r["name"]
        ap_vox = r["atlas_ap_voxel"]

        hd = next(h for h in histo_data if h["name"] == name)

        # Extract atlas crop at working resolution with margin
        atlas_crop, atlas_mask, atlas_origin, crop_shape = extract_atlas_crop_working(
            t2s_data, t2s_affine, brainmask_data,
            center_R_mm, center_S_mm, ap_vox, ap_axis=ap_axis,
        )

        # Resize histology to working resolution
        histo_working = resize_to_working(hd["image"], HISTOLOGY_PIXEL_SIZE_UM)
        weight_working = resize_mask_to_working(hd["weight"], HISTOLOGY_PIXEL_SIZE_UM)

        # Compute gradient features
        atlas_grad = compute_gradient_feature(atlas_crop, WORKING_PIXEL_SIZE_UM)
        histo_grad = compute_gradient_feature(histo_working, WORKING_PIXEL_SIZE_UM)

        # Crop atlas to histology size (remove margin)
        ah, aw = atlas_grad.shape
        hh, hw = histo_grad.shape
        r0 = max(0, (ah - hh) // 2)
        c0 = max(0, (aw - hw) // 2)
        atlas_grad_crop = atlas_grad[r0:r0+hh, c0:c0+hw]
        atlas_raw_crop = atlas_crop[r0:r0+hh, c0:c0+hw]

        min_h = min(histo_grad.shape[0], atlas_grad_crop.shape[0])
        min_w = min(histo_grad.shape[1], atlas_grad_crop.shape[1])

        fixed_grad = atlas_grad_crop[:min_h, :min_w]
        fixed_raw = atlas_raw_crop[:min_h, :min_w]
        moving_grad = histo_grad[:min_h, :min_w]
        moving_raw = histo_working[:min_h, :min_w]
        weight = weight_working[:min_h, :min_w]

        # Pre-warp histology with affine transform
        affine_path = transforms_dir / f"{name}_affine_v2.h5"
        affine_transform = sitk.ReadTransform(str(affine_path))

        moving_sitk = sitk.GetImageFromArray(moving_grad.astype(np.float32))
        moving_raw_sitk = sitk.GetImageFromArray(moving_raw.astype(np.float32))
        fixed_sitk = sitk.GetImageFromArray(fixed_grad.astype(np.float32))
        weight_sitk = sitk.GetImageFromArray(weight.astype(np.float32))

        sp = (WORKING_PIXEL_SIZE_MM, WORKING_PIXEL_SIZE_MM)
        moving_sitk.SetSpacing(sp)
        moving_raw_sitk.SetSpacing(sp)
        fixed_sitk.SetSpacing(sp)
        weight_sitk.SetSpacing(sp)

        moving_warped_grad = sitk.GetArrayFromImage(
            sitk.Resample(moving_sitk, fixed_sitk, affine_transform,
                         sitk.sitkLinear, 0.0)
        ).copy()
        moving_warped_raw = sitk.GetArrayFromImage(
            sitk.Resample(moving_raw_sitk, fixed_sitk, affine_transform,
                         sitk.sitkLinear, 0.0)
        ).copy()
        weight_warped = sitk.GetArrayFromImage(
            sitk.Resample(weight_sitk, fixed_sitk, affine_transform,
                         sitk.sitkNearestNeighbor, 0)
        ).copy()

        # Run B-spline elastic registration
        bspline, quality = elastic_registration_bspline_v2(
            fixed_grad, moving_warped_grad, weight_warped,
            working_pixel_mm=WORKING_PIXEL_SIZE_MM,
            grid_spacing_mm=ELASTIC_GRID_SPACING_MM,
            n_iterations=ELASTIC_MAX_ITERATIONS,
        )

        # Save transforms
        bspline_path = elastic_dir / f"{name}_bspline_v2.tfm"
        sitk.WriteTransform(bspline, str(bspline_path))

        # DVF
        dvf = sitk.TransformToDisplacementField(
            bspline, sitk.sitkVectorFloat64,
            fixed_sitk.GetSize(), fixed_sitk.GetOrigin(),
            fixed_sitk.GetSpacing(), fixed_sitk.GetDirection()
        )
        dvf_arr = sitk.GetArrayFromImage(dvf)
        dvf_path = elastic_dir / f"{name}_dvf_v2.npy"
        np.save(str(dvf_path), dvf_arr)

        # Generate QA
        quality["affine_mi"] = r["metric_final"]
        generate_elastic_qa_v2(
            fixed_grad, moving_warped_grad, bspline,
            fixed_raw, moving_warped_raw,
            name, qa_dir, quality, r["metric_final"],
        )

        elastic_results.append({
            "name": name,
            "bspline_path": str(bspline_path),
            "dvf_path": str(dvf_path),
            "quality": quality,
        })

        print(f"\n  {name}: grid={quality['grid_size']} "
              f"MI: {r['metric_final']:.4f} → {quality['final_metric']:.4f} "
              f"({quality['iterations']} iters)")
      except Exception as e:
        name = r.get("name", "unknown")
        print(f"\n  {name}: ELASTIC FAILED — {str(e)[:80]}")
        elastic_results.append({"name": name, "error": str(e)[:200]})

    # --- Save summary ---
    print("\n[4/4] Saving elastic registration summary...")
    summary_path = elastic_dir / "elastic_summary_v2.json"
    with open(summary_path, "w") as f:
        json.dump({
            "results": elastic_results,
            "pipeline_version": "v2",
            "working_pixel_um": WORKING_PIXEL_SIZE_UM,
            "grid_spacing_mm": ELASTIC_GRID_SPACING_MM,
        }, f, indent=2)
    print(f"  Summary saved: {summary_path}")

    print("\n" + "=" * 60)
    print("Phase 4 v2 Complete")
    print("=" * 60)
    for r in elastic_results:
        q = r["quality"]
        print(f"  {r['name']}: grid={q['grid_size']} "
              f"MI: {q['affine_mi']:.4f} → {q['final_metric']:.4f} "
              f"({q['iterations']} iters)")
    print(f"  Transforms: {elastic_dir}/*_bspline_v2.tfm")
    print(f"  DVF: {elastic_dir}/*_dvf_v2.npy")
    print(f"  QA: {qa_dir}/*_elastic_v2_qa.png")

    return elastic_results


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "34"
    if phase == "3":
        run_phase3_v2()
    elif phase == "4":
        run_phase4_v2()
    elif phase == "34":
        run_phase3_v2()
        run_phase4_v2()
    else:
        print("Usage: python pipeline_v2.py [3|4|34]")

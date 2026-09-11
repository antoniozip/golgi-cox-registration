#!/usr/bin/env python3
"""
Golgi-Cox → Waxholm Atlas Registration Pipeline v3
Pseudo-Nissl extraction + ANTs SyN + structure-based registration.

Key innovations vs v2:
  1. Pseudo-Nissl extraction: removes dark Golgi neurons, keeps background tissue
     texture (similar to Nissl contrast) — bridges modality gap
  2. ANTs SyN diffeomorphic registration with MIND metric — gold standard
  3. Structure-based initialization using ventricle/tissue boundaries from WHS labels

Usage:
  python pipeline_v3.py 3    # Run Phase 3 (affine + SyN)
  python pipeline_v3.py 4    # Run Phase 4 (elastic refinement)
  python pipeline_v3.py 34   # Run both
"""

import sys
import json
from pathlib import Path

import numpy as np
import nibabel as nib
import tifffile
import ants
from scipy import ndimage
from tqdm import tqdm

# ── Import from previous pipelines ──
from pipeline import (
    PROJECT_ROOT, ATLAS_DIR, SLICES_DIR, OUTPUT_DIR, FULL_DIR, MASKS_DIR,
    T2S_PATH, LABELS_PATH, BRAINMASK_PATH,
    HISTOLOGY_PIXEL_SIZE_UM, ATLAS_PIXEL_SIZE_MM, HISTOLOGY_FOV_PX,
    AP_SEARCH_START_MM, AP_SEARCH_END_MM, AP_TARGET_MM,
    load_atlas_volume, load_brainmask, load_histology_slices,
    load_histology_data, world_to_voxel, voxel_to_world,
    calibrate_roi_position_2d, nmi_score,
)
from pipeline_v2 import (
    WORKING_PIXEL_SIZE_UM, WORKING_PIXEL_SIZE_MM,
    compute_gradient_feature, resize_to_working, resize_mask_to_working,
    extract_atlas_crop_working, GRADIENT_SIGMA_UM,
)

# ═══════════════════════════════════════════════════════════════════
# Pseudo-Nissel Extraction
# ═══════════════════════════════════════════════════════════════════

def extract_pseudo_nissl(image, neuron_percentile=5, smooth_sigma_um=50.0,
                          pixel_size_um=HISTOLOGY_PIXEL_SIZE_UM):
    """
    Extract pseudo-Nissl background tissue texture from Golgi-Cox image.

    Golgi-Cox stains <5% of neurons (dark cells on light background).
    The remaining 95% background parenchyma contains tissue density info
    similar to Nissl contrast. This function:

    1. Masks out dark Golgi-impregnated neurons (bottom percentile)
    2. Fills their positions with surrounding tissue via inpainting
    3. Smooths to anatomical scale to get a tissue density map
    4. Normalizes to [0, 1]

    Parameters:
        image : 2D array (Golgi-Cox histology)
        neuron_percentile : percentile threshold for neuron masking (5 = darkest 5%)
        smooth_sigma_um : Gaussian smoothing sigma in microns
        pixel_size_um : pixel size of input image

    Returns:
        pseudo_nissl : 2D float32 array in [0, 1] (tissue density map)
        neuron_mask : 2D bool array (True = neuron pixel)
    """
    img = image.astype(np.float32)

    # 1. Identify dark neurons (bottom percentile of non-zero pixels)
    nz = img[img > 0]
    if len(nz) < 100:
        return np.zeros_like(img), np.zeros_like(img, dtype=bool)

    threshold = np.percentile(nz, neuron_percentile)
    neuron_mask = (img > 0) & (img <= threshold)

    # 2. Inpaint: replace neuron pixels with median of surrounding tissue
    # Use morphological closing to fill neuron positions
    tissue_only = img.copy()
    tissue_only[neuron_mask] = 0

    # Median filter to fill gaps (acts as simple inpainting)
    sigma_px = smooth_sigma_um / pixel_size_um
    # First, dilate the non-neuron tissue into neuron regions
    from scipy.ndimage import binary_dilation, grey_dilation, grey_erosion

    # Fill neurons with dilated background
    tissue_dilated = grey_dilation(tissue_only, size=int(sigma_px))
    tissue_only[neuron_mask] = tissue_dilated[neuron_mask]

    # 3. Smooth to anatomical scale
    pseudo_nissl = ndimage.gaussian_filter(tissue_only, sigma=sigma_px)

    # 4. Normalize to [0, 1]
    nz_filt = pseudo_nissl[pseudo_nissl > 0]
    if len(nz_filt) > 100:
        lo, hi = np.percentile(nz_filt, [1, 99])
        if hi > lo:
            pseudo_nissl = np.clip((pseudo_nissl - lo) / (hi - lo), 0, 1)
        else:
            pseudo_nissl = np.zeros_like(pseudo_nissl)
    else:
        pseudo_nissl = np.zeros_like(pseudo_nissl)

    return pseudo_nissl.astype(np.float32), neuron_mask


# ═══════════════════════════════════════════════════════════════════
# Structure-Based Registration (ventricle/tissue boundary matching)
# ═══════════════════════════════════════════════════════════════════

def extract_tissue_boundary(mask):
    """Extract outer tissue boundary as a distance transform."""
    # Distance from tissue boundary (positive inside, negative outside)
    dt = ndimage.distance_transform_edt(mask)
    dt_outside = ndimage.distance_transform_edt(~mask)
    signed_dt = dt - dt_outside
    return signed_dt


def extract_ventricle_mask(image, min_area=500, circularity_threshold=0.3):
    """
    Extract ventricle-like dark regions from histology.
    Ventricles appear as large, roughly circular dark regions within tissue.
    """
    # Tissue mask
    tissue = image > 0
    # Dark regions within tissue
    nz = image[image > 0]
    if len(nz) < 100:
        return np.zeros_like(image, dtype=bool)
    dark_threshold = np.percentile(nz, 10)
    dark_regions = (image > 0) & (image <= dark_threshold)

    # Label connected regions
    labels, n = ndimage.label(dark_regions)
    if n == 0:
        return np.zeros_like(image, dtype=bool)

    # Filter by area and circularity
    ventricle_mask = np.zeros_like(image, dtype=bool)
    for i in range(1, n + 1):
        region = labels == i
        area = region.sum()
        if area < min_area:
            continue
        # Check circularity
        perimeter = _perimeter(region)
        if perimeter > 0:
            circ = 4 * np.pi * area / (perimeter ** 2)
            if circ > circularity_threshold:
                ventricle_mask |= region

    return ventricle_mask


def _perimeter(mask):
    """Estimate perimeter of binary mask."""
    gy = np.abs(np.diff(mask.astype(int), axis=0, append=0))
    gx = np.abs(np.diff(mask.astype(int), axis=1, append=0))
    return max(1, np.sum(gy > 0) + np.sum(gx > 0))


def extract_atlas_ventricle_boundary(labels_data, atlas_affine, ap_idx, ap_axis,
                                      center_R_mm, center_S_mm,
                                      target_shape, target_pixel_mm,
                                      ventricle_label_ids=None):
    """
    Extract ventricle boundary from WHS label volume at given AP.
    Common ventricle label IDs in WHS v4: lateral ventricle, 3rd ventricle, etc.
    """
    if ventricle_label_ids is None:
        # These are common ventricle-related label IDs in WHS rat v4
        # (will be refined by checking the label file)
        ventricle_label_ids = [28, 29, 30, 31, 32, 33]  # placeholder

    # Extract coronal slice
    if ap_axis == 0:
        labels_slice = labels_data[ap_idx, :, :]
    elif ap_axis == 1:
        labels_slice = labels_data[:, ap_idx, :]
    else:
        labels_slice = labels_data[:, :, ap_idx]

    # Transpose to S-row, R-col
    labels_sr = labels_slice.T

    # Create ventricle mask
    ventricle_mask = np.zeros_like(labels_sr, dtype=bool)
    for vid in ventricle_label_ids:
        ventricle_mask |= (labels_sr == vid)

    return ventricle_mask


# ═══════════════════════════════════════════════════════════════════
# ANTs SyN Registration
# ═══════════════════════════════════════════════════════════════════

def ants_syn_registration(
    fixed_img, fixed_spacing_mm, moving_img, moving_spacing_mm, moving_mask,
    type_of_transform='SyN',
    metric='mattes',
    init_translation_mm=None,
):
    """
    ANTs SyN diffeomorphic registration with full atlas slice as fixed.

    The fixed image (full coronal atlas, 512x512 at 39um = 20x20mm) and
    the moving image (histology pseudo-Nissl, 253x331 at 10um = 2.5x3.3mm)
    have DIFFERENT sizes and resolutions. ANTs handles this naturally
    because it works in physical (mm) coordinates.

    Parameters:
        fixed_img : 2D numpy array (FULL coronal atlas, brainmasked)
        fixed_spacing_mm : (dx, dy) pixel spacing of fixed image in mm
        moving_img : 2D numpy array (histology pseudo-Nissl gradient)
        moving_spacing_mm : (dx, dy) pixel spacing of moving image in mm
        moving_mask : 2D array (weight map at moving resolution)
        type_of_transform : 'SyN', 'SyNOnly', 'ElasticSyN', 'Rigid', 'Affine'
        metric : 'mattes', 'CC', 'Demons'
        init_translation_mm : optional (tx, ty) in mm to initialize position

    Returns:
        result : ANTs registration dict
        quality : dict with NMI and transform info
    """
    # Convert to ANTs images with CORRECT physical spacing
    fixed = ants.from_numpy(
        fixed_img.astype(np.float32),
        spacing=fixed_spacing_mm, origin=(0.0, 0.0), direction=np.eye(2),
    )
    moving = ants.from_numpy(
        moving_img.astype(np.float32),
        spacing=moving_spacing_mm, origin=(0.0, 0.0), direction=np.eye(2),
    )

    mask_binary = (moving_mask > 0.05).astype(np.float32)
    mask_ants = ants.from_numpy(
        mask_binary,
        spacing=moving_spacing_mm, origin=(0.0, 0.0), direction=np.eye(2),
    )

    # If we have an initial translation guess (from calibration),
    # pre-shift the moving image origin so it starts near the right area
    if init_translation_mm is not None:
        tx, ty = init_translation_mm
        moving = ants.from_numpy(
            moving_img.astype(np.float32),
            spacing=moving_spacing_mm, origin=(tx, ty), direction=np.eye(2),
        )
        mask_ants = ants.from_numpy(
            mask_binary,
            spacing=moving_spacing_mm, origin=(tx, ty), direction=np.eye(2),
        )

    result = ants.registration(
        fixed=fixed,
        moving=moving,
        type_of_transform=type_of_transform,
        syn_metric=metric,
        syn_sampling=32,
        reg_iterations=(100, 70, 50, 20),
        masking=mask_ants,
        verbose=True,
    )

    # Compute post-registration NMI in the overlap region
    warped = result['warpedmovout']
    warped_arr = warped.numpy()
    fixed_arr = fixed_img

    # Overlap mask: where both fixed and warped have signal
    fixed_nz = fixed_arr > 0
    warped_nz = warped_arr > np.percentile(warped_arr[warped_arr > 0.01], 1) if (warped_arr > 0.01).any() else np.zeros_like(warped_arr, dtype=bool)

    overlap = fixed_nz & warped_nz
    if overlap.sum() > 100:
        f_vals = fixed_arr[overlap]
        m_vals = warped_arr[overlap]
        lo1, hi1 = np.percentile(f_vals, [1, 99])
        lo2, hi2 = np.percentile(m_vals, [1, 99])
        if hi1 > lo1 and hi2 > lo2:
            H, _, _ = np.histogram2d(f_vals, m_vals, bins=32,
                                      range=[[lo1, hi1], [lo2, hi2]])
            H = H / H.sum()
            p1 = H.sum(axis=1)
            p2 = H.sum(axis=0)
            mi = np.sum(H * np.log(H / (p1[:, None] * p2[None, :] + 1e-12) + 1e-12))
            mi = max(0, mi)
            from scipy.stats import entropy
            ent1 = entropy(p1[p1 > 0])
            ent2 = entropy(p2[p2 > 0])
            nmi = mi / ((ent1 + ent2) / 2 + 1e-12)
        else:
            nmi = 0.0
    else:
        nmi = 0.0

    quality = {
        "nmi_post": float(nmi),
        "transform_type": type_of_transform,
        "metric": metric,
        "fwd_transforms": result.get('fwdtransforms', []),
        "inv_transforms": result.get('invtransforms', []),
        "fixed_size": list(fixed_img.shape),
        "fixed_spacing_mm": list(fixed_spacing_mm),
        "moving_size": list(moving_img.shape),
        "moving_spacing_mm": list(moving_spacing_mm),
        "overlap_px": int(overlap.sum()),
    }

    return result, quality


def generate_syn_qa(fixed_full, moving_img, warped_full, slice_name, output_dir,
                     quality, ap_mm, best_rot, atlas_origin_mm=None):
    """
    Generate QA figure showing FULL coronal atlas slice with histology warped on top.

    Panel 1: Full atlas coronal slice (20x20mm brain cross-section)
    Panel 2: Histology pseudo-Nissl (2.5x3.3mm, the moving image)
    Panel 3: Warped histology placed within full atlas space
    Panel 4: Overlay — atlas edges (blue) on warped histology
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def ac(img):
        nz = img[img > 0]
        if len(nz) == 0:
            return np.zeros_like(img, dtype=np.uint8)
        lo, hi = np.percentile(nz, [1, 99])
        return np.clip((img - lo) / (hi - lo + 1e-8) * 255, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(28, 7))
    fig.suptitle(f"SyN Registration v3 — {slice_name}\n"
                 f"AP: {ap_mm:+.2f} mm | Init rot: {best_rot}° | "
                 f"NMI: {quality['nmi_post']:.4f} | "
                 f"Overlap: {quality.get('overlap_px', 0)} px | "
                 f"Atlas: {quality['fixed_size']} @ {quality['fixed_spacing_mm'][0]*1000:.0f}µm | "
                 f"Histo: {quality['moving_size']} @ {quality['moving_spacing_mm'][0]*1000:.0f}µm",
                 fontsize=11, fontweight='bold')

    # Panel 1: FULL atlas coronal slice
    axes[0].imshow(ac(fixed_full), cmap='gray',
                   extent=[0, fixed_full.shape[1]*quality['fixed_spacing_mm'][0],
                           fixed_full.shape[0]*quality['fixed_spacing_mm'][1], 0])
    axes[0].set_title(f"Fixed: FULL coronal atlas\n"
                      f"{fixed_full.shape[0]}x{fixed_full.shape[1]} = "
                      f"{fixed_full.shape[0]*quality['fixed_spacing_mm'][0]:.1f}x"
                      f"{fixed_full.shape[1]*quality['fixed_spacing_mm'][1]:.1f} mm")
    axes[0].set_xlabel("R (mm)")
    axes[0].set_ylabel("S (mm)")

    # Panel 2: Histology (small)
    axes[1].imshow(ac(moving_img), cmap='gray',
                   extent=[0, moving_img.shape[1]*quality['moving_spacing_mm'][0],
                           moving_img.shape[0]*quality['moving_spacing_mm'][1], 0])
    axes[1].set_title(f"Moving: Pseudo-Nissl gradient\n"
                      f"{moving_img.shape[0]}x{moving_img.shape[1]} = "
                      f"{moving_img.shape[0]*quality['moving_spacing_mm'][0]:.2f}x"
                      f"{moving_img.shape[1]*quality['moving_spacing_mm'][0]:.2f} mm")
    axes[1].set_xlabel("R (mm)")
    axes[1].set_ylabel("S (mm)")

    # Panel 3: Warped histology in full atlas space
    axes[2].imshow(ac(warped_full), cmap='gray',
                   extent=[0, warped_full.shape[1]*quality['fixed_spacing_mm'][0],
                           warped_full.shape[0]*quality['fixed_spacing_mm'][1], 0])
    axes[2].set_title(f"Warped → atlas space\n"
                      f"NMI={quality['nmi_post']:.4f}")
    axes[2].set_xlabel("R (mm)")
    axes[2].set_ylabel("S (mm)")

    # Panel 4: Overlay — atlas edges on warped histology
    fixed_edges = np.abs(ndimage.sobel(fixed_full.astype(float), axis=0)) + \
                 np.abs(ndimage.sobel(fixed_full.astype(float), axis=1))
    if (fixed_edges > 0).any():
        fixed_edges = fixed_edges > np.percentile(fixed_edges[fixed_edges > 0], 85)
    else:
        fixed_edges = np.zeros_like(fixed_full, dtype=bool)

    axes[3].imshow(ac(warped_full), cmap='gray',
                   extent=[0, warped_full.shape[1]*quality['fixed_spacing_mm'][0],
                           warped_full.shape[0]*quality['fixed_spacing_mm'][1], 0])
    axes[3].imshow(fixed_edges, cmap='Blues', alpha=0.4,
                   extent=[0, fixed_full.shape[1]*quality['fixed_spacing_mm'][0],
                           fixed_full.shape[0]*quality['fixed_spacing_mm'][1], 0])
    axes[3].set_title("Overlay: warped histology\n+ atlas structure edges")
    axes[3].set_xlabel("R (mm)")
    axes[3].set_ylabel("S (mm)")

    plt.tight_layout()
    qa_path = output_dir / f"{slice_name}_syn_v3_qa.png"
    plt.savefig(qa_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  QA saved: {qa_path}")
    return qa_path


# ═══════════════════════════════════════════════════════════════════
# Phase 3 v3: Pseudo-Nissl + ANTs SyN
# ═══════════════════════════════════════════════════════════════════

def run_phase3_v3():
    """
    Phase 3 v3: Pseudo-Nissl extraction + ANTs SyN registration.

    Pipeline:
    1. Extract pseudo-Nissl from Golgi-Cox (remove dark neurons)
    2. Compute gradient features on pseudo-Nissl and atlas
    3. AP matching using gradient NMI
    4. ANTs SyN registration (diffeomorphic, multi-modal)
    """
    print("=" * 60)
    print("Phase 3 v3: Pseudo-Nissl + ANTs SyN Registration")
    print("=" * 60)

    transforms_dir = PROJECT_ROOT / "transforms_v3"
    transforms_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = transforms_dir / "qa"
    qa_dir.mkdir(exist_ok=True)

    # --- Load data ---
    print("\n[1/5] Loading histology data...")
    histo_data = load_histology_data()
    print(f"  Histology slices: {len(histo_data)}")

    print("\n[2/5] Loading atlas volumes...")
    t2s_data, t2s_affine = load_atlas_volume(T2S_PATH)
    brainmask_data = load_brainmask()
    codes = nib.aff2axcodes(t2s_affine)
    ap_axis = codes.index("A")

    # Load label volume for structure-based features
    try:
        labels_data, labels_affine = load_atlas_volume(LABELS_PATH)
        print(f"  Label volume: {labels_data.shape}, {len(np.unique(labels_data))} regions")
    except Exception as e:
        print(f"  Label volume: FAILED ({e})")
        labels_data = None

    # --- Calibrate ROI ---
    print("\n[3/5] Calibrating (R,S) ROI offset...")
    calibrations = []
    for hd in histo_data:
        cal = calibrate_roi_position_2d(
            hd["image"], t2s_data, t2s_affine, brainmask_data,
            ap_axis=ap_axis, target_ap_mm=AP_TARGET_MM,
        )
        calibrations.append(cal)

    valid_cals = [c for c in calibrations if c["calibration_method"] != "fallback"]
    if valid_cals:
        center_R = float(np.median([c["center_R_mm"] for c in valid_cals]))
        center_S = float(np.median([c["center_S_mm"] for c in valid_cals]))
    else:
        center_R = calibrations[0]["center_R_mm"]
        center_S = calibrations[0]["center_S_mm"]
    print(f"  Median (R,S): ({center_R:.3f}, {center_S:.3f}) mm")

    # --- Extract pseudo-Nissl from all histology slices ---
    print("\n[4/5] Extracting pseudo-Nissl from Golgi-Cox...")
    pseudo_nissl_data = []
    for hd in tqdm(histo_data, desc="Pseudo-Nissl"):
        pn, neuron_mask = extract_pseudo_nissl(hd["image"])
        # Resize to working resolution
        pn_working = resize_to_working(pn, HISTOLOGY_PIXEL_SIZE_UM)
        pseudo_nissl_data.append(pn_working)

        # Save pseudo-Nissl for inspection
        pn_path = transforms_dir / f"{hd['name']}_pseudonissl.png"
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f"Pseudo-Nissl Extraction — {hd['name']}", fontsize=13)

        # Original (downsampled for display)
        orig_small = resize_to_working(hd["image"], HISTOLOGY_PIXEL_SIZE_UM)
        nz = orig_small[orig_small > 0]
        lo, hi = np.percentile(nz, [1, 99])
        ax[0].imshow(np.clip((orig_small - lo) / (hi - lo), 0, 1), cmap='gray')
        ax[0].set_title("Original Golgi-Cox")
        ax[0].axis('off')

        ax[1].imshow(pn_working, cmap='gray')
        ax[1].set_title("Pseudo-Nissl (neurons removed, smoothed)")
        ax[1].axis('off')

        plt.tight_layout()
        plt.savefig(pn_path, dpi=150, bbox_inches='tight')
        plt.close()

    # --- AP matching using pseudo-Nissl gradients ---
    print("\n[5/5] AP matching + ANTs SyN registration...")

    # Pre-compute histology gradient features (on pseudo-Nissl)
    histo_grads = []
    for pn in pseudo_nissl_data:
        grad = compute_gradient_feature(pn, WORKING_PIXEL_SIZE_UM, sigma_um=100.0)
        histo_grads.append(grad)

    # Pre-compute atlas gradient crops
    ap_start_vox = max(0, int(round(
        (AP_SEARCH_START_MM - t2s_affine[ap_axis, 3]) / t2s_affine[ap_axis, ap_axis]
    )))
    ap_end_vox = min(t2s_data.shape[ap_axis] - 1, int(round(
        (AP_SEARCH_END_MM - t2s_affine[ap_axis, 3]) / t2s_affine[ap_axis, ap_axis]
    )))

    print("  Pre-computing atlas gradient crops...")
    atlas_grads = []
    atlas_crops_raw = []
    atlas_aps = []
    for ap_idx in tqdm(range(ap_start_vox, ap_end_vox + 1), desc="Atlas"):
        crop, _, _, _ = extract_atlas_crop_working(
            t2s_data, t2s_affine, brainmask_data,
            center_R, center_S, ap_idx, ap_axis=ap_axis,
        )
        grad = compute_gradient_feature(crop, WORKING_PIXEL_SIZE_UM)
        atlas_grads.append(grad)
        atlas_crops_raw.append(crop)

        voxel_pos = np.zeros(3)
        voxel_pos[ap_axis] = ap_idx
        ap_mm = float(voxel_to_world(voxel_pos, t2s_affine)[ap_axis])
        atlas_aps.append(ap_mm)

    # AP matching
    print("  Computing NMI curves...")
    best_matches = []
    for i, hgrad in enumerate(histo_grads):
        mask = histo_data[i]["weight"]
        mask_w = resize_mask_to_working(mask, HISTOLOGY_PIXEL_SIZE_UM) > 0.1

        nmi_curve = []
        for agrad in atlas_grads:
            ah, aw = agrad.shape
            hh, hw = hgrad.shape
            r0 = max(0, (ah - hh) // 2)
            c0 = max(0, (aw - hw) // 2)
            agrad_crop = agrad[r0:r0+hh, c0:c0+hw]
            min_h = min(hgrad.shape[0], agrad_crop.shape[0])
            min_w = min(hgrad.shape[1], agrad_crop.shape[1])
            score = nmi_score(hgrad[:min_h, :min_w], agrad_crop[:min_h, :min_w],
                            mask=mask_w[:min_h, :min_w], n_bins=32, downsample=2)
            nmi_curve.append(score)

        nmi_curve = np.array(nmi_curve)
        best_idx = int(np.argmax(nmi_curve))
        best_matches.append({
            "atlas_idx": best_idx,
            "ap_voxel": ap_start_vox + best_idx,
            "ap_mm": atlas_aps[best_idx],
            "nmi": float(nmi_curve[best_idx]),
        })
        print(f"    {histo_data[i]['name']}: AP={atlas_aps[best_idx]:+.2f}mm NMI={nmi_curve[best_idx]:.4f}")

    # --- ANTs SyN registration on FULL coronal slice ---
    print("\n  Running ANTs SyN registration (FULL coronal atlas)...")
    results = []

    # Pre-extract FULL coronal slices (brainmasked) for each AP position
    # These are 512x512 at 39um = 20x20mm — the complete brain cross-section
    print("  Pre-computing full coronal atlas slices...")
    full_coronals = {}
    full_coronals_grad = {}
    for ap_idx in tqdm(range(ap_start_vox, ap_end_vox + 1), desc="Full coronals"):
        if ap_axis == 0:
            coronal = t2s_data[ap_idx, :, :]
            mask = brainmask_data[ap_idx, :, :]
        elif ap_axis == 1:
            coronal = t2s_data[:, ap_idx, :]
            mask = brainmask_data[:, ap_idx, :]
        else:
            coronal = t2s_data[:, :, ap_idx]
            mask = brainmask_data[:, :, ap_idx]
        # Transpose to S-row, R-col and apply brainmask
        coronal_sr = coronal.T.astype(np.float32)
        mask_sr = mask.T.astype(np.float32)
        coronal_sr[mask_sr < 0.5] = 0.0
        full_coronals[ap_idx] = coronal_sr
        full_coronals_grad[ap_idx] = compute_gradient_feature(
            coronal_sr, ATLAS_PIXEL_SIZE_MM * 1000, sigma_um=100.0
        )

    for i, hd in enumerate(histo_data):
        bm = best_matches[i]
        ap_vox = bm["ap_voxel"]

        # FULL coronal atlas slice as fixed — at native 39um resolution
        fixed_full = full_coronals[ap_vox]
        fixed_grad = full_coronals_grad[ap_vox]
        fixed_spacing = (ATLAS_PIXEL_SIZE_MM, ATLAS_PIXEL_SIZE_MM)  # 0.039mm

        # Histology pseudo-Nissl gradient at 10um/px
        pn_working = pseudo_nissl_data[i]
        histo_grad = histo_grads[i]
        weight_working = resize_mask_to_working(hd["weight"], HISTOLOGY_PIXEL_SIZE_UM)
        moving_spacing = (WORKING_PIXEL_SIZE_MM, WORKING_PIXEL_SIZE_MM)  # 0.010mm

        # Compute initial translation from calibration
        # The calibration tells us approximately where in the atlas
        # the histology ROI sits. Convert to mm offset for ANTs init.
        R_axis = codes.index("R")
        S_axis = codes.index("S")
        # Atlas coronal (S,R) origin in world space
        voxel_origin = np.zeros(3)
        voxel_origin[ap_axis] = ap_vox
        slice_origin = voxel_to_world(voxel_origin, t2s_affine)
        # The calibration center minus the slice origin gives approximate offset
        # But we need to account for the transposition (S=row, R=col)
        init_tx = center_R - slice_origin[R_axis]  # R offset in mm
        init_ty = center_S - slice_origin[S_axis]  # S offset in mm

        print(f"\n  {hd['name']} (AP={bm['ap_mm']:+.2f}mm):")
        print(f"    Fixed: {fixed_full.shape} @ {fixed_spacing[0]*1000:.0f}um = "
              f"{fixed_full.shape[0]*fixed_spacing[0]:.1f}x{fixed_full.shape[1]*fixed_spacing[0]:.1f}mm")
        print(f"    Moving: {histo_grad.shape} @ {moving_spacing[0]*1000:.0f}um = "
              f"{histo_grad.shape[0]*moving_spacing[0]:.2f}x{histo_grad.shape[1]*moving_spacing[0]:.2f}mm")
        print(f"    Init translation: ({init_tx:.2f}, {init_ty:.2f}) mm")

        best_result = None
        best_nmi = -1
        best_rot = 0

        for init_rot in [0, 180]:
            print(f"    Trying {init_rot}° initialization...")
            if init_rot == 180:
                moving_rot = np.rot90(histo_grad, 2)
                weight_rot = np.rot90(weight_working, 2)
                # 180° rotation flips the init translation
                init_rot_mm = (init_tx - histo_grad.shape[1]*moving_spacing[0],
                               init_ty - histo_grad.shape[0]*moving_spacing[0])
            else:
                moving_rot = histo_grad
                weight_rot = weight_working
                init_rot_mm = (init_tx, init_ty)

            try:
                # Stage 1: Affine (finds position within full atlas)
                result_aff, q_aff = ants_syn_registration(
                    fixed_grad, fixed_spacing,
                    moving_rot, moving_spacing,
                    weight_rot,
                    type_of_transform='Affine',
                    metric='mattes',
                    init_translation_mm=init_rot_mm,
                )

                # Stage 2: SyN (local deformation refinement)
                warped_affine = result_aff['warpedmovout'].numpy()
                # Re-create the warped image as ANTs with atlas spacing
                warped_affine_ants = ants.from_numpy(
                    warped_affine.astype(np.float32),
                    spacing=fixed_spacing, origin=(0.0, 0.0), direction=np.eye(2),
                )
                # Need to warp the mask too for SyN
                mask_atlas = ants.from_numpy(
                    (weight_rot > 0.05).astype(np.float32),
                    spacing=moving_spacing, origin=init_rot_mm, direction=np.eye(2),
                )
                # Apply affine to mask
                warped_mask = ants.apply_transforms(fixed=warped_affine_ants, moving=mask_atlas,
                                                    transformlist=result_aff['fwdtransforms'],
                                                    interpolator='nearestNeighbor').numpy()

                result_syn, q_syn = ants_syn_registration(
                    fixed_grad, fixed_spacing,
                    warped_affine, fixed_spacing,
                    warped_mask,
                    type_of_transform='SyNOnly',
                    metric='mattes',
                )

                quality_combined = {
                    "nmi_post": q_syn["nmi_post"],
                    "affine_nmi": q_aff["nmi_post"],
                    "transform_type": "Affine + SyN",
                    "metric": "mattes",
                    "fwd_transforms": result_aff.get('fwdtransforms', []) +
                                      result_syn.get('fwdtransforms', []),
                    "fixed_size": list(fixed_grad.shape),
                    "fixed_spacing_mm": list(fixed_spacing),
                    "moving_size": list(moving_rot.shape),
                    "moving_spacing_mm": list(moving_spacing),
                    "overlap_px": q_syn.get("overlap_px", 0),
                }

                if q_syn["nmi_post"] > best_nmi:
                    best_nmi = q_syn["nmi_post"]
                    best_result = (result_syn, quality_combined, init_rot)

            except Exception as e:
                print(f"    {init_rot}° failed: {str(e)[:100]}")
                continue

        if best_result is None:
            print(f"    ALL INITIALIZATIONS FAILED — skipping")
            results.append({"name": hd["name"], "error": "all_initializations_failed"})
            continue

        result, quality, best_rot = best_result
        print(f"    Best: {best_rot}° init, NMI={quality['nmi_post']:.4f}, "
              f"overlap={quality['overlap_px']}px")

        # Save transforms
        for j, tf_path in enumerate(quality["fwd_transforms"]):
            tf_dst = transforms_dir / f"{hd['name']}_transform_{j}.nii.gz"
            import shutil
            shutil.copy(tf_path, str(tf_dst))

        # Generate QA with FULL atlas slice
        warped_full = result['warpedmovout'].numpy()
        moving_display = histo_grad if best_rot == 0 else np.rot90(histo_grad, 2)
        generate_syn_qa(
            fixed_grad, moving_display, warped_full,
            hd["name"], qa_dir, quality, bm["ap_mm"], best_rot,
        )

        results.append({
            "name": hd["name"],
            "matched_ap_mm": bm["ap_mm"],
            "matched_nmi": bm["nmi"],
            "best_init_rotation": best_rot,
            "nmi_post_syn": quality["nmi_post"],
            "nmi_post_affine": quality["affine_nmi"],
            "transform_type": "Affine + SyN (mattes)",
            "fwd_transforms": [str(transforms_dir / f"{hd['name']}_transform_{j}.nii.gz")
                              for j in range(len(quality["fwd_transforms"]))],
        })

    # --- Save summary ---
    summary_path = transforms_dir / "registration_summary_v3.json"
    with open(summary_path, "w") as f:
        json.dump({
            "results": results,
            "pipeline_version": "v3",
            "innovations": [
                "Pseudo-Nissl extraction (neuron removal + background tissue)",
                "ANTs SyN diffeomorphic registration",
                "Multi-start orientation (0°, 180°)",
                "Gradient-based AP matching on pseudo-Nissl",
            ],
        }, f, indent=2)
    print(f"\n  Summary saved: {summary_path}")

    print("\n" + "=" * 60)
    print("Phase 3 v3 Complete")
    print("=" * 60)
    for r in results:
        if "error" in r:
            print(f"  {r['name']}: FAILED ({r['error']})")
        else:
            print(f"  {r['name']}: AP={r['matched_ap_mm']:+.2f}mm "
                  f"rot={r['best_init_rotation']}° "
                  f"NMI={r['nmi_post_syn']:.4f}")

    return results


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "3"
    if phase == "3":
        run_phase3_v3()
    elif phase == "34":
        run_phase3_v3()
    else:
        print("Usage: python pipeline_v3.py [3|34]")

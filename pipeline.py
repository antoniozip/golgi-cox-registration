#!/usr/bin/env python3
"""
Golgi-Cox to Waxholm Space Rat Brain Atlas Registration Pipeline
Phase 1: Atlas preparation - slice extraction, resampling, feature computation.
"""

import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import tifffile
from scipy import ndimage
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
ATLAS_DIR = PROJECT_ROOT / "atlas"
SLICES_DIR = PROJECT_ROOT / "slices"
OUTPUT_DIR = PROJECT_ROOT / "atlas_slices"
FULL_DIR = PROJECT_ROOT / "atlas_slices_full"
MASKS_DIR = PROJECT_ROOT / "masks"

T2S_PATH = ATLAS_DIR / "WHS_SD_rat_T2star_v1.01.nii.gz"
LABELS_PATH = ATLAS_DIR / "WHS_SD_rat_atlas_v4.01.nii.gz"
BRAINMASK_PATH = ATLAS_DIR / "WHS_SD_rat_brainmask_v1.01.nii.gz"

# Physical parameters
HISTOLOGY_PIXEL_SIZE_UM = 1.6141  # µm/px
ATLAS_PIXEL_SIZE_MM = 0.0390625  # mm (39.0625 µm)
HISTOLOGY_FOV_PX = (1566, 2050)  # rows x cols (H x W in slice plane)

# AP search window (Waxholm Space, mm from Bregma)
AP_SEARCH_START_MM = 1.0   # mm anterior to Bregma
AP_SEARCH_END_MM = 3.5     # mm anterior to Bregma (wider window)

# Target AP for known slice position
AP_TARGET_MM = 2.5  # mm anterior to Bregma

# Full coronal resampling (for registration context)
FULL_CORONAL_PIXEL_SIZE_UM = 5.0  # µm/px — full brain coronal for registration


# ---------------------------------------------------------------------------
# Phase 1: Atlas Slice Extraction and Resampling
# ---------------------------------------------------------------------------

def load_atlas_volume(path):
    """Load a NIfTI volume and return data array + affine."""
    if not path.exists():
        raise FileNotFoundError(f"Atlas file not found: {path}")
    img = nib.load(str(path))
    data = img.get_fdata()
    return data, img.affine


def load_brainmask():
    """Load and threshold the brainmask volume. Returns binary mask (float32)."""
    if not BRAINMASK_PATH.exists():
        raise FileNotFoundError(f"Brainmask not found: {BRAINMASK_PATH}")
    img = nib.load(str(BRAINMASK_PATH))
    data = img.get_fdata()
    if data.ndim == 4:
        data = data[:, :, :, 0]
    return (data > 0.5).astype(np.float32)


def world_to_voxel(coord_mm, affine):
    """Convert world coordinates (mm) to voxel indices using NIfTI affine."""
    # Invert affine (4x4): voxel_coords = inv(affine) * world_coords
    inv_affine = np.linalg.inv(affine)
    # coord_mm can be (N, 3) or (3,)
    coord_mm = np.atleast_2d(coord_mm)
    if coord_mm.shape[1] != 3:
        coord_mm = coord_mm.T
    n = coord_mm.shape[0]
    world = np.column_stack([coord_mm, np.ones(n)])
    voxel = (inv_affine @ world.T)[:3].T
    if voxel.shape[0] == 1:
        return voxel[0]
    return voxel


def voxel_to_world(voxel_idx, affine):
    """Convert voxel indices to world coordinates (mm)."""
    voxel_idx = np.atleast_2d(voxel_idx)
    if voxel_idx.shape[1] != 3:
        voxel_idx = voxel_idx.T
    n = voxel_idx.shape[0]
    voxel = np.column_stack([voxel_idx, np.ones(n)])
    world = (affine @ voxel.T)[:3].T
    if world.shape[0] == 1:
        return world[0]
    return world


def get_atlas_orientation(affine):
    """Return axis labels from NIfTI orientation codes."""
    codes = nib.aff2axcodes(affine)
    return codes


def extract_coronal_slices(data, affine, ap_start_mm, ap_end_mm):
    """
    Extract coronal slices from the atlas volume over an AP range.

    WHS atlas orientation is R-A-S:
      dim0 = Right-Left (X)
      dim1 = Anterior-Posterior (Y)
      dim2 = Superior-Inferior (Z)

    A coronal slice is the (RL, SI) plane at a fixed AP index.

    Returns:
        slices : list of 2D arrays (shape = [dim0, dim2])
        ap_coords_mm : list of AP world coordinates per slice
        slice_indices : list of voxel indices in AP dimension
    """
    codes = get_atlas_orientation(affine)
    ap_axis = codes.index("A")  # should be 1

    data_shape = data.shape
    start_voxel = world_to_voxel(np.array([0, ap_start_mm, 0]), affine)
    end_voxel = world_to_voxel(np.array([0, ap_end_mm, 0]), affine)

    ap_start_idx = max(0, int(np.round(start_voxel[ap_axis])))
    ap_end_idx = min(data_shape[ap_axis] - 1, int(np.round(end_voxel[ap_axis])))

    print(f"AP range: {ap_start_mm:.1f} to {ap_end_mm:.1f} mm")
    print(f"  Voxel indices: {ap_start_idx} to {ap_end_idx}")
    print(f"  Number of atlas slices: {ap_end_idx - ap_start_idx + 1}")

    slices = []
    ap_coords_mm = []
    slice_indices = []

    for ap_idx in range(ap_start_idx, ap_end_idx + 1):
        if ap_axis == 0:
            coronal_slice = data[ap_idx, :, :]
        elif ap_axis == 1:
            coronal_slice = data[:, ap_idx, :]
        else:
            coronal_slice = data[:, :, ap_idx]

        # Get world coordinates for this AP position
        voxel_pos = [0, 0, 0]
        voxel_pos[ap_axis] = ap_idx
        world_pos = voxel_to_world(np.array(voxel_pos), affine)

        slices.append(coronal_slice)
        ap_coords_mm.append(world_pos[ap_axis])
        slice_indices.append(ap_idx)

    return slices, ap_coords_mm, slice_indices


def resample_slice_to_target(slice_2d, affine, ap_idx, ap_axis,
                              target_pixel_size_mm, target_shape, order=3):
    """
    Resample a 2D atlas coronal slice to match the histology pixel size.

    The atlas coronal slice is in (RL, SI) space, and each dimension
    has a physical size from the affine. We compute the physical extent
    and use it to resample to the target pixel size.

    Parameters:
        slice_2d : 2D array (atlas coronal slice)
        affine : 4x4 NIfTI affine
        ap_idx : index of this slice in the AP axis
        ap_axis : which axis is AP (0, 1, or 2)
        target_pixel_size_mm : target pixel size in mm/px
        target_shape : (H, W) desired output shape
        order : spline interpolation order (3=cubic)

    Returns:
        resampled : 2D array at target resolution
        extent_mm : physical extent [(x_min, x_max, y_min, y_max)] in mm
    """
    # Atlas voxel size in mm
    voxel_sizes_mm = np.abs(np.diag(affine)[:3])

    # Determine the two in-plane axes
    # For standard coronal view: rows=S (superior→inferior), cols=R (right→left)
    all_axes = [0, 1, 2]
    in_plane_axes = sorted([a for a in all_axes if a != ap_axis], reverse=True)
    # With ap_axis=1 (A): gives [2, 0] → S first (rows), R second (cols)

    # Physical extent of the coronal slice
    n_voxels_axis0 = slice_2d.shape[0]
    n_voxels_axis1 = slice_2d.shape[1]

    phys_size_0 = n_voxels_axis0 * voxel_sizes_mm[in_plane_axes[0]]
    phys_size_1 = n_voxels_axis1 * voxel_sizes_mm[in_plane_axes[1]]

    target_rows = target_shape[0]
    target_cols = target_shape[1]

    # Zoom factors for each in-plane axis
    zoom_factor_0 = (n_voxels_axis0 / phys_size_0) * target_pixel_size_mm * target_rows / n_voxels_axis0
    zoom_factor_1 = (n_voxels_axis1 / phys_size_1) * target_pixel_size_mm * target_cols / n_voxels_axis1

    # Alternative: compute zoom directly from physical pixel sizes
    zoom_0 = voxel_sizes_mm[in_plane_axes[0]] / target_pixel_size_mm
    zoom_1 = voxel_sizes_mm[in_plane_axes[1]] / target_pixel_size_mm

    resampled = ndimage.zoom(slice_2d, (zoom_0, zoom_1), order=order)

    # Crop or pad to target shape
    if resampled.shape[0] > target_rows:
        start_r = (resampled.shape[0] - target_rows) // 2
        resampled = resampled[start_r:start_r + target_rows, :]
    elif resampled.shape[0] < target_rows:
        pad_r = (target_rows - resampled.shape[0]) // 2
        resampled = np.pad(resampled, ((pad_r, target_rows - resampled.shape[0] - pad_r), (0, 0)),
                          mode='constant', constant_values=0)

    if resampled.shape[1] > target_cols:
        start_c = (resampled.shape[1] - target_cols) // 2
        resampled = resampled[:, start_c:start_c + target_cols]
    elif resampled.shape[1] < target_cols:
        pad_c = (target_cols - resampled.shape[1]) // 2
        resampled = np.pad(resampled, ((0, 0), (pad_c, target_cols - resampled.shape[1] - pad_c)),
                          mode='constant', constant_values=0)

    extent_mm = (
        0, phys_size_0,
        0, phys_size_1,
    )

    return resampled, extent_mm


def resample_slice_centered(slice_2d, affine, ap_idx, ap_axis,
                             target_pixel_size_mm, target_shape, center_mm,
                             order=3):
    """
    Resample a 2D atlas coronal slice centered at a specific world coordinate,
    matching the histology pixel size and FOV.

    Parameters:
        slice_2d : 2D array (full atlas coronal slice)
        affine : 4x4 NIfTI affine
        ap_idx : index of this slice in the AP axis
        ap_axis : which axis is AP (0, 1, or 2)
        target_pixel_size_mm : target pixel size in mm/px
        target_shape : (H, W) desired output shape
        center_mm : (center_x_mm, center_y_mm) world coordinates for image center
        order : spline interpolation order

    Returns:
        resampled : 2D array at target resolution
    """
    voxel_sizes_mm = np.abs(np.diag(affine)[:3])
    all_axes = [0, 1, 2]
    in_plane_axes = [a for a in all_axes if a != ap_axis]

    # Physical extent of target FOV
    target_height_mm = target_shape[0] * target_pixel_size_mm
    target_width_mm = target_shape[1] * target_pixel_size_mm

    # Center in world space
    cx, cy = center_mm

    # Voxel coordinates for the center (in full atlas space)
    center_voxel = np.zeros(3)
    center_voxel[in_plane_axes[0]] = cx
    center_voxel[in_plane_axes[1]] = cy
    center_voxel[ap_axis] = 0  # doesn't matter for coronal

    center_vox = world_to_voxel(center_voxel, affine)

    # Half-extent in atlas voxels
    half_h_vox = target_height_mm / 2 / voxel_sizes_mm[in_plane_axes[0]]
    half_w_vox = target_width_mm / 2 / voxel_sizes_mm[in_plane_axes[1]]

    # Bounding box in atlas voxel space
    r_start = max(0, int(np.floor(center_vox[in_plane_axes[0]] - half_h_vox)))
    r_end = min(slice_2d.shape[0], int(np.ceil(center_vox[in_plane_axes[0]] + half_h_vox)))
    c_start = max(0, int(np.floor(center_vox[in_plane_axes[1]] - half_w_vox)))
    c_end = min(slice_2d.shape[1], int(np.ceil(center_vox[in_plane_axes[1]] + half_w_vox)))

    # Extract ROI from atlas
    roi = slice_2d[r_start:r_end, c_start:c_end]

    # Scale factors to match target pixel size
    scale_r = voxel_sizes_mm[in_plane_axes[0]] / target_pixel_size_mm
    scale_c = voxel_sizes_mm[in_plane_axes[1]] / target_pixel_size_mm

    zoomed = ndimage.zoom(roi, (scale_r, scale_c), order=order)

    # Center-crop or pad to target shape
    result = np.full(target_shape, 0.0, dtype=np.float32)
    r0 = max(0, (zoomed.shape[0] - target_shape[0]) // 2)
    c0 = max(0, (zoomed.shape[1] - target_shape[1]) // 2)
    r1 = r0 + min(target_shape[0], zoomed.shape[0])
    c1 = c0 + min(target_shape[1], zoomed.shape[1])

    dr0 = max(0, (target_shape[0] - zoomed.shape[0]) // 2)
    dc0 = max(0, (target_shape[1] - zoomed.shape[1]) // 2)
    dr1 = dr0 + (r1 - r0)
    dc1 = dc0 + (c1 - c0)

    result[dr0:dr1, dc0:dc1] = zoomed[r0:r1, c0:c1]

    # Crop box in atlas voxel coordinates (r_start, r_end, c_start, c_end)
    crop_box = (int(r_start), int(r_end), int(c_start), int(c_end))

    return result, crop_box


def resample_full_coronal(coronal_full, brainmask_coronal, target_pixel_size_mm, ap_axis, order=3):
    """
    Extract the FULL atlas coronal slice, transpose to S-row R-col
    orientation, and apply brainmask to exclude non-nervous tissue.

    Returns:
        resampled : 2D float32 array (masked full brain, S rows, R cols)
    """
    coronal_sr = coronal_full.T.astype(np.float32)
    mask_sr = brainmask_coronal.T.astype(np.float32)
    coronal_sr[mask_sr < 0.5] = 0
    return coronal_sr


def precompute_features(atlas_slice, method="gradient_magnitude"):
    """
    Precompute feature maps from an atlas slice for registration metrics.

    Options:
      - "gradient_magnitude": Edge-enhanced map
      - "mind": 2D MIND descriptor (local self-similarity)
      - "ngf": Normalized gradient field (for multi-modal)
      - "raw": Identity (direct intensity)

    Returns:
        features : 2D array or multi-channel array
    """
    img = atlas_slice.astype(np.float32)

    if method == "raw":
        return img

    elif method == "gradient_magnitude":
        gy = ndimage.sobel(img, axis=0)
        gx = ndimage.sobel(img, axis=1)
        grad_mag = np.sqrt(gx**2 + gy**2)
        # Smooth to anatomical scale (~130 µm = ~80 px at 1.6141 µm/px)
        return ndimage.gaussian_filter(grad_mag, sigma=5.0)

    elif method == "mind":
        return _compute_mind_2d(img)

    elif method == "ngf":
        return _compute_ngf_2d(img)

    else:
        raise ValueError(f"Unknown feature method: {method}")


def _compute_mind_2d(image, radius=2, dilation=2):
    """
    Compute 2D Modality Independent Neighbourhood Descriptor (MIND).

    MIND captures local self-similarity patterns around each pixel,
    making it invariant to absolute intensity and suitable for
    multi-modal (histology-to-MRI) registration.

    Based on Heinrich et al. (2012), adapted for 2D.

    Parameters:
        image : 2D float32 array
        radius : search radius for patch comparison (in pixels)
        dilation : patch half-size for SSD computation (in pixels)

    Returns:
        mind : image with MIND channels (H, W, num_descriptors)
    """
    from scipy.ndimage import uniform_filter

    img = image.astype(np.float32)

    # Normalize to [0, 1]
    img = (img - img.min()) / (img.max() - img.min() + 1e-8)

    offsets = [
        (-radius, 0), (radius, 0),
        (0, -radius), (0, radius),
    ]

    local_mean = uniform_filter(img, size=2 * dilation + 1)
    local_mean_sq = uniform_filter(img**2, size=2 * dilation + 1)
    local_var = local_mean_sq - local_mean**2
    # Clamp variance to avoid division by zero and overflow
    local_var = np.maximum(local_var, 1e-4)

    pad_size = radius + dilation
    img_pad = np.pad(img, pad_size, mode='reflect')

    descriptors = []

    for dy, dx in offsets:
        img_shifted = img_pad[pad_size + dy:pad_size + dy + img.shape[0],
                               pad_size + dx:pad_size + dx + img.shape[1]]

        diff = (img_pad[pad_size:pad_size + img.shape[0],
                        pad_size:pad_size + img.shape[1]] - img_shifted)**2

        ssd = uniform_filter(diff, size=2 * dilation + 1)

        # Clip SSD/Var ratio to avoid exp overflow
        ratio = np.clip(ssd / local_var, 0, 50)
        descriptor = np.exp(-ratio)
        descriptors.append(descriptor)

    return np.stack(descriptors, axis=-1)


def _compute_ngf_2d(image, sigma=3.0):
    """
    Compute Normalized Gradient Field (NGF) for multi-modal registration.

    NGF computes the image gradient and normalizes it, making it
    invariant to local intensity scaling - useful for histology-MRI.

    Parameters:
        image : 2D float32 array
        sigma : Gaussian smoothing sigma before gradient computation

    Returns:
        ngf : (H, W, 2) array [dy/dx] of normalized gradient vectors
    """
    smoothed = ndimage.gaussian_filter(image.astype(np.float32), sigma=sigma)
    gy = ndimage.sobel(smoothed, axis=0)
    gx = ndimage.sobel(smoothed, axis=1)
    mag = np.sqrt(gx**2 + gy**2)
    # Avoid division by zero in flat regions
    eps = np.mean(mag) * 0.01
    ny = gy / (mag + eps)
    nx = gx / (mag + eps)
    return np.stack([ny, nx], axis=-1)


# ---------------------------------------------------------------------------
# Main Phase 1 Runner
# ---------------------------------------------------------------------------

def run_phase1():
    """Execute Phase 1: Atlas preparation."""
    print("=" * 60)
    print("Phase 1: Atlas Preparation")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MASKS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load atlas ---
    print("\n[1/5] Loading atlas volumes...")
    t2s_data, t2s_affine = load_atlas_volume(T2S_PATH)
    brainmask_data = load_brainmask()
    codes = get_atlas_orientation(t2s_affine)
    ap_axis = codes.index("A")
    print(f"  T2* shape: {t2s_data.shape}")
    vox_sizes = np.abs(np.diag(t2s_affine)[:3]) * 1000
    print(f"  Voxel size: {vox_sizes[0]:.1f} x {vox_sizes[1]:.1f} x {vox_sizes[2]:.1f} µm")
    print(f"  Orientation: {codes}")
    print(f"  AP axis: dim {ap_axis}")

    # Bregma world coordinates (origin is at Bregma in Waxholm Space)
    bregma_mm = np.array([0.0, 0.0, 0.0])
    bregma_vox = world_to_voxel(bregma_mm, t2s_affine)
    print(f"  Bregma: voxel {np.round(bregma_vox, 1)}, world {bregma_mm}")

    # --- Extract and resample atlas slices ---
    print("\n[2/5] Extracting and resampling atlas coronal slices...")

    target_pixel_size_mm = HISTOLOGY_PIXEL_SIZE_UM / 1000.0  # mm/px
    target_shape = HISTOLOGY_FOV_PX  # (H, W)

    # Determine the two in-plane axes for coronal view
    # rows = S (superior-inferior), cols = R (right-left)
    all_axes = [0, 1, 2]
    in_plane_axes = sorted([a for a in all_axes if a != ap_axis], reverse=True)
    ap_axis_label = codes[ap_axis]
    in_plane_labels = [codes[a] for a in in_plane_axes]

    print(f"  In-plane axes: {in_plane_axes} ({in_plane_labels})")
    print(f"  AP axis: dim {ap_axis} ({ap_axis_label})")
    print(f"  Target pixel size: {target_pixel_size_mm*1000:.1f} µm/px")
    print(f"  Target shape: {target_shape}")

    # AP range in mm (search window around known position)
    ap_start_idx = int(np.round(
        (AP_SEARCH_START_MM - t2s_affine[ap_axis, 3]) / t2s_affine[ap_axis, ap_axis]
    ))
    ap_end_idx = int(np.round(
        (AP_SEARCH_END_MM - t2s_affine[ap_axis, 3]) / t2s_affine[ap_axis, ap_axis]
    ))
    ap_start_idx = max(0, ap_start_idx)
    ap_end_idx = min(t2s_data.shape[ap_axis] - 1, ap_end_idx)

    n_slices = ap_end_idx - ap_start_idx + 1
    print(f"\n  Extracting {n_slices} coronal slices")

    # Also compute the index closest to +2.5 mm AP
    target_ap_vox = int(np.round(
        (AP_TARGET_MM - t2s_affine[ap_axis, 3]) / t2s_affine[ap_axis, ap_axis]
    ))
    print(f"  Target AP ({AP_TARGET_MM} mm): voxel index {target_ap_vox}")

    # Metadata
    metadata = {
        "pixel_size_um": HISTOLOGY_PIXEL_SIZE_UM,
        "target_shape": list(target_shape),
        "ap_range_mm": [AP_SEARCH_START_MM, AP_SEARCH_END_MM],
        "ap_axis": ap_axis,
        "atlas_voxel_size_mm": [float(np.abs(np.diag(t2s_affine)[i])) for i in range(3)],
        "orientation": list(codes),
        "bregma_voxel": [float(x) for x in np.round(bregma_vox, 2)],
        "bregma_mm": list(bregma_mm),
        "slices": [],
    }

    saved_slices = []
    saved_ap_mm = []

    for i, ap_idx in enumerate(tqdm(range(ap_start_idx, ap_end_idx + 1),
                                     desc="Resampling atlas slices")):
        # Extract coronal slice
        if ap_axis == 0:
            coronal = t2s_data[ap_idx, :, :]
        elif ap_axis == 1:
            coronal = t2s_data[:, ap_idx, :]
        else:
            coronal = t2s_data[:, :, ap_idx]

        # Get AP world coordinate for this slice
        voxel_pos = np.zeros(3)
        voxel_pos[ap_axis] = ap_idx
        ap_mm = voxel_to_world(voxel_pos, t2s_affine)[ap_axis]

        # Determine center in world space for the current coronal plane
        # Center X = 0 (midline), Center Z = 0 (bregma height level)
        # But the histology ROI might be offset - for atlas extraction,
        # we extract the full coronal slice
        # Then later registration handles the offset
        center_x = 0.0   # midline in mm
        center_z = 0.0   # horizontal plane (bregma level) in mm
        center_mm = (center_x, center_z)

        # Resample using full slice (not centered, since we don't know the offset yet)
        resampled, crop_box = resample_slice_centered(
            coronal, t2s_affine, ap_idx, ap_axis,
            target_pixel_size_mm, target_shape, center_mm,
            order=3
        )

        # Save raw intensity slice
        basename = f"atlas_ap_{ap_mm:+06.2f}_mm_idx_{ap_idx:04d}"
        raw_path = OUTPUT_DIR / f"{basename}_raw.tif"
        # Convert to uint16 for storage (scale from float32)
        raw_uint16 = np.clip(resampled, 0, 65535).astype(np.uint16)
        tifffile.imwrite(str(raw_path), raw_uint16)
        saved_slices.append(str(raw_path))
        saved_ap_mm.append(ap_mm)

        # Record metadata
        metadata["slices"].append({
            "ap_idx": int(ap_idx),
            "ap_mm": float(ap_mm),
            "basename": basename,
            "raw_path": str(raw_path),
            "crop_box": list(crop_box),
        })

    # --- Generate full coronal slices (complete brain, no crop) ---
    print("\n[2b/5] Generating full coronal slices (for registration context)...")
    FULL_DIR.mkdir(parents=True, exist_ok=True)
    full_pixel_size_mm = FULL_CORONAL_PIXEL_SIZE_UM / 1000.0

    for i, ap_idx in enumerate(tqdm(range(ap_start_idx, ap_end_idx + 1),
                                     desc="Full coronal resampling")):
        if ap_axis == 0:
            coronal_full = t2s_data[ap_idx, :, :]
            mask_coronal = brainmask_data[ap_idx, :, :]
        elif ap_axis == 1:
            coronal_full = t2s_data[:, ap_idx, :]
            mask_coronal = brainmask_data[:, ap_idx, :]
        else:
            coronal_full = t2s_data[:, :, ap_idx]
            mask_coronal = brainmask_data[:, :, ap_idx]

        full_resampled = resample_full_coronal(
            coronal_full, mask_coronal, full_pixel_size_mm, ap_axis, order=3
        )

        ap_mm = saved_ap_mm[i]
        basename = f"full_ap_{ap_mm:+06.2f}_mm_idx_{ap_idx:04d}"
        full_path = FULL_DIR / f"{basename}.tif"
        full_uint16 = np.clip(full_resampled, 0, 65535).astype(np.uint16)
        tifffile.imwrite(str(full_path), full_uint16)

    # --- Precompute MIND descriptors ---
    print("\n[3/5] Precomputing MIND descriptors...")

    n_descriptors = 4  # 4-directional MIND
    mind_dir = OUTPUT_DIR / "mind"
    mind_dir.mkdir(exist_ok=True)

    for i, ap_idx in enumerate(tqdm(range(ap_start_idx, ap_end_idx + 1),
                                     desc="Computing MIND")):
        # Reload the resampled slice
        raw_path = saved_slices[i]
        raw = tifffile.imread(raw_path).astype(np.float32)

        # Compute MIND
        mind = _compute_mind_2d(raw, radius=4, dilation=2)  # ≈6.5 µm radius

        # Save as multi-page TIFF (one page per descriptor)
        mind_path = mind_dir / f"mind_ap_{saved_ap_mm[i]:+06.2f}_mm.tif"
        mind_uint16 = np.clip(mind * 65535, 0, 65535).astype(np.uint16)
        # Save as (C, H, W) for multi-channel TIFF
        mind_uint16_cwh = np.transpose(mind_uint16, (2, 0, 1))
        tifffile.imwrite(str(mind_path), mind_uint16_cwh)

        if i == 0:
            metadata["mind_channels"] = n_descriptors
            metadata["mind_radius_px"] = 4

    # --- Precompute gradient magnitude maps ---
    print("\n[4/5] Precomputing gradient magnitude maps...")
    grad_dir = OUTPUT_DIR / "gradient"
    grad_dir.mkdir(exist_ok=True)

    for i, ap_idx in enumerate(tqdm(range(ap_start_idx, ap_end_idx + 1),
                                     desc="Computing gradients")):
        raw = tifffile.imread(saved_slices[i]).astype(np.float32)
        grad = precompute_features(raw, method="gradient_magnitude")
        grad_path = grad_dir / f"grad_ap_{saved_ap_mm[i]:+06.2f}_mm.tif"
        grad_uint16 = np.clip(grad, 0, 65535).astype(np.uint16)
        tifffile.imwrite(str(grad_path), grad_uint16)

    # --- Save metadata ---
    print("\n[5/5] Saving metadata...")
    import json
    meta_path = OUTPUT_DIR / "atlas_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  Metadata saved to {meta_path}")

    # --- Summary ---
    print("\n" + "=" * 60)
    print("Phase 1 Complete")
    print("=" * 60)
    print(f"  Atlas slices extracted: {len(saved_slices)}")
    print(f"  AP range: {saved_ap_mm[0]:.2f} to {saved_ap_mm[-1]:.2f} mm")
    print(f"  Atlas slice at +2.5 mm AP: index {target_ap_vox}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"\n  Files:")
    print(f"    {OUTPUT_DIR}/atlas_ap_*_raw.tif  ({len(saved_slices)} raw slices)")
    print(f"    {OUTPUT_DIR}/mind/               ({n_descriptors}-channel MIND)")
    print(f"    {OUTPUT_DIR}/gradient/            (gradient magnitude)")
    print(f"    {OUTPUT_DIR}/atlas_metadata.json  (geometry info)")

    # --- Label file status ---
    if LABELS_PATH.exists():
        try:
            labels_data, labels_affine = load_atlas_volume(LABELS_PATH)
            print(f"\n  Label volume loaded: {labels_data.shape}")
        except Exception:
            print(f"\n  WARNING: Label file at {LABELS_PATH} is not a valid NIfTI volume.")
            print(f"  It may be an HTML login page. Download manually from NITRC (requires login):")
            print(f"  https://www.nitrc.org/frs/download.php/13398/WHS_SD_rat_atlas_v4.01.nii.gz")
            print(f"  Place a valid .nii.gz file at: {LABELS_PATH}")
            print(f"  (Labels only needed for Phase 5 validation)")
    else:
        print(f"\n  WARNING: Label volume not found at {LABELS_PATH}")
        print(f"  Download manually from NITRC (requires login):")
        print(f"  https://www.nitrc.org/frs/download.php/13398/WHS_SD_rat_atlas_v4.01.nii.gz")
        print(f"  Place it at: {LABELS_PATH}")
        print(f"  (Labels only needed for Phase 5 validation)")

    return metadata


# ---------------------------------------------------------------------------
# Phase 2: Tissue Masking
# ---------------------------------------------------------------------------

def load_histology_slices(exclude=None):
    """Histology slice paths: slices/*.tif plus one level of group folders
    (slices/<group>/*.tif, e.g. experimental conditions), sorted by file
    name. Names must be unique across groups (they key every output).
    exclude: optional predicate on the slice name; matches are skipped."""
    slice_paths = sorted(list(SLICES_DIR.glob("*.tif")) +
                         list(SLICES_DIR.glob("*/*.tif")),
                         key=lambda p: p.name)
    if not slice_paths:
        raise FileNotFoundError(f"No TIFF files found in {SLICES_DIR}")
    names = [p.stem for p in slice_paths]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"slice names repeated across groups: {dup}")
    if exclude is not None:
        slice_paths = [p for p in slice_paths if not exclude(p.stem)]
    return slice_paths


def mask_layer1_binary(image, close_radius=5, open_radius=3):
    """
    Layer 1: Binary tissue mask from zero-threshold.

    Background pixels are exactly zero; tissue is non-zero.
    Morphological closing fills small gaps (neuronal spaces, tiny tears).
    Morphological opening removes isolated bright debris on glass.

    Returns:
        M_clean : binary mask (True = tissue)
        stats : dict with mask quality metrics
    """
    M_raw = image > 0

    # Morphological cleanup
    se_close = ndimage.generate_binary_structure(2, 1)
    # Use iterations for disk-like structuring element
    M_closed = ndimage.binary_closing(M_raw, structure=se_close, iterations=close_radius)
    M_clean = ndimage.binary_opening(M_closed, structure=se_close, iterations=open_radius)

    # Blob analysis on tissue
    tissue_labels, n_tissue = ndimage.label(M_clean)
    # Find largest tissue region (should be the only one)
    tissue_sizes = ndimage.sum(M_clean, tissue_labels, range(1, n_tissue + 1))
    if n_tissue > 1:
        # Only keep the largest connected tissue region
        largest = np.argmax(tissue_sizes) + 1
        M_clean = tissue_labels == largest

    # Count changed pixels
    n_changed = np.sum(M_raw != M_clean)

    stats = {
        "tissue_pct": np.mean(M_clean) * 100,
        "n_tissue_regions": n_tissue,
        "n_changed_px": int(n_changed),
        "changed_pct": float(n_changed / M_raw.size * 100),
    }

    return M_clean, stats


def mask_layer2_holes(image, M_tissue, min_hole_area=500):
    """
    Layer 2: Classify interior holes in the tissue mask.

    Holes can be:
      - Small (< min_hole_area): Fill into tissue (neuronal gaps, negligible)
      - Large + irregular (solidity < 0.7): Likely tears → exclude
      - Large + round (circularity > 0.6): Possible ventricle → keep as void
      - Large + elongated (aspect ratio > 3): Likely tear → exclude
      - Otherwise: Flag for manual review → exclude by default

    Returns:
        M_holes : binary mask of holes classified as tears (True = exclude from tissue)
        M_voids : binary mask of holes classified as anatomical voids (True = keep as void)
        hole_report : list of dicts with hole properties
    """
    # Invert to get background/hole regions
    M_bg = ~M_tissue
    bg_labels, n_bg = ndimage.label(M_bg)

    if n_bg == 0:
        return np.zeros_like(M_tissue, dtype=bool), np.zeros_like(M_tissue, dtype=bool), []

    # The largest background region is the external background (edges)
    # Smaller ones are interior holes
    bg_sizes = ndimage.sum(np.ones_like(M_bg, dtype=int), bg_labels, range(1, n_bg + 1))
    external_label = np.argmax(bg_sizes) + 1

    M_holes = np.zeros_like(M_tissue, dtype=bool)
    M_voids = np.zeros_like(M_tissue, dtype=bool)
    hole_report = []

    for label_id in range(1, n_bg + 1):
        if label_id == external_label:
            continue

        hole_mask = bg_labels == label_id
        hole_area = int(bg_sizes[label_id - 1])

        if hole_area < min_hole_area:
            continue  # fill into tissue (keep M_tissue as-is)

        # Compute shape features
        region_coords = np.argwhere(hole_mask)
        if len(region_coords) < 3:
            continue  # too small for shape analysis

        r_min, c_min = region_coords.min(axis=0)
        r_max, c_max = region_coords.max(axis=0)
        bbox_h = r_max - r_min + 1
        bbox_w = c_max - c_min + 1

        # Convex hull for solidity
        from scipy.spatial import ConvexHull
        try:
            hull = ConvexHull(region_coords)
            convex_area = hull.volume  # in 2D, volume = area
            solidity = hole_area / convex_area if convex_area > 0 else 0
        except Exception:
            solidity = 0

        # Circularity: 4π * area / perimeter²
        perimeter = _estimate_perimeter(hole_mask)
        circularity = (4 * np.pi * hole_area) / (perimeter**2 + 1)

        # Aspect ratio
        aspect_ratio = max(bbox_h, bbox_w) / (min(bbox_h, bbox_w) + 1)

        # Classification
        classification = "ambiguous"
        if solidity < 0.7:
            classification = "tear"
        elif circularity > 0.6 and hole_area > 2000:
            classification = "void"
        elif aspect_ratio > 3.0:
            classification = "tear"
        else:
            classification = "ambiguous"

        if classification == "tear":
            M_holes |= hole_mask
        elif classification == "void":
            M_voids |= hole_mask
        # ambiguous: exclude (treat as tear, remove from tissue)

        hole_report.append({
            "area_px": hole_area,
            "solidity": round(solidity, 3),
            "circularity": round(circularity, 3),
            "aspect_ratio": round(aspect_ratio, 2),
            "classification": classification,
        })

    # Apply hole exclusion: subtract tear holes and ambiguities from tissue
    # (Voids remain as-is, already excluded from tissue)
    M_holes_all = M_holes | (bg_labels > 0) & (bg_labels != external_label)
    # But we only want to exclude classified tears + ambiguous, not voids
    # Let's be explicit: exclude everything classified as non-void
    for h in hole_report:
        if h["classification"] != "void":
            pass  # will be excluded via M_holes
    # Actually, void holes are already excluded (M_tissue doesn't include them)
    # M_holes should only mark tear/ambiguous holes for documentation

    return M_holes, M_voids, hole_report


def _estimate_perimeter(mask):
    """Estimate perimeter of a binary region via edge detection."""
    gy = np.abs(np.diff(mask.astype(int), axis=0, append=0))
    gx = np.abs(np.diff(mask.astype(int), axis=1, append=0))
    return max(1, np.sum(gy > 0) + np.sum(gx > 0))


def mask_layer3_edge_confidence(M_tissue, sigma_px=50):
    """
    Layer 3: Edge confidence map.

    Sharp tissue/background edges at crop borders can dominate registration
    metrics. A sigmoidal falloff from the tissue boundary prevents this.

    W_edge = 1.0 - exp(-D / sigma)
    where D = distance from nearest background pixel.

    Returns:
        W_edge : float32 array in [0, 1] (1 = interior, ~0 = near edge)
    """
    D = ndimage.distance_transform_edt(M_tissue)
    W_edge = 1.0 - np.exp(-D / sigma_px)
    return W_edge.astype(np.float32)


def mask_layer4_saliency(image, sigma_px=80):
    """
    Layer 4: Salient structure weight from gradient magnitude.

    Anatomical boundaries (ventricle edges, white matter tracts) carry more
    registration signal than uniform parenchyma. Gradient magnitude smoothed
    to anatomical scale captures major boundaries while suppressing single-neuron
    detail.

    Returns:
        W_structure : float32 array in [0, 1] (1 = strong edges, 0 = uniform)
    """
    img = image.astype(np.float32)
    gy = ndimage.sobel(img, axis=0)
    gx = ndimage.sobel(img, axis=1)
    G = np.sqrt(gx**2 + gy**2)
    G_smooth = ndimage.gaussian_filter(G, sigma=sigma_px)
    eps = G_smooth.max() * 0.001
    W_structure = G_smooth / (G_smooth.max() + eps)
    return W_structure.astype(np.float32)


def combine_weight_map(M_tissue, W_edge, W_structure):
    """
    Combine layers into final registration weight map.

    W_total = M_tissue * W_edge * (0.5 + 0.5 * W_structure)

    Weight distribution:
      ~1.0 : Interior tissue with strong anatomical boundaries
      ~0.5 : Interior tissue with uniform appearance
      ~0.0 : Background, tears, and crop border transition zone

    Returns:
        W_total : float32 array in [0, 1]
    """
    W_total = M_tissue.astype(np.float32) * W_edge * (0.5 + 0.5 * W_structure)
    return W_total


def generate_mask_qa_figure(image, M_tissue, M_holes, M_voids, W_total, slice_name,
                             output_dir):
    """
    Generate a QA figure showing all mask layers for visual inspection.
    Uses matplotlib (no display required).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"Tissue Mask QA - {slice_name}", fontsize=14, fontweight='bold')

    # Auto-contrast for display
    nz = image[image > 0]
    lo, hi = np.percentile(nz, 1), np.percentile(nz, 99)
    img_disp = np.clip((image.astype(float) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)

    axes[0, 0].imshow(img_disp, cmap='gray')
    axes[0, 0].set_title("Original (auto-contrast)")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(img_disp, cmap='gray')
    axes[0, 1].imshow(M_tissue, cmap='Reds', alpha=0.3)
    axes[0, 1].set_title(f"Tissue mask (green=tissue)\n{M_tissue.mean()*100:.1f}% tissue")
    # Green overlay for tissue
    tissue_overlay = np.zeros((*M_tissue.shape, 3), dtype=np.uint8)
    tissue_overlay[M_tissue, 1] = 150
    axes[0, 1].imshow(tissue_overlay, alpha=0.4)
    axes[0, 1].axis('off')

    axes[0, 2].imshow(img_disp, cmap='gray')
    axes[0, 2].set_title(f"Hole classification\nRed=tear, Blue=void")
    hole_overlay = np.zeros((*M_tissue.shape, 3), dtype=np.uint8)
    hole_overlay[M_holes, 0] = 255
    hole_overlay[M_voids, 2] = 255
    axes[0, 2].imshow(hole_overlay, alpha=0.5)
    axes[0, 2].axis('off')

    axes[1, 0].imshow(W_total, cmap='viridis', vmin=0, vmax=1)
    axes[1, 0].set_title("W_total (combined weight)")
    axes[1, 0].axis('off')
    plt.colorbar(plt.cm.ScalarMappable(cmap='viridis'),
                 ax=axes[1, 0], fraction=0.046, pad=0.04)

    # Histogram of W_total within tissue
    w_tissue = W_total[M_tissue]
    axes[1, 1].hist(w_tissue, bins=50, range=(0, 1), color='steelblue', edgecolor='none')
    axes[1, 1].axvline(x=0.5, color='red', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel("Weight")
    axes[1, 1].set_ylabel("Pixels")
    axes[1, 1].set_title(f"Weight distribution\nmean={w_tissue.mean():.3f} median={np.median(w_tissue):.3f}")

    # Summary text
    axes[1, 2].axis('off')
    summary_lines = [
        f"Image: {slice_name}",
        f"Shape: {image.shape[0]}x{image.shape[1]}",
        f"Tissue: {M_tissue.mean()*100:.1f}%",
        f"Interior holes: {M_holes.sum()} px ({M_holes.mean()*100:.2f}%)",
        f"Anatomical voids: {M_voids.sum()} px ({M_voids.mean()*100:.2f}%)",
        f"",
        f"W_total stats on tissue:",
        f"  mean: {w_tissue.mean():.4f}",
        f"  std:  {w_tissue.std():.4f}",
        f"  p10:  {np.percentile(w_tissue, 10):.4f}",
        f"  p50:  {np.percentile(w_tissue, 50):.4f}",
        f"  p90:  {np.percentile(w_tissue, 90):.4f}",
    ]
    axes[1, 2].text(0.05, 0.95, '\n'.join(summary_lines),
                    transform=axes[1, 2].transAxes,
                    fontsize=10, fontfamily='monospace',
                    verticalalignment='top')

    plt.tight_layout()
    qa_path = output_dir / f"{slice_name}_mask_qa.png"
    plt.savefig(qa_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  QA figure saved: {qa_path}")
    return qa_path


def process_slice_masking(image, slice_name, output_dir):
    """
    Full masking pipeline for a single histology slice.

    Returns:
        M_tissue, W_total, stats
    """
    image_f32 = image.astype(np.float32)

    # Layer 1
    M_tissue, stats_l1 = mask_layer1_binary(image)

    # Layer 2
    M_holes, M_voids, hole_report = mask_layer2_holes(image, M_tissue)

    # Apply hole exclusion: remove tear-classified holes from tissue
    M_tissue_final = M_tissue & ~M_holes

    # Layer 3
    W_edge = mask_layer3_edge_confidence(M_tissue_final, sigma_px=50)

    # Layer 4
    W_structure = mask_layer4_saliency(image_f32, sigma_px=80)

    # Combine
    W_total = combine_weight_map(M_tissue_final, W_edge, W_structure)

    stats = {
        "layer1": stats_l1,
        "layer2": {
            "n_holes": len(hole_report),
            "n_tears": sum(1 for h in hole_report if h["classification"] == "tear"),
            "n_voids": sum(1 for h in hole_report if h["classification"] == "void"),
            "n_ambiguous": sum(1 for h in hole_report if h["classification"] == "ambiguous"),
            "hole_px_removed": int(M_holes.sum()),
            "holes": hole_report,
        },
        "layer3": {
            "edge_sigma_px": 50,
            "W_edge_mean": float(W_edge[M_tissue_final].mean()),
        },
        "layer4": {
            "saliency_sigma_px": 80,
            "W_structure_mean": float(W_structure[M_tissue_final].mean()),
        },
        "W_total": {
            "mean": float(W_total[M_tissue_final].mean()),
            "std": float(W_total[M_tissue_final].std()),
            "median": float(np.median(W_total[M_tissue_final])),
            "p10": float(np.percentile(W_total[M_tissue_final], 10)),
            "p90": float(np.percentile(W_total[M_tissue_final], 90)),
        },
    }

    return M_tissue_final, W_total, stats, hole_report, M_voids


def run_phase2():
    """Execute Phase 2: Tissue masking."""
    print("=" * 60)
    print("Phase 2: Tissue Masking")
    print("=" * 60)

    MASKS_DIR.mkdir(parents=True, exist_ok=True)
    qa_dir = MASKS_DIR / "qa"
    qa_dir.mkdir(exist_ok=True)

    slice_paths = load_histology_slices()
    print(f"\n[1/3] Loading {len(slice_paths)} histology slices...")
    for sp in slice_paths:
        print(f"  {sp.name}")

    all_stats = {}

    print("\n[2/3] Computing masks (4-layer pipeline)...")
    for sp in tqdm(slice_paths, desc="Masking slices"):
        slice_name = sp.stem
        image = tifffile.imread(str(sp)).astype(np.float32)

        M_tissue, W_total, stats, hole_report, M_voids = process_slice_masking(
            image, slice_name, MASKS_DIR
        )

        # Also compute M_holes for QA figure (from stats)
        M_holes = M_tissue.copy()  # placeholder
        # Recompute M_holes for visualization
        _, M_holes_qa, _ = mask_layer2_holes(image, image > 0)
        M_clean, _ = mask_layer1_binary(image)
        M_holes_display = M_clean & ~M_tissue  # pixels removed by hole processing

        # Save masks
        mask_path = MASKS_DIR / f"{slice_name}_mask.tif"
        tifffile.imwrite(str(mask_path), M_tissue.astype(np.uint8) * 255)

        weight_path = MASKS_DIR / f"{slice_name}_weight.tif"
        # Save as float32 TIFF
        tifffile.imwrite(str(weight_path), W_total)

        # Generate QA figure
        generate_mask_qa_figure(
            image, M_tissue, M_holes_display, M_voids,
            W_total, slice_name, qa_dir
        )

        # Compact stats summary
        l1 = stats["layer1"]
        l2 = stats["layer2"]
        wt = stats["W_total"]
        print(f"\n  {slice_name}:")
        print(f"    tissue={l1['tissue_pct']:.1f}%  holes={l2['n_holes']} "
              f"(t:{l2['n_tears']} v:{l2['n_voids']} a:{l2['n_ambiguous']})  "
              f"removed={l2['hole_px_removed']}px")
        print(f"    W_total: mean={wt['mean']:.3f}  p10={wt['p10']:.3f}  "
              f"p90={wt['p90']:.3f}")
        for h in hole_report:
            print(f"      hole: {h['area_px']}px sol={h['solidity']} "
                  f"circ={h['circularity']} ar={h['aspect_ratio']} → {h['classification']}")

        all_stats[slice_name] = stats

    # --- Save summary ---
    print("\n[3/3] Saving mask summary...")
    import json
    summary_path = MASKS_DIR / "masking_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_stats, f, indent=2)
    print(f"  Summary saved: {summary_path}")

    print("\n" + "=" * 60)
    print("Phase 2 Complete")
    print("=" * 60)
    print(f"  Masks saved: {MASKS_DIR}/*_mask.tif ({len(slice_paths)} files)")
    print(f"  Weights saved: {MASKS_DIR}/*_weight.tif ({len(slice_paths)} files)")
    print(f"  QA figures: {qa_dir}/*_mask_qa.png ({len(slice_paths)} files)")
    print(f"  Summary: {summary_path}")

    return all_stats


# ---------------------------------------------------------------------------
# Phase 3: Coarse AP Matching + 2D Affine Registration
# ---------------------------------------------------------------------------

def load_atlas_slices():
    """Load all resampled atlas crop slices with their AP coordinates."""
    raw_files = sorted(OUTPUT_DIR.glob("atlas_ap_*_raw.tif"))
    if not raw_files:
        raise FileNotFoundError(f"No atlas slices found in {OUTPUT_DIR}")
    slices = []
    ap_coords = []
    for f in raw_files:
        slices.append(tifffile.imread(str(f)).astype(np.float32))
        name = f.name
        ap_str = name.split("_ap_")[1].split("_mm")[0]
        ap_coords.append(float(ap_str))
    return slices, ap_coords


def load_full_coronal_slices():
    """Load all full coronal atlas slices with their AP coordinates."""
    full_files = sorted(FULL_DIR.glob("full_ap_*.tif"))
    if not full_files:
        raise FileNotFoundError(f"No full coronal slices found in {FULL_DIR}")
    slices = []
    ap_coords = []
    for f in full_files:
        slices.append(tifffile.imread(str(f)).astype(np.float32))
        name = f.name
        ap_str = name.split("_ap_")[1].split("_mm")[0]
        ap_coords.append(float(ap_str))
    return slices, ap_coords


# ---------------------------------------------------------------------------
# (R, S) ROI calibration -- Bug C fix
# ---------------------------------------------------------------------------

def calibrate_roi_position_2d(
    histology_image,
    atlas_t2s_data,
    atlas_t2s_affine,
    brainmask_data,
    ap_axis=1,
    target_ap_mm=None,
    search_R_mm=None,
    search_S_mm=None,
    coarse_step_mm=0.5,
    refine_step_mm=0.1,
    n_bins=24,
):
    """Auto-calibrate the (R, S) atlas center for the histology ROI.

    Performs a 2-stage NMI grid search:
      1. Coarse grid search over (R, S) in atlas voxel space.
      2. Fine grid search +-1 coarse_step around the coarse best position.

    The atlas is sampled at `target_ap_mm` with the brainmask applied; NMI is
    computed against the histology downsampled to atlas-pixel scale.

    Returns dict with keys:
        center_R_mm, center_S_mm           -- world coords (mm)
        center_R_voxel, center_S_voxel     -- atlas voxel indices
        ap_target_mm                       -- AP used for calibration
        nmi_score                          -- best NMI found
        n_evaluations                      -- total NMI evals performed
        search_range_R_mm, search_range_S_mm  -- search bounds (mm)
        coarse_step_mm, refine_step_mm     -- search step sizes (mm)
        calibration_method                 -- identifier of method used
    """
    if target_ap_mm is None:
        target_ap_mm = AP_TARGET_MM
    if search_R_mm is None:
        search_R_mm = (-1.0, 6.0)
    if search_S_mm is None:
        search_S_mm = (-2.0, 6.0)

    codes = nib.aff2axcodes(atlas_t2s_affine)
    R_axis = codes.index("R")
    S_axis = codes.index("S")

    ap_vox = int(round(
        (target_ap_mm - atlas_t2s_affine[ap_axis, 3]) / atlas_t2s_affine[ap_axis, ap_axis]
    ))
    ap_vox = max(0, min(atlas_t2s_data.shape[ap_axis] - 1, ap_vox))

    if ap_axis == 0:
        coronal = atlas_t2s_data[ap_vox, :, :] * (brainmask_data[ap_vox, :, :] > 0.5)
    elif ap_axis == 1:
        coronal = atlas_t2s_data[:, ap_vox, :] * (brainmask_data[:, ap_vox, :] > 0.5)
    else:
        coronal = atlas_t2s_data[:, :, ap_vox] * (brainmask_data[:, :, ap_vox] > 0.5)
    coronal_sr = coronal.T.astype(np.float32)  # rows = S, cols = R

    scale_factor = HISTOLOGY_PIXEL_SIZE_UM / (ATLAS_PIXEL_SIZE_MM * 1000)
    histo_ds = ndimage.zoom(histology_image.astype(np.float32), scale_factor, order=3)

    nz = histo_ds[histo_ds > 0]
    fallback = {
        "center_R_mm": 0.0,
        "center_S_mm": 0.0,
        "center_R_voxel": int(round(atlas_t2s_affine[R_axis, 3] / ATLAS_PIXEL_SIZE_MM)),
        "center_S_voxel": int(round(atlas_t2s_affine[S_axis, 3] / ATLAS_PIXEL_SIZE_MM)),
        "ap_target_mm": float(target_ap_mm),
        "nmi_score": float("nan"),
        "n_evaluations": 0,
        "search_range_R_mm": [float(search_R_mm[0]), float(search_R_mm[1])],
        "search_range_S_mm": [float(search_S_mm[0]), float(search_S_mm[1])],
        "coarse_step_mm": float(coarse_step_mm),
        "refine_step_mm": float(refine_step_mm),
        "calibration_method": "fallback",
    }
    if len(nz) < 100:
        fallback["calibration_method"] = "fallback_no_tissue"
        return fallback

    lo, hi = np.percentile(nz, [1, 99])
    if hi <= lo:
        hi = lo + 1.0
    histo_norm = np.clip((histo_ds - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)

    H, W = histo_norm.shape
    n_S, n_R = coronal_sr.shape

    voxel_size = ATLAS_PIXEL_SIZE_MM
    # Convert world bounds (mm) to atlas voxel indices via the affine, not
    # by naive division by voxel_size -- the affine has a translation that
    # shifts where world-R=0 lives in voxel space (e.g. midline is at R
    # voxel 244 in WHS, not at R voxel 0).
    R_world_lo = float(min(search_R_mm[0], search_R_mm[1]))
    R_world_hi = float(max(search_R_mm[0], search_R_mm[1]))
    S_world_lo = float(min(search_S_mm[0], search_S_mm[1]))
    S_world_hi = float(max(search_S_mm[0], search_S_mm[1]))

    _r_lo_pt = np.zeros(3); _r_lo_pt[R_axis] = R_world_lo; _r_lo_pt[S_axis] = S_world_lo; _r_lo_pt[ap_axis] = 0
    _r_hi_pt = np.zeros(3); _r_hi_pt[R_axis] = R_world_hi; _r_hi_pt[S_axis] = S_world_hi; _r_hi_pt[ap_axis] = 0
    _r_lo_vox = world_to_voxel(_r_lo_pt, atlas_t2s_affine)
    _r_hi_vox = world_to_voxel(_r_hi_pt, atlas_t2s_affine)

    R_lo_vox_unclamped = int(np.ceil(_r_lo_vox[R_axis]))
    R_hi_vox_unclamped = int(np.floor(_r_hi_vox[R_axis]))
    S_lo_vox_unclamped = int(np.ceil(_r_lo_vox[S_axis]))
    S_hi_vox_unclamped = int(np.floor(_r_hi_vox[S_axis]))

    R_lo_vox = max(R_lo_vox_unclamped, W // 2)
    R_hi_vox = min(R_hi_vox_unclamped, n_R - W // 2 - 1)
    S_lo_vox = max(S_lo_vox_unclamped, H // 2)
    S_hi_vox = min(S_hi_vox_unclamped, n_S - H // 2 - 1)
    coarse_step_vox = max(1, int(round(coarse_step_mm / voxel_size)))
    refine_step_vox = max(1, int(round(refine_step_mm / voxel_size)))

    def _nmi_eval(R_vox, S_vox):
        r_start = R_vox - W // 2
        r_end = r_start + W
        s_start = S_vox - H // 2
        s_end = s_start + H
        if r_start < 0 or s_start < 0 or r_end > n_R or s_end > n_S:
            return -np.inf
        roi = coronal_sr[s_start:s_end, r_start:r_end]
        # Skip positions whose ROI lies outside the brain mask (all-zero
        # atlas slice degenerates NMI; better to mark as infeasible than
        # to let a low-quality score accidentally win).
        if roi.max() == 0:
            return -np.inf
        return nmi_score(histo_norm, roi, mask=None, n_bins=n_bins, downsample=1)

    print(
        f"  Calibrating: R_vox in [{R_lo_vox}, {R_hi_vox}] step {coarse_step_vox}, "
        f"S_vox in [{S_lo_vox}, {S_hi_vox}] step {coarse_step_vox}"
    )

    best = (None, -np.inf)
    n_evals = 0
    for R_vox in range(R_lo_vox, R_hi_vox + 1, coarse_step_vox):
        for S_vox in range(S_lo_vox, S_hi_vox + 1, coarse_step_vox):
            s = _nmi_eval(R_vox, S_vox)
            n_evals += 1
            if s > best[1]:
                best = ((R_vox, S_vox), s)

    if best[0] is None:
        fallback["n_evaluations"] = int(n_evals)
        fallback["calibration_method"] = "fallback_no_valid_positions"
        return fallback

    (R_coarse, S_coarse), _ = best
    R_ref_lo = max(R_lo_vox, R_coarse - coarse_step_vox)
    R_ref_hi = min(R_hi_vox, R_coarse + coarse_step_vox)
    S_ref_lo = max(S_lo_vox, S_coarse - coarse_step_vox)
    S_ref_hi = min(S_hi_vox, S_coarse + coarse_step_vox)
    for R_vox in range(R_ref_lo, R_ref_hi + 1, refine_step_vox):
        for S_vox in range(S_ref_lo, S_ref_hi + 1, refine_step_vox):
            s = _nmi_eval(R_vox, S_vox)
            n_evals += 1
            if s > best[1]:
                best = ((R_vox, S_vox), s)

    (R_best, S_best), best_nmi = best

    voxel_pos = np.zeros(3)
    voxel_pos[R_axis] = R_best
    voxel_pos[S_axis] = S_best
    world_pos = voxel_to_world(voxel_pos, atlas_t2s_affine)
    center_R_mm = float(world_pos[R_axis])
    center_S_mm = float(world_pos[S_axis])

    return {
        "center_R_mm": center_R_mm,
        "center_S_mm": center_S_mm,
        "center_R_voxel": int(R_best),
        "center_S_voxel": int(S_best),
        "ap_target_mm": float(target_ap_mm),
        "nmi_score": float(best_nmi),
        "n_evaluations": int(n_evals),
        "search_range_R_mm": [float(search_R_mm[0]), float(search_R_mm[1])],
        "search_range_S_mm": [float(search_S_mm[0]), float(search_S_mm[1])],
        "coarse_step_mm": float(coarse_step_mm),
        "refine_step_mm": float(refine_step_mm),
        "calibration_method": "auto_nmi_grid_2stage",
    }


def extract_coronal_slices_calibrated(
    atlas_t2s_data,
    atlas_t2s_affine,
    brainmask_data,
    center_R_mm,
    center_S_mm,
    target_pixel_size_mm,
    target_shape,
    ap_start_mm,
    ap_end_mm,
    ap_axis=1,
    order=3,
):
    """Re-extract atlas coronal slices at the calibrated (R, S) center.

    Mirrors `resample_slice_centered`, but the (R, S) center comes from a
    calibration step rather than the previous hard-coded (0, 0).  Used by
    Phase 3 after `calibrate_roi_position_2d` has identified where the
    histology ROI sits in atlas space.

    Returns:
        slices        : list of 2D arrays of shape target_shape
        ap_coords_mm  : AP world-coordinate (mm) for each slice
        voxel_indices : atlas AP voxel index for each slice
    """
    in_plane_axes = [a for a in [0, 1, 2] if a != ap_axis]
    voxel_sizes_mm = np.abs(np.diag(atlas_t2s_affine)[:3])

    ap_start_vox = max(
        0,
        int(round((ap_start_mm - atlas_t2s_affine[ap_axis, 3]) /
                  atlas_t2s_affine[ap_axis, ap_axis])),
    )
    ap_end_vox = min(
        atlas_t2s_data.shape[ap_axis] - 1,
        int(round((ap_end_mm - atlas_t2s_affine[ap_axis, 3]) /
                  atlas_t2s_affine[ap_axis, ap_axis])),
    )

    target_rows, target_cols = target_shape
    target_extent_in_plane_0 = target_rows * target_pixel_size_mm  # in_plane_axes[0] extent (mm)
    target_extent_in_plane_1 = target_cols * target_pixel_size_mm  # in_plane_axes[1] extent (mm)

    center_world = np.zeros(3)
    center_world[in_plane_axes[0]] = center_R_mm
    center_world[in_plane_axes[1]] = center_S_mm
    center_vox = world_to_voxel(center_world, atlas_t2s_affine)

    half_in_vox_0 = target_extent_in_plane_0 / 2 / voxel_sizes_mm[in_plane_axes[0]]
    half_in_vox_1 = target_extent_in_plane_1 / 2 / voxel_sizes_mm[in_plane_axes[1]]

    n_slices = ap_end_vox - ap_start_vox + 1
    print(
        f"  Calibrated atlas extraction: {n_slices} AP voxels "
        f"[{ap_start_vox}..{ap_end_vox}], "
        f"center=({center_R_mm:.3f}, {center_S_mm:.3f}) mm"
    )

    slices = []
    ap_coords_mm = []
    voxel_indices = []

    for ap_idx in range(ap_start_vox, ap_end_vox + 1):
        if ap_axis == 0:
            coronal = atlas_t2s_data[ap_idx, :, :]
            mask = brainmask_data[ap_idx, :, :] > 0.5
        elif ap_axis == 1:
            coronal = atlas_t2s_data[:, ap_idx, :]
            mask = brainmask_data[:, ap_idx, :] > 0.5
        else:
            coronal = atlas_t2s_data[:, :, ap_idx]
            mask = brainmask_data[:, :, ap_idx] > 0.5

        r_start = max(0, int(np.floor(center_vox[in_plane_axes[0]] - half_in_vox_0)))
        r_end = min(coronal.shape[0],
                    int(np.ceil(center_vox[in_plane_axes[0]] + half_in_vox_0)))
        c_start = max(0, int(np.floor(center_vox[in_plane_axes[1]] - half_in_vox_1)))
        c_end = min(coronal.shape[1],
                    int(np.ceil(center_vox[in_plane_axes[1]] + half_in_vox_1)))
        roi = coronal[r_start:r_end, c_start:c_end].astype(np.float32)
        roi_mask = mask[r_start:r_end, c_start:c_end]
        roi[~roi_mask] = 0.0

        scale_r = voxel_sizes_mm[in_plane_axes[0]] / target_pixel_size_mm
        scale_c = voxel_sizes_mm[in_plane_axes[1]] / target_pixel_size_mm
        zoomed = ndimage.zoom(roi, (scale_r, scale_c), order=order)

        result = np.full(target_shape, 0.0, dtype=np.float32)
        r0_z = max(0, (zoomed.shape[0] - target_rows) // 2)
        c0_z = max(0, (zoomed.shape[1] - target_cols) // 2)
        r1_z = r0_z + min(target_rows, zoomed.shape[0])
        c1_z = c0_z + min(target_cols, zoomed.shape[1])
        r0_t = max(0, (target_rows - zoomed.shape[0]) // 2)
        c0_t = max(0, (target_cols - zoomed.shape[1]) // 2)
        r1_t = r0_t + (r1_z - r0_z)
        c1_t = c0_t + (c1_z - c0_z)
        result[r0_t:r1_t, c0_t:c1_t] = zoomed[r0_z:r1_z, c0_z:c1_z]

        voxel_pos = np.zeros(3)
        voxel_pos[ap_axis] = ap_idx
        ap_mm = float(voxel_to_world(voxel_pos, atlas_t2s_affine)[ap_axis])

        slices.append(result)
        ap_coords_mm.append(ap_mm)
        voxel_indices.append(ap_idx)

    return slices, ap_coords_mm, voxel_indices



def load_histology_data(exclude=None):
    """Load histology slices, masks, and weight maps.

    group: the slice's folder under slices/ ("" at the top level). The
    Phase-2 masks/weights exist only for slices this module processed;
    they are None otherwise (pipeline_v4 uses masks_v2/ and checks).
    exclude: optional predicate on the slice name (skipped, not read).
    """
    slice_paths = load_histology_slices(exclude)
    data = []
    for sp in slice_paths:
        name = sp.stem
        image = tifffile.imread(str(sp)).astype(np.float32)
        mask_path = MASKS_DIR / f"{name}_mask.tif"
        weight_path = MASKS_DIR / f"{name}_weight.tif"
        M_tissue = tifffile.imread(str(mask_path)).astype(bool) \
            if mask_path.exists() else None
        W_total = tifffile.imread(str(weight_path)) \
            if weight_path.exists() else None
        data.append({
            "name": name,
            "group": sp.parent.name if sp.parent != SLICES_DIR else "",
            "image": image,
            "mask": M_tissue,
            "weight": W_total,
        })
    return data


def nmi_score(image1, image2, mask=None, n_bins=32, downsample=4):
    """
    Compute Normalized Mutual Information between two 2D images.

    Uses histogram-based MI for speed (avoids sklearn overhead on large arrays).
    Images are downsampled for coarse matching.

    Returns:
        nmi : float in [0, 1] (1 = identical information)
    """
    from scipy.stats import entropy

    # Downsample for speed
    img1 = image1[::downsample, ::downsample]
    img2 = image2[::downsample, ::downsample]

    if mask is not None:
        m = mask[::downsample, ::downsample].ravel()
        if np.sum(m) < 100:
            return 0.0
        flat1 = img1.ravel()[m]
        flat2 = img2.ravel()[m]
    else:
        flat1 = img1.ravel()
        flat2 = img2.ravel()

    # Joint histogram (fast vectorized)
    lo1, hi1 = np.percentile(flat1, [1, 99])
    lo2, hi2 = np.percentile(flat2, [1, 99])
    hi1 = max(hi1, lo1 + 1e-8)
    hi2 = max(hi2, lo2 + 1e-8)

    H, _, _ = np.histogram2d(flat1, flat2, bins=n_bins,
                              range=[[lo1, hi1], [lo2, hi2]])
    H = H / H.sum()
    p1 = H.sum(axis=1)
    p2 = H.sum(axis=0)
    mi = np.sum(H * np.log(H / (p1[:, None] * p2[None, :] + 1e-12) + 1e-12))
    mi = max(0, mi)
    ent1 = entropy(p1[p1 > 0])
    ent2 = entropy(p2[p2 > 0])
    normalizer = (ent1 + ent2) / 2
    if normalizer < 1e-12:
        return 0.0
    return float(mi / normalizer)


def ap_slice_matching(histo_data, atlas_slices, atlas_aps):
    """
    Find best-matching atlas coronal slice for each histology slice via NMI.
    All computations use downsampled images (factor 4) for speed.

    Returns:
        best_aps : list of dicts with atlas_idx, ap_mm, nmi
        nmi_profiles : list of dicts with aps, nmi, best_idx per histology slice
    """
    print("\n[Stage 1] NMI-based AP slice matching...")

    # Pre-downsample atlas slices
    atlas_down = [img[::4, ::4] for img in atlas_slices]

    best_matches = []
    nmi_profiles = []

    for hd in tqdm(histo_data, desc="Matching slices"):
        histo = hd["image"]
        # Downsample histology and mask to match atlas
        histo_ds = histo[::4, ::4]
        mask_ds = hd["weight"][::4, ::4] > 0.1

        nmi_curve = []
        for atlas_img in atlas_down:
            score = nmi_score(histo_ds, atlas_img, mask_ds, n_bins=32, downsample=1)
            nmi_curve.append(score)

        nmi_curve = np.array(nmi_curve)
        best_idx = int(np.argmax(nmi_curve))
        best_ap = atlas_aps[best_idx]
        best_score = float(nmi_curve[best_idx])

        best_matches.append({
            "atlas_idx": best_idx,
            "ap_mm": best_ap,
            "nmi": best_score,
        })
        nmi_profiles.append({
            "aps": [float(a) for a in atlas_aps],
            "nmi": [float(s) for s in nmi_curve.tolist()],
            "best_idx": best_idx,
        })

    return best_matches, nmi_profiles


def affine_registration_2d(fixed_img, moving_img, moving_mask,
                            shrink_factors=(8, 4, 1),
                            smoothing_sigmas=(4.0, 2.0, 0.0),
                            n_iterations=200):
    """
    2D affine registration using SimpleITK with masked mutual information.

    Pre-scales the histology to match atlas resolution (~39 µm/px) so both
    images have comparable pixel scales. Uses Similarity2DTransform for
    scale+rotation+translation fit.

    Returns:
        transform : CompositeTransform (similarity on downsampled space +
                    upscaling to bring back to histology resolution)
        quality : dict with final metric value
    """
    import SimpleITK as sitk

    # Downsample histology to match atlas pixel scale
    scale_factor = HISTOLOGY_PIXEL_SIZE_UM / (ATLAS_PIXEL_SIZE_MM * 1000)

    moving_ds = ndimage.zoom(moving_img, scale_factor, order=3)
    if moving_mask is not None:
        weight_ds = ndimage.zoom(moving_mask, scale_factor, order=1)
        mask_binary = (weight_ds > 0.1).astype(np.uint8)
    else:
        mask_binary = (moving_ds > 0).astype(np.uint8)

    def normalize_01(img):
        nz = img[img > 0]
        if len(nz) == 0:
            return img
        lo, hi = np.percentile(nz, 1), np.percentile(nz, 99)
        if hi <= lo:
            hi = lo + 1
        return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)

    fixed_norm = normalize_01(fixed_img)
    moving_norm = normalize_01(moving_ds)

    fixed_sitk = sitk.GetImageFromArray(fixed_norm)
    moving_sitk = sitk.GetImageFromArray(moving_norm)
    mask_sitk = sitk.GetImageFromArray(mask_binary)
    # Bug A fix: explicit physical spacing so transforms compose in mm across phases.
    # fixed_img is the full coronal at native atlas voxel scale, moving_ds/mask_ds
    # sit in that same atlas-pixel coordinate frame (after zoom by scale_factor).
    _atlas_px_spacing = (ATLAS_PIXEL_SIZE_MM, ATLAS_PIXEL_SIZE_MM)
    fixed_sitk.SetSpacing(_atlas_px_spacing)
    moving_sitk.SetSpacing(_atlas_px_spacing)
    mask_sitk.SetSpacing(_atlas_px_spacing)

    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.3)
    registration.SetMetricMovingMask(mask_sitk)

    registration.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0,
        minStep=1e-6,
        numberOfIterations=n_iterations,
        relaxationFactor=0.5,
        gradientMagnitudeTolerance=1e-8,
        estimateLearningRate=registration.EachIteration,
    )
    registration.SetOptimizerScalesFromPhysicalShift()

    initial_transform = sitk.CenteredTransformInitializer(
        fixed_sitk, moving_sitk,
        sitk.Similarity2DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS,
    )
    registration.SetInitialTransform(initial_transform, inPlace=False)

    registration.SetShrinkFactorsPerLevel(shrink_factors)
    registration.SetSmoothingSigmasPerLevel(smoothing_sigmas)

    final_transform_sitk = registration.Execute(fixed_sitk, moving_sitk)

    # Bug A+B fix: explicit mm spacing is set above on fixed_sitk, moving_sitk,
    # and mask_sitk, so the Similarity2DTransform is already in physical mm
    # and applies correctly to native-resolution histology. The previous
    # `ds_to_full` ScaleTransform wrapper was a workaround for missing spacing
    # and is now harmful (would scale mm coordinates by ~24x).
    #
    # We still wrap in a single-element CompositeTransform for backward
    # compatibility with `transform.GetNthTransform(0)` callers (Phase 3 write
    # site, plus the existing isinstance guards elsewhere). Without this
    # wrapper, those callers would AttributeError on a Similarity2DTransform.
    composite_transform = sitk.CompositeTransform(2)
    composite_transform.AddTransform(final_transform_sitk)

    quality = {
        "final_metric": float(registration.GetMetricValue()),
        "iterations": registration.GetOptimizerIteration(),
        "scale_factor": float(scale_factor),
    }

    return composite_transform, quality


def sitk_affine_to_matrix(transform):
    """Extract 2x3 matrix from SimpleITK transform."""
    import SimpleITK as sitk
    if isinstance(transform, sitk.CompositeTransform):
        inner = transform.GetNthTransform(0)
    else:
        inner = transform
    params = inner.GetParameters()
    if len(params) == 4:  # Similarity2DTransform: [scale, angle, tx, ty]
        s, angle, tx, ty = params[0], params[1], params[2], params[3]
        a = s * np.cos(angle)
        b = -s * np.sin(angle)
        c = s * np.sin(angle)
        d = s * np.cos(angle)
    else:  # AffineTransform(2): [a, b, c, d, tx, ty]
        a, b, c, d = params[0], params[1], params[2], params[3]
        tx, ty = params[4], params[5]
    return np.array([[a, b, tx], [c, d, ty]])


def sitk_affine_to_rigid_params(transform):
    """Decompose into interpretable params."""
    import SimpleITK as sitk
    if isinstance(transform, sitk.CompositeTransform):
        inner = transform.GetNthTransform(0)
    else:
        inner = transform
    params = inner.GetParameters()
    if len(params) == 4:  # Similarity2DTransform
        s, angle, tx, ty = params[0], params[1], params[2], params[3]
        return {
            "tx_px": float(tx),
            "ty_px": float(ty),
            "rotation_deg": float(np.degrees(angle)),
            "scale_x": float(s),
            "scale_y": float(s),
            "det": float(s * s),
        }
    else:  # AffineTransform(2)
        a, b, c, d = params[0], params[1], params[2], params[3]
        tx, ty = params[4], params[5]
        sx = np.sqrt(a**2 + c**2)
        sy = np.sqrt(b**2 + d**2)
        rotation = np.degrees(np.arctan2(c, a))
        return {
            "tx_px": float(tx),
            "ty_px": float(ty),
            "rotation_deg": float(rotation),
            "scale_x": float(sx),
            "scale_y": float(sy),
            "det": float(a * d - b * c),
        }


def generate_registration_qa(fixed_img, moving_img, mask, transform, best_ap,
                              slice_name, output_dir):
    """Generate QA figure for affine registration."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import SimpleITK as sitk

    # Warp histology to full coronal using the Phase 3 transform
    moving_sitk = sitk.GetImageFromArray(moving_img.astype(np.float32))
    fixed_sitk = sitk.GetImageFromArray(fixed_img.astype(np.float32))
    # Bug A fix: explicit physical spacing so Resample maps mm -> mm.
    # moving_img is native histology (1.6141 µm/px); fixed_img is the full
    # coronal slice (39.0625 µm/px, native atlas voxel scale).
    moving_sitk.SetSpacing((HISTOLOGY_PIXEL_SIZE_UM / 1000.0,
                            HISTOLOGY_PIXEL_SIZE_UM / 1000.0))
    fixed_sitk.SetSpacing((ATLAS_PIXEL_SIZE_MM, ATLAS_PIXEL_SIZE_MM))

    warped = sitk.Resample(moving_sitk, fixed_sitk, transform,
                           sitk.sitkLinear, 0.0)
    warped_arr = sitk.GetArrayFromImage(warped)

    def auto_contrast(img):
        nz = img[img > 0]
        if len(nz) == 0:
            return np.zeros_like(img, dtype=np.uint8)
        lo, hi = np.percentile(nz, 1), np.percentile(nz, 99)
        return np.clip((img - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)

    full_edges = np.abs(ndimage.sobel(fixed_img.astype(float), axis=0)) + \
                 np.abs(ndimage.sobel(fixed_img.astype(float), axis=1))
    full_edges = full_edges > np.percentile(full_edges[full_edges > 0], 95)

    n_cols = 4
    fig, axes = plt.subplots(1, n_cols, figsize=(20, 5))

    fig.suptitle(f"Affine Registration QA - {slice_name}\nMatched AP: {best_ap:+.2f} mm",
                 fontsize=13, fontweight='bold')

    axes[0].imshow(auto_contrast(fixed_img), cmap='gray')
    axes[0].set_title("Fixed (Full coronal, brainmasked)")
    axes[0].axis('off')

    axes[1].imshow(auto_contrast(moving_img), cmap='gray')
    axes[1].set_title("Moving (Histology)")
    axes[1].axis('off')

    axes[2].imshow(auto_contrast(warped_arr), cmap='gray')
    axes[2].set_title("Warped to Full coronal")
    axes[2].axis('off')

    axes[3].imshow(auto_contrast(warped_arr), cmap='gray')
    axes[3].imshow(full_edges, cmap='Reds', alpha=0.5)
    axes[3].set_title("Atlas edges overlay")
    axes[3].axis('off')

    plt.tight_layout()
    qa_path = output_dir / f"{slice_name}_affine_qa.png"
    plt.savefig(qa_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  QA figure saved: {qa_path}")
    return qa_path


def run_phase3():
    """Execute Phase 3: Coarse AP matching + 2D affine registration."""
    import json  # hoisted to top: later in this function we json.dump calibration
                 # before the original late `import json` would have executed,
                 # and Python's scoping rules made `json` local across the whole
                 # function body, causing UnboundLocalError on the earlier use.

    print("=" * 60)
    print("Phase 3: AP Matching + Affine Registration")
    print("=" * 60)

    transforms_dir = PROJECT_ROOT / "transforms"
    transforms_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = transforms_dir / "qa"
    qa_dir.mkdir(exist_ok=True)

    # --- Load data ---
    print("\n[1/5] Loading histology data and atlas volume...")
    histo_data = load_histology_data()
    print(f"  Histology slices: {len(histo_data)}")

    # --- Calibrate (R, S) ROI offset against atlas ---
    # Bug C fix: instead of always extracting the atlas crop at midline x bregma
    # height, search for the (R, S) offset where the histology ROI best matches.
    print("\n[2/5] Calibrating (R, S) ROI offset against the atlas...")
    t2s_data, t2s_affine = load_atlas_volume(T2S_PATH)
    brainmask_data = load_brainmask()
    codes_cal = nib.aff2axcodes(t2s_affine)
    ap_axis_cal = codes_cal.index("A")
    calibration = calibrate_roi_position_2d(
        histo_data[0]["image"],
        t2s_data, t2s_affine, brainmask_data,
        ap_axis=ap_axis_cal,
        target_ap_mm=AP_TARGET_MM,
    )
    print(
        f"  Calibrated (R, S) center: ({calibration['center_R_mm']:.3f}, "
        f"{calibration['center_S_mm']:.3f}) mm "
        f"(voxel R={calibration['center_R_voxel']}, "
        f"S={calibration['center_S_voxel']}, "
        f"NMI={calibration['nmi_score']:.4f}, "
        f"{calibration['n_evaluations']} evals, "
        f"method={calibration['calibration_method']})"
    )
    calibration_path = transforms_dir / "roi_calibration.json"
    with open(calibration_path, "w") as f:
        json.dump(calibration, f, indent=2)
    print(f"  Saved: {calibration_path}")

    # --- Re-extract atlas slices at the calibrated (R, S) center ---
    print("\n[3/5] Extracting atlas coronal slices at calibrated (R, S)...")
    atlas_slices, atlas_aps, _ = extract_coronal_slices_calibrated(
        t2s_data, t2s_affine, brainmask_data,
        calibration["center_R_mm"], calibration["center_S_mm"],
        HISTOLOGY_PIXEL_SIZE_UM / 1000.0, HISTOLOGY_FOV_PX,
        AP_SEARCH_START_MM, AP_SEARCH_END_MM, ap_axis=ap_axis_cal,
    )
    print(
        f"  Calibrated atlas slices: {len(atlas_slices)} "
        f"(AP {atlas_aps[0]:.2f} to {atlas_aps[-1]:.2f} mm)"
    )

    # --- Stage 1: NMI-based AP matching ---
    print("\n[4/5] NMI-based AP slice matching...")
    best_matches, nmi_profiles = ap_slice_matching(histo_data, atlas_slices, atlas_aps)

    for i, hd in enumerate(histo_data):
        bm = best_matches[i]
        print(f"  {hd['name']}: best AP = {bm['ap_mm']:+.2f} mm (NMI = {bm['nmi']:.4f})")

    # --- Stage 2: 2D affine registration ---
    print("\n[5/5] 2D affine registration (histology to FULL coronal atlas)...")
    results = []

    full_coronal_slices, full_aps = load_full_coronal_slices()

    for i, hd in enumerate(tqdm(histo_data, desc="Affine registration")):
        bm = best_matches[i]
        atlas_idx = bm["atlas_idx"]
        fixed_img = full_coronal_slices[atlas_idx]
        moving_img = hd["image"]
        moving_weight = hd["weight"]

        transform, quality = affine_registration_2d(
            fixed_img, moving_img, moving_weight,
            shrink_factors=(8, 4, 1),
            smoothing_sigmas=(4.0, 2.0, 0.0),
            n_iterations=200,
        )

        matrix = sitk_affine_to_matrix(transform)
        params = sitk_affine_to_rigid_params(transform)

        transform_path = transforms_dir / f"{hd['name']}_affine.txt"
        import SimpleITK as sitk
        sitk.WriteTransform(transform.GetNthTransform(0), str(transform_path))

        generate_registration_qa(
            fixed_img, moving_img, hd["mask"], transform,
            bm["ap_mm"], hd["name"], qa_dir,
        )

        result = {
            "name": hd["name"],
            "matched_ap_mm": bm["ap_mm"],
            "matched_nmi": bm["nmi"],
            "atlas_idx": bm["atlas_idx"],
            "affine_matrix": matrix.tolist(),
            "affine_params": params,
            "metric_final": quality["final_metric"],
            "optimizer_iterations": quality["iterations"],
            "transform_path": str(transform_path),
        }
        results.append(result)

        print(f"\n  {hd['name']}:")
        print(f"    AP match: {bm['ap_mm']:+.2f} mm (NMI={bm['nmi']:.4f})")
        print(f"    Affine: tx={params['tx_px']:.1f} ty={params['ty_px']:.1f} "
              f"rot={params['rotation_deg']:.1f}deg "
              f"sx={params['scale_x']:.3f} sy={params['scale_y']:.3f}")
        print(f"    Final metric: {quality['final_metric']:.4f}")

    # --- Save summary ---
    print("\nSaving registration summary...")
    summary_path = transforms_dir / "registration_summary.json"
    with open(summary_path, "w") as f:
        json.dump({
            "results": results,
            "nmi_profiles": nmi_profiles,
        }, f, indent=2)
    print(f"  Summary saved: {summary_path}")

    # --- NMI profile plot ---
    _plot_nmi_profiles(nmi_profiles, atlas_aps, histo_data, qa_dir)

    print("\n" + "=" * 60)
    print("Phase 3 Complete")
    print("=" * 60)
    for r in results:
        print(f"  {r['name']}: AP={r['matched_ap_mm']:+.2f}mm  "
              f"NMI={r['matched_nmi']:.4f}  "
              f"rot={r['affine_params']['rotation_deg']:.1f}deg")
    print(f"  Transforms: {transforms_dir}/*_affine.txt")
    print(f"  QA figures: {qa_dir}/*_affine_qa.png")
    print(f"  Summary: {summary_path}")

    return results, nmi_profiles


def _plot_nmi_profiles(nmi_profiles, atlas_aps, histo_data, qa_dir):
    """Plot NMI vs AP position for all slices."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(histo_data)))

    for i, profile in enumerate(nmi_profiles):
        aps = profile["aps"]
        nmis = profile["nmi"]
        best_idx = profile["best_idx"]
        ax.plot(aps, nmis, color=colors[i], linewidth=1.5,
                label=histo_data[i]["name"])
        ax.scatter(aps[best_idx], nmis[best_idx], color=colors[i],
                   marker='o', s=60, zorder=5)
        ax.axvline(x=aps[best_idx], color=colors[i], alpha=0.3, linestyle='--')

    ax.set_xlabel("AP Position (mm from Bregma)")
    ax.set_ylabel("Normalized Mutual Information")
    ax.set_title("NMI vs AP Slice Position (Coarse Matching)")
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)

    plot_path = qa_dir / "nmi_profiles.png"
    plt.savefig(plot_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  NMI profile plot saved: {plot_path}")


# ---------------------------------------------------------------------------
# Phase 4: Elastic (B-spline) Registration
# ---------------------------------------------------------------------------

def elastic_registration_bspline(fixed_img, moving_warped, moving_mask,
                                  grid_spacing_physical=0.200):
    """
    B-spline elastic registration on pre-warped images.
    Input images must already be aligned (affine pre-warp).

    Runs on pre-downsampled images for speed, upscales the deformation field.
    """
    import SimpleITK as sitk

    ds = 4
    fixed_ds = fixed_img[::ds, ::ds].copy()
    moving_ds = moving_warped[::ds, ::ds].copy()
    mask_ds = moving_mask[::ds, ::ds].copy()

    def normalize_01(img):
        nz = img[img > 0]
        if len(nz) == 0: return img
        lo, hi = np.percentile(nz, 1), np.percentile(nz, 99)
        if hi <= lo: hi = lo + 1
        return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)

    fixed_norm = normalize_01(fixed_ds)
    moving_norm = normalize_01(moving_ds)
    mask_binary = (mask_ds > 0.1).astype(np.uint8)

    fixed_sitk = sitk.GetImageFromArray(fixed_norm)
    moving_sitk = sitk.GetImageFromArray(moving_norm)
    mask_sitk = sitk.GetImageFromArray(mask_binary)
    # Bug A fix: ds=4 subsample means the working spacing is 4x the native
    # atlas voxel (156.25 µm/px) -- set it explicitly so the BSpline is
    # initialized and expressed in consistent physical mm units.
    _ds_spacing = (ATLAS_PIXEL_SIZE_MM * ds, ATLAS_PIXEL_SIZE_MM * ds)
    fixed_sitk.SetSpacing(_ds_spacing)
    moving_sitk.SetSpacing(_ds_spacing)
    mask_sitk.SetSpacing(_ds_spacing)

    # Restrict sampling to areas where both images have tissue
    fixed_mask = sitk.GetImageFromArray((fixed_ds > 0).astype(np.uint8))
    fixed_mask.SetSpacing(_ds_spacing)

    atlas_voxel_mm = ATLAS_PIXEL_SIZE_MM
    ds_size_mm = np.array(fixed_ds.shape) * atlas_voxel_mm * ds
    grid_size = [max(3, int(s / grid_spacing_physical)) for s in ds_size_mm]

    bspline = sitk.BSplineTransformInitializer(fixed_sitk, grid_size)

    registration = sitk.ImageRegistrationMethod()
    registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.3)
    registration.SetMetricMovingMask(mask_sitk)
    registration.SetMetricFixedMask(fixed_mask)

    registration.SetOptimizerAsGradientDescent(
        learningRate=0.5, numberOfIterations=30,
        convergenceMinimumValue=1e-4, convergenceWindowSize=5,
    )
    registration.SetOptimizerScalesFromPhysicalShift()
    registration.SetInitialTransform(bspline, inPlace=True)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetShrinkFactorsPerLevel([2, 1])
    registration.SetSmoothingSigmasPerLevel([1.0, 0.0])

    final_bspline_ds = registration.Execute(fixed_sitk, moving_sitk)

    # Bug B fix: explicit mm spacing is set above on fixed_sitk, moving_sitk,
    # mask_sitk, and fixed_mask, so the inner BSpline `final_bspline_ds` is
    # already in physical mm. The previous `scale_up` ScaleTransform wrapper
    # was a workaround for missing spacing and is now harmful (it would scale
    # mm coordinates by 4x). Return the BSpline directly.
    quality = {
        "final_metric": float(registration.GetMetricValue()),
        "iterations": registration.GetOptimizerIteration(),
        "grid_size": grid_size,
        "grid_spacing_mm": grid_spacing_physical,
        "downsample_factor": ds,
    }

    return final_bspline_ds, quality


def jacobian_determinant(transform, reference_image):
    """Compute Jacobian determinant of a transform."""
    import SimpleITK as sitk
    dvf = sitk.TransformToDisplacementField(
        transform, sitk.sitkVectorFloat64,
        reference_image.GetSize(), reference_image.GetOrigin(),
        reference_image.GetSpacing(), reference_image.GetDirection()
    )
    jacobian = sitk.DisplacementFieldJacobianDeterminant(dvf)
    return sitk.GetArrayFromImage(jacobian)


def generate_elastic_qa(fixed_img, moving_prewarped, bspline,
                         slice_name, output_dir, quality, affine_mi):
    """Generate QA figure for elastic registration."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import SimpleITK as sitk

    def auto_contrast(img):
        nz = img[img > 0]
        if len(nz) == 0:
            return np.zeros_like(img, dtype=np.uint8)
        lo, hi = np.percentile(nz, 1), np.percentile(nz, 99)
        return np.clip((img - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)

    fixed_sitk = sitk.GetImageFromArray(fixed_img.astype(np.float32))
    moving_sitk = sitk.GetImageFromArray(moving_prewarped.astype(np.float32))
    # Bug A fix: both inputs live in full-coronal geometry (39.0625 µm/px).
    _atlas_px_spacing = (ATLAS_PIXEL_SIZE_MM, ATLAS_PIXEL_SIZE_MM)
    fixed_sitk.SetSpacing(_atlas_px_spacing)
    moving_sitk.SetSpacing(_atlas_px_spacing)

    affine_warped = moving_prewarped

    elastic_warped_sitk = sitk.Resample(moving_sitk, fixed_sitk,
                                          bspline,
                                          sitk.sitkLinear, 0.0)
    elastic_warped = sitk.GetArrayFromImage(elastic_warped_sitk)

    jac = jacobian_determinant(bspline, fixed_sitk)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f"Elastic Registration QA - {slice_name}", fontsize=13, fontweight='bold')

    axes[0, 0].imshow(auto_contrast(fixed_img), cmap='gray')
    axes[0, 0].set_title("Fixed (Full coronal)")
    axes[0, 0].axis('off')

    axes[0, 1].imshow(auto_contrast(affine_warped), cmap='gray')
    axes[0, 1].set_title(f"Affine pre-warped\nMI={affine_mi:.4f}")
    axes[0, 1].axis('off')

    axes[0, 2].imshow(auto_contrast(elastic_warped), cmap='gray')
    axes[0, 2].set_title(f"Affine + BSpline\nMI={quality['final_metric']:.4f}")
    axes[0, 2].axis('off')

    # Difference map
    diff = np.abs(elastic_warped.astype(float) - affine_warped.astype(float))
    axes[1, 0].imshow(diff, cmap='hot')
    axes[1, 0].set_title(f"|BSpline - Affine| difference")
    axes[1, 0].axis('off')

    # Jacobian determinant
    brain_mask = fixed_img > 0
    jac_brain = jac[brain_mask]
    im = axes[1, 1].imshow(jac, cmap='RdBu_r', vmin=0.5, vmax=1.5)
    axes[1, 1].set_title(f"Jacobian det\nmean={jac_brain.mean():.3f} "
                          f"|J<0={np.sum(jac<0)}")
    axes[1, 1].axis('off')
    plt.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)

    # Summary
    axes[1, 2].axis('off')
    summary = [
        f"Grid: {quality.get('grid_size', '?')}",
        f"Spacing: {quality.get('grid_spacing_mm', '?'):.1f} mm",
        f"Iterations: {quality.get('iterations', '?')}",
        f"",
        f"Jacobian on brain:",
        f"  mean: {jac_brain.mean():.3f}",
        f"  std:  {jac_brain.std():.3f}",
        f"  min:  {jac_brain.min():.3f}",
        f"  max:  {jac_brain.max():.3f}",
        f"  |J|<0: {np.sum(jac < 0)} px",
    ]
    axes[1, 2].text(0.05, 0.95, '\n'.join(summary),
                    transform=axes[1, 2].transAxes,
                    fontsize=10, fontfamily='monospace',
                    verticalalignment='top')

    plt.tight_layout()
    qa_path = output_dir / f"{slice_name}_elastic_qa.png"
    plt.savefig(qa_path, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"  QA figure saved: {qa_path}")
    return qa_path


def run_phase4():
    """Execute Phase 4: Elastic (B-spline) registration."""
    import SimpleITK as sitk
    print("=" * 60)
    print("Phase 4: Elastic (B-spline) Registration")
    print("=" * 60)

    elastic_dir = PROJECT_ROOT / "transforms" / "elastic"
    elastic_dir.mkdir(parents=True, exist_ok=True)
    qa_dir = elastic_dir / "qa"
    qa_dir.mkdir(exist_ok=True)

    # --- Load data ---
    print("\n[1/4] Loading data...")
    histo_data = load_histology_data()
    full_coronal_slices, _ = load_full_coronal_slices()
    print(f"  Histology slices: {len(histo_data)}")
    print(f"  Full coronal slices: {len(full_coronal_slices)}")

    # --- Load affine transforms from Phase 3 ---
    import json
    transforms_dir = PROJECT_ROOT / "transforms"
    with open(transforms_dir / "registration_summary.json") as f:
        summary = json.load(f)
    results = summary["results"]

    print(f"\n[2/4] Loading affine transforms from Phase 3...")

    scale_factor = HISTOLOGY_PIXEL_SIZE_UM / (ATLAS_PIXEL_SIZE_MM * 1000)
    print(f"  Scale factor (histology → atlas): {scale_factor:.4f}")

    elastic_results = []

    print(f"\n[3/4] Running B-spline elastic registration...")
    for r in tqdm(results, desc="Elastic registration"):
        name = r["name"]
        atlas_idx = r["atlas_idx"]

        full_coronal = full_coronal_slices[atlas_idx]

        hd = next(h for h in histo_data if h["name"] == name)
        histo = hd["image"]
        weight = hd["weight"]

        # Pre-warp histology to atlas space using SimpleITK Resample
        histo_ds = ndimage.zoom(histo, scale_factor, order=3)
        weight_ds = ndimage.zoom(weight, scale_factor, order=1)
        affine_path = transforms_dir / f"{name}_affine.txt"

        histo_sitk = sitk.GetImageFromArray(histo_ds.astype(np.float32))
        weight_sitk = sitk.GetImageFromArray(weight_ds.astype(np.float32))
        fixed_sitk = sitk.GetImageFromArray(full_coronal.astype(np.float32))
        # Bug A fix: histo_ds and weight_ds sit at atlas-pixel scale after
        # zoom by scale_factor, and full_coronal is at native atlas voxel
        # scale -- both are 39.0625 µm/px = 0.0390625 mm/px.
        _atlas_px_spacing = (ATLAS_PIXEL_SIZE_MM, ATLAS_PIXEL_SIZE_MM)
        histo_sitk.SetSpacing(_atlas_px_spacing)
        weight_sitk.SetSpacing(_atlas_px_spacing)
        fixed_sitk.SetSpacing(_atlas_px_spacing)

        satk = sitk.ReadTransform(str(affine_path))
        histo_warped = sitk.GetArrayFromImage(
            sitk.Resample(histo_sitk, fixed_sitk, satk, sitk.sitkLinear, 0.0)
        ).copy()
        weight_warped = sitk.GetArrayFromImage(
            sitk.Resample(weight_sitk, fixed_sitk, satk, sitk.sitkNearestNeighbor, 0)
        ).copy()

        # Run BSpline on pre-warped histology (already in atlas space)
        bspline, quality = elastic_registration_bspline(
            full_coronal, histo_warped, weight_warped,
            grid_spacing_physical=1.0,  # coarser: 1000 µm grid for small FOV
        )

        # Save the inner BSpline (not the scale-up wrapper)
        inner_bspline = bspline.GetNthTransform(1) if isinstance(bspline, sitk.CompositeTransform) else bspline
        bspline_path = elastic_dir / f"{name}_bspline.txt"
        sitk.WriteTransform(inner_bspline, str(bspline_path))

        # Save composite (scale_up also needed for full-res application)
        composite_path = elastic_dir / f"{name}_composite.h5"
        sitk.WriteTransform(bspline, str(composite_path))

        # DVF in full-res atlas space
        fixed_sitk2 = sitk.GetImageFromArray(full_coronal.astype(np.float32))
        fixed_sitk2.SetSpacing(_atlas_px_spacing)
        dvf = sitk.TransformToDisplacementField(
            bspline, sitk.sitkVectorFloat64,
            fixed_sitk2.GetSize(), fixed_sitk2.GetOrigin(),
            fixed_sitk2.GetSpacing(), fixed_sitk2.GetDirection()
        )
        dvf_arr = sitk.GetArrayFromImage(dvf)
        dvf_path = elastic_dir / f"{name}_dvf.npy"
        np.save(str(dvf_path), dvf_arr)

        # Generate QA
        generate_elastic_qa(
            full_coronal, histo_warped, bspline, name, qa_dir, quality, r["metric_final"],
        )

        quality["affine_mi"] = r["metric_final"]

        elastic_results.append({
            "name": name,
            "bspline_path": str(bspline_path),
            "composite_path": str(composite_path),
            "dvf_path": str(dvf_path),
            "quality": quality,
        })

        print(f"\n  {name}: grid={quality['grid_size']} "
              f"MI: {r['metric_final']:.4f} → {quality['final_metric']:.4f} "
              f"({quality['iterations']} iter)")

    # --- Save summary ---
    print("\n[4/4] Saving elastic registration summary...")
    with open(elastic_dir / "elastic_summary.json", "w") as f:
        json.dump({"results": elastic_results, "scale_factor": scale_factor}, f, indent=2)

    print("\n" + "=" * 60)
    print("Phase 4 Complete")
    print("=" * 60)
    for r in elastic_results:
        q = r["quality"]
        print(f"  {r['name']}: grid={q['grid_size']} "
              f"MI: {q['affine_mi']:.4f} → {q['final_metric']:.4f}")
    print(f"  Transforms: {elastic_dir}/*_bspline.txt, *_composite.h5")
    print(f"  DVF: {elastic_dir}/*_dvf.npy")
    print(f"  QA figures: {qa_dir}/*_elastic_qa.png")

    return elastic_results


if __name__ == "__main__":
    import sys
    phase = sys.argv[1] if len(sys.argv) > 1 else "1"
    if phase == "1":
        run_phase1()
    elif phase == "2":
        run_phase2()
    elif phase == "3":
        run_phase3()
    elif phase == "4":
        run_phase4()
    else:
        print("Usage: python pipeline.py [1|2|3|4]")

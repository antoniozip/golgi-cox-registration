# Bug Analysis & Fix Plan: Golgi-Cox Registration Pipeline

## Executive Summary

The registration pipeline suffers from **6 critical bugs** and **4 medium-severity issues** that collectively explain why slices are poorly registered. The root cause is a chain of decisions that reduce the registration to operating on essentially noise-level signals: the histology is downsampled to 64×84 pixels, multi-modal features computed in Phase 1 are never used, the transform model is too restrictive, and the elastic registration grid is spread over the entire brain instead of the histology ROI.

---

## Evidence Summary

### Affine Registration Results (current pipeline)

| Slice | AP (mm) | NMI | Iters | Metric | Scale | Rot (°) | Status |
|-------|---------|-----|-------|--------|-------|---------|--------|
| s000 | +1.95 | 0.044 | 200 | -0.319 | 1.013 | -0.03 | Ran but weak signal |
| s001 | +2.34 | 0.030 | 50 | -0.280 | 1.018 | -0.17 | Premature convergence |
| s002 | +2.23 | 0.023 | 35 | -0.276 | 1.020 | -0.11 | Premature convergence |
| s003 | +2.50 | 0.027 | **1** | **-0.000** | 0.928 | -1.61 | **DEGENERATE** |
| s004 | +2.50 | 0.032 | 200 | -0.347 | 1.035 | 1.40 | Ran but weak signal |
| s005 | +2.58 | 0.024 | 30 | -0.272 | 1.012 | 0.06 | Premature convergence |

### Key Numbers

- NMI for AP matching: **0.023–0.044** (chance level ≈ 0.0–0.02 → barely above noise)
- Histology downsampled to **64×84 px** for affine registration (from 1566×2050)
- Histology occupies **2.1%** of the 512×512 fixed image
- Elastic B-spline: only **~3×3 control points** over the histology ROI
- Elastic converges in **4–5 iterations** (out of 30 max)
- **MIND, NGF, and gradient features computed in Phase 1 but never used** in registration

---

## BUG 1 (CRITICAL): Histology Downsampled to 64×84 Pixels

**Location**: `affine_registration_2d()`, line 1602
```python
scale_factor = HISTOLOGY_PIXEL_SIZE_UM / (ATLAS_PIXEL_SIZE_MM * 1000)
# = 1.6141 / 39.0625 = 0.04132
moving_ds = ndimage.zoom(moving_img, scale_factor, order=3)
# 1566 × 2050 → 64 × 84 pixels
```

**Impact**: The histology is reduced to 64×84 pixels before registration. At this resolution:
- All fine anatomical structure is lost (individual pixels represent ~39µm chunks)
- Mattes MI histograms are computed on ~5,376 pixels — far too few for reliable statistics
- The optimizer has almost no gradient signal to work with
- The 512×512 atlas fixed image is 98% empty relative to the histology

**Root Cause**: The code resamples histology to match atlas native resolution (39µm/px). This is unnecessary — the PLAN_v3 specifies working at native histology resolution (1566×2050). The correct approach is to work at an intermediate resolution (~10µm/px) where both images have meaningful detail.

**Fix**: Introduce a `WORKING_PIXEL_SIZE_UM = 10.0` parameter. Downsample histology to 10µm/px (253×330) and upsample atlas crop to match. This gives 83K pixels for statistics — 15x more than current.

---

## BUG 2 (CRITICAL): Multi-Modal Features Computed But Never Used

**Location**: Phase 1 (`run_phase1`, lines 605–643) computes MIND and gradient maps. Phase 3 (`affine_registration_2d`, line 1633) and Phase 4 (`elastic_registration_bspline`, line 2031) use `SetMetricAsMattesMutualInformation` on **raw intensities**.

**Impact**: Golgi-Cox histology and MRI T2* have fundamentally different contrast mechanisms:
- Golgi-Cox: dark neurons on light background (sparse, inverted contrast)
- MRI T2*: gray-white matter contrast (positive contrast)

Raw intensity Mattes MI on these modalities gives NMI scores of 0.02–0.04 (barely above noise). The MIND descriptor (Heinrich et al. 2012) was specifically designed for this problem — it captures local self-similarity patterns that are invariant to absolute intensity. The gradient magnitude is also modality-invariant: structural boundaries (ventricles, white matter tracts, cortex edges) produce gradients in both modalities.

**Root Cause**: The Phase 1 feature computation was added as a design step but was never wired into the registration functions. The PLAN_v3 explicitly calls for MIND in elastic registration, but the implementation uses raw intensity.

**Fix**: Compute gradient magnitude on both images at the working resolution, smoothed to anatomical scale (~100µm). Register on these gradient images using Mattes MI. This is simpler than MIND and captures the structural boundaries that are present in both modalities. The pre-computed MIND/gradient maps from Phase 1 can also be used directly.

---

## BUG 3 (HIGH): Similarity2DTransform Instead of AffineTransform

**Location**: `affine_registration_2d()`, line 1650
```python
initial_transform = sitk.CenteredTransformInitializer(
    fixed_sitk, moving_sitk,
    sitk.Similarity2DTransform(),  # ← 4 DOF only
    sitk.CenteredTransformInitializerFilter.MOMENTS,
)
```

**Impact**: Similarity2DTransform has only 4 degrees of freedom (uniform scale, rotation, translation). It cannot model:
- Non-uniform scaling (differential shrinkage in x vs y — common in histology)
- Shear (oblique cutting angle, mounting distortion)

The PLAN_v3 explicitly specifies "Affine (6 DOF) initialized at identity" (Section 4.2).

**Root Cause**: Likely chosen for simplicity/stability, but too restrictive for real histological tissue.

**Fix**: Use `sitk.AffineTransform(2)` (6 DOF: a, b, c, d, tx, ty).

---

## BUG 4 (HIGH): Elastic Registration Grid Covers Entire Brain

**Location**: `run_phase4()`, line 2204 and `elastic_registration_bspline()`, line 2026
```python
full_coronal = full_coronal_slices[atlas_idx]  # 512×512 = ~20×20mm
# ...
ds_size_mm = np.array(fixed_ds.shape) * atlas_voxel_mm * ds  # ~20×20mm
grid_size = [max(3, int(s / grid_spacing_physical)) for s in ds_size_mm]
# grid_size = [20, 20] over 20×20mm → 1mm spacing
```

**Impact**: The B-spline grid (20×20 control points at 1.0mm spacing) covers the entire 20×20mm atlas coronal slice. The histology occupies only 2.53×3.31mm = ~3×3 control points. The remaining ~97% of control points are unconstrained and meaningless, wasting optimizer effort and potentially introducing spurious deformations.

**Root Cause**: The fixed image for elastic registration is the full coronal slice. It should be cropped to the histology ROI + margin.

**Fix**: Crop the atlas to the histology FOV + 1mm margin. With a 200µm grid over ~4.5×5.3mm, the B-spline has ~22×27 control points — all influencing the histology region.

---

## BUG 5 (HIGH): Elastic Registration Converges in 4–5 Iterations

**Location**: `elastic_registration_bspline()`, lines 2038–2041
```python
registration.SetOptimizerAsGradientDescent(
    learningRate=0.5, numberOfIterations=30,
    convergenceMinimumValue=1e-4, convergenceWindowSize=5,
)
```

**Impact**: The optimizer converges in 4–5 iterations (out of 30 max). This means either:
1. The learning rate is too high (overshooting and the convergence window detects stability)
2. The metric surface is flat (no gradient signal — expected with raw intensity on 128×128 images)
3. The `convergenceMinimumValue=1e-4` is too large (stops too early)

**Root Cause**: Combination of BUG 1 (too few pixels), BUG 2 (raw intensity, no modality bridging), and too-aggressive convergence criteria.

**Fix**: Use `convergenceMinimumValue=1e-6`, increase to 200 iterations, and use gradient features for a meaningful metric surface.

---

## BUG 6 (HIGH): s003 Degenerate Registration (1 Iteration, Metric = 0.0)

**Location**: `affine_registration_2d()` for slice s003

**Evidence**:
- Optimizer iterations: 1
- Final metric: -0.0000 (exactly zero = zero mutual information)
- Scale: 0.928 (7% shrinkage — but with 1 iteration this is essentially the initial transform)

**Impact**: The registration for s003 produced a near-identity transform with zero MI. The optimizer immediately stopped because the metric gradient was zero — the images were statistically independent at the initial alignment.

**Root Cause**: At 64×84 pixels with raw Golgi-Cox vs MRI intensities, the Mattes MI histogram can be degenerate (all probability mass in a few bins), producing zero gradient. This is a direct consequence of BUG 1 and BUG 2.

**Fix**: Working at 10µm/px (253×330) with gradient features eliminates this degeneracy — 15x more pixels and modality-invariant features ensure a non-degenerate metric surface.

---

## BUG 7 (MEDIUM): Weight Map Binarized, Losing Spatial Information

**Location**: `affine_registration_2d()`, line 1605
```python
mask_binary = (weight_ds > 0.1).astype(np.uint8)
```

**Impact**: Phase 2 produces a continuous weight map `W_total` in [0,1] encoding:
- Edge confidence (sigmoidal falloff from tissue boundary)
- Saliency (anatomical boundary strength)

Binarizing at 0.1 throws away this spatial information. The crop border — which the PLAN_v3 specifically warns can "dominate registration metrics" — is only partially excluded.

**Fix**: Use the continuous weight map as the metric sampling probability, or at minimum use a higher threshold (0.3) to properly exclude border regions.

---

## BUG 8 (MEDIUM): No Histology Preprocessing for Cross-Modal Registration

**Location**: Registration functions normalize to [0,1] but don't address modality gap.

**Impact**: Golgi-Cox has inverted contrast (dark neurons on light background). The PLAN_v2 (Section 2.2) specifies "Background Inversion/Enhancement" and the PLAN_v3 (Section 3.2) specifies "Gradient Enhancement." Neither is implemented.

**Fix**: Compute gradient magnitude (already planned) and optionally invert histology before gradient computation. The gradient approach sidesteps the inversion issue entirely since gradients are computed on local intensity changes, not absolute values.

---

## BUG 9 (MEDIUM): AP Matching Uses Raw NMI, Not Feature-Based

**Location**: `ap_slice_matching()`, line 1559
```python
score = nmi_score(histo_ds, atlas_img, mask_ds, n_bins=32, downsample=1)
```

**Impact**: NMI scores of 0.023–0.044 are barely above chance. The AP matching is essentially random — multiple slices match to the same AP (s003, s004 both match +2.5mm) because the metric can't discriminate between adjacent atlas slices.

**Fix**: Use gradient-based NMI for AP matching. Compute gradient magnitude on both histology and atlas slices, then compute NMI on these feature images.

---

## BUG 10 (MEDIUM): Calibration Uses Only First Slice

**Location**: `run_phase3()`, line 1829
```python
calibration = calibrate_roi_position_2d(
    histo_data[0]["image"], ...
)
```

**Impact**: If s000 is atypical (e.g., different tilt or position), the calibration is wrong for all slices.

**Fix**: Average calibration results across all slices, or calibrate per-slice.

---

## Fix Implementation: pipeline_v2.py

### Architecture

```
Phase 1 & 2: UNCHANGED (from pipeline.py)
Phase 3 v2: Fixed AP matching + affine registration
  ├── preprocess_for_registration()  — gradient magnitude at 100µm scale
  ├── extract_atlas_crop_working()   — atlas ROI at 10µm/px with 1mm margin
  ├── ap_slice_matching_v2()         — gradient-based NMI
  ├── affine_registration_2d_v2()    — AffineTransform(6 DOF), gradient features, 10µm/px
  └── generate_registration_qa_v2()  — improved QA with gradient overlay
Phase 4 v2: Fixed elastic registration
  ├── elastic_registration_bspline_v2() — 200µm grid, 200 iters, cropped FOV
  └── generate_elastic_qa_v2()          — improved QA
```

### Key Parameters Changed

| Parameter | Old Value | New Value | Rationale |
|-----------|-----------|-----------|-----------|
| Working resolution | 39µm/px (64×84) | 10µm/px (253×330) | 15x more pixels for statistics |
| Transform type | Similarity2D (4 DOF) | Affine (6 DOF) | Handle non-uniform shrinkage + shear |
| Registration features | Raw intensity | Gradient magnitude (σ=100µm) | Bridge modality gap |
| Elastic fixed image | Full brain (512×512) | Cropped FOV+margin (~450×530) | B-spline focused on histology |
| Elastic grid spacing | 1.0mm (~3×3 over ROI) | 200µm (~22×27 over ROI) | Meaningful local deformation |
| Elastic iterations | 30 (converges in 4-5) | 200 (convergence 1e-6) | Allow proper optimization |
| Weight map | Binary (>0.1) | Continuous [0,1] | Preserve spatial weighting |
| AP matching metric | Raw NMI | Gradient NMI | Discriminative across modalities |

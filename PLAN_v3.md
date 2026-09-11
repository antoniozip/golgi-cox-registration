# PLAN v3: Golgi-Cox ROI Slice-to-Waxholm Atlas Registration

## Data Summary

| Parameter | Value |
|---|---|
| Pixels per slice | 2050 x 1566 |
| Physical pixel size | 1.6141 µm/px |
| FOV per slice | 3.31 mm x 2.53 mm |
| Slice count | 6 (s000–s005) |
| Section thickness | 100 µm |
| AP position | +2.5 mm from Bregma, extending ~0.5 mm posterior |
| Atlas | Waxholm Space Sprague-Dawley v4, 39 µm isotropic T2\* MRI + label map |
| Bit depth | 16-bit grayscale (`PhotoMetricInterpretation=1`, BlackIsZero) |
| File format | Single-page uncompressed TIFF, written by `tifffile.py` |

The slices are ROI subregion crops (not full coronal sections). At 3.31 x 2.53 mm and +2.5 mm AP from Bregma, expected visible structures include striatum (CPu), corpus callosum, lateral ventricle, and cortical layers.

Ruling: 3D volume reconstruction, gigapixel memory management, CycleGAN modality transfer, and whole-brain contour matching are not applicable.

---

## Pipeline Overview

```
Atlas MRI (39 µm)  ───resample──►  Atlas coronal slices (1.6141 µm/px)
                                         │
Slice TIFF ──► Tissue mask ──► NMI 1D search ──► Z-matched atlas slice
                                         │
                                   Affine registration (MMI, masked)
                                         │
                                   Elastic registration (MIND, SyN/B-spline, masked)
                                         │
                                   DVF ──► Warp atlas labels onto histology
```

---

## 1. Tissue Masking

### 1.1 Data Characteristics

From the six sample slices:

- Background (glass slide) is exactly zero intensity in all slices
- Each slice has exactly 1 connected tissue region
- 77–82% of pixels are non-zero (tissue)
- 2–5 disconnected background regions per slice: one large external region plus interior holes
- Interior holes range from single-pixel gaps to ~140K px (~4% of tissue area)
- s000 has tissue contacting all 4 frame borders; s001–s005 have 100% zero right and bottom borders
- Otsu threshold within tissue gives ~18,000 (not useful for tissue/background separation since background is exactly zero)

### 1.2 Layer 1: Binary Tissue Mask (M_clean)

The background/tissue separation is trivial because background pixels are exactly zero. However, morphological cleanup handles edge irregularities and small interior holes.

```
M_raw = I > 0

M_clean = binary_closing(M_raw, footprint=disk(5))
M_clean = binary_opening(M_clean, footprint=disk(3))
```

- Closing radius 5 px (~8 µm): fills narrow tears and gaps between neurons
- Opening radius 3 px (~5 µm): removes isolated bright debris on glass
- Effect: <0.5% of pixels change; the mask is already good before cleanup

### 1.3 Layer 2: Interior Hole Classification

Interior background regions (holes within the tissue mask) are classified to distinguish anatomical voids from tissue damage:

| Feature | Condition | Classification |
|---|---|---|
| area < 500 px | Small | Fill into tissue mask (neuronal gaps) |
| area >= 500 px, solidity < 0.7 | Irregular | Exclude (likely tear/fold) |
| area >= 500 px, circularity > 0.6 | Round | Keep as void — possible ventricle or anatomical cavity |
| area >= 500 px, aspect ratio > 3 | Elongated | Exclude (likely tear) |
| otherwise | Ambiguous | Flag for manual review in Napari |

Solidity = area / convex_hull_area. Circularity = 4π * area / perimeter².

A 2-minute manual review per slice in Napari resolves flagged holes. The hole mask is subtracted from `M_clean`:

```
M_holes = holes classified as tears
M_tissue = M_clean & ~M_holes
```

### 1.4 Layer 3: Edge Confidence Map (W_edge)

The irregular tissue boundary is a crop artifact, not an anatomical boundary. Sharp tissue/background edges at the crop border can dominate registration metrics. A sigmoidal falloff from the tissue boundary prevents this:

```
D = distance_transform_edt(M_tissue)         # Euclidean distance from nearest background pixel
W_edge = 1.0 - exp(-D / σ)                   # sigmoidal ramp, σ = 50 px (~81 µm)
```

- σ = 50 px (~81 µm) matches ~2 atlas voxels
- Edge voxels (D → 0) get weight ~0, interior voxels (D ≫ σ) get weight ~1
- This smoothly excludes border regions from driving the registration without creating a hard boundary

### 1.5 Layer 4: Salient Structure Weight (W_structure)

Within the tissue, anatomical boundaries (ventricle edges, white matter tracts, cortical layer transitions) carry more registration signal than uniform parenchyma. A gradient-based saliency map emphasizes informative regions:

```
G = sqrt((dI/dx)² + (dI/dy)²)               # gradient magnitude (Sobel)
G_smooth = gaussian_filter(G, σ=80 px)        # smooth to anatomical scale (~130 µm)
W_structure = G_smooth / (G_smooth.max() + ε) # normalize to [0, 1]
```

- σ = 80 px (~130 µm): smoothing to the scale of atlas structures, suppressing single-neuron detail
- This captures ventricular boundaries, white/grey matter transitions, and major tissue density changes

### 1.6 Combined Registration Weight

```
W_total = M_tissue * W_edge * (0.5 + 0.5 * W_structure)
```

Resulting weight distribution:
- **~1.0**: Interior tissue with prominent anatomical boundaries
- **~0.5**: Interior tissue with uniform appearance
- **~0.0**: Background, tears, and crop border transition zone

This weight map is passed as `fixed_mask` and `moving_mask` to ANTs/elastix. Metrics (NMI, MIND, cross-correlation) are computed only where `W_total > 0`, with partial weighting by `W_total`.

### 1.7 Mask Quality Assurance

| Check | Method | Pass criterion |
|---|---|---|
| No tissue excluded | Overlay `M_tissue` on original image in Napari | All non-background tissue visible |
| No background included | Binary AND of `M_tissue` with image < 100 | Result empty |
| Holes correctly classified | Rapid visual sweep of flagged holes | No anatomical voids excluded, no tears included |
| Edge falloff appropriate | Check `W_edge` overlay | Ramp width ~100 px, full weight by ~150 px inward |

---

## 2. Atlas Preparation

### 2.1 Download and Extraction

- Source: Waxholm Space Sprague-Dawley v4 from [NITRC](https://www.nitrc.org/projects/whs-sd-atlas)
- Files: T2\* MRI template (`WHS_SD_rat_T2star_v1.01.nii`), annotation volume (`WHS_SD_rat_atlas_v4.nii`)
- Resolution: 39 µm isotropic, dimensions ~512 x 1024 x 512

### 2.2 Coronal Slice Extraction

- Extract coronal slices at AP range +1.5 to +3.5 mm from Bregma (wider window around the known +2.0 to +2.5 mm location for AP search)
- Resample each coronal slice from 39 µm to 1.6141 µm/px via cubic B-spline interpolation
- Atlas AP spacing: 100 µm histology section corresponds to ~2.6 atlas slices (39 µm spacing)

### 2.3 MIND Descriptor Precomputation

Compute the Modality Independent Neighbourhood Descriptor (MIND) on all atlas slices for the elastic registration stage. MIND captures local self-similarity patterns that are invariant to absolute intensity, making it robust for optical → MRI registration.

Parameters:
- Patch radius: 2 px (atlas space, ~78 µm)
- Search radius: 6 px (atlas space)
- Output: 12-channel MIND feature image per atlas slice

### 2.4 Atlas Label Map Preparation

Resample the annotation volume to 1.6141 µm/px in-plane at the target AP locations. The label hierarchy provides region IDs for post-registration quantification.

---

## 3. Preprocessing

### 3.1 Intensity Normalization

Histology intensity range (~5–27K within tissue) must be matched to atlas T2\* MRI range (~0–1000) for MIND (which is intensity-invariant) but also for visual overlay. For NMI and MIND metrics this is optional (both are intensity-scale-invariant), but it helps for debugging visualizations.

```
I_norm = linear_rescale(I, p_low=1st_percentile, p_high=99th_percentile, target_range=[atlas_min, atlas_max])
```

### 3.2 Gradient Enhancement

Optionally compute an edge-enhanced version for affine registration initialization:

```
I_edge = gaussian_gradient_magnitude(I_norm, σ=10 px)   # ~16 µm, tissue-level edges
```

This can supplement the raw intensity in cases where direct mutual information struggles with texture mismatch.

---

## 4. Registration Pipeline

All steps operate at the native 2050 x 1566 resolution. Downsamping is not needed (3.2 MP fits easily in memory).

### 4.1 Stage 1: Coarse AP Slice Matching (1D Search)

**Goal**: Identify the best-matching atlas coronal slice for each histology slice, resolving any AP ordering ambiguity (low inter-slice correlations suggest the sequential order may not reflect physical adjacency).

**Method**:
```
For each histology slice:
  For each atlas slice in AP range [+1.5, +3.5] mm:
    NMI_score = normalized_mutual_information(histology, atlas_slice, mask=W_total)
  Select atlas slice with maximum NMI_score
```

**Implementation**: `sklearn.metrics.normalized_mutual_info_score` on masked, binned pixel intensities. The 1D search is cheap (~200 atlas slices x 6 histology slices = 1200 NMI evaluations).

**Output**: Per-slice best AP match, plus NMI-vs-AP curve for quality assessment.

### 4.2 Stage 2: 2D Affine Registration

**Goal**: Correct global translation, rotation, scaling, and shear between histology ROI and the matched atlas coronal slice.

**Method**:
- **Metric**: Mattes Mutual Information (50 bins, 20% sampling rate), masked by `W_total`
- **Transform**: Affine (6 DOF) initialized at identity
- **Multi-resolution**: 3-level Gaussian pyramid (native, 4x, 8x downsampling)
- **Optimizer**: Regular Step Gradient Descent, 200 iterations per level, learning rate 1.0
- **Implementation**: SimpleITK (`sitk.ImageRegistrationMethod`)

**Parameters**:
```
registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
registration.SetOptimizerAsRegularStepGradientDescent(
    learningRate=1.0, numberOfIterations=200,
    minStep=1e-6, relaxationFactor=0.5
)
registration.SetShrinkFactorsPerLevel([8, 4, 1])
registration.SetSmoothingSigmasPerLevel([4, 2, 0])
```

**Output**: 2D affine transform `T_affine(slice_i)` mapping histology → atlas coordinates.

**Validation**: Overlay atlas edges on histology after affine transform. Expect gross alignment within ±200 µm.

### 4.3 Stage 3: 2D Elastic Registration

**Goal**: Correct local non-linear deformations (tissue shrinkage, mounting distortion) within the ROI.

**Method A -- ANTs SyN (preferred)**:
- **Metric**: MIND (Modality Independent Neighbourhood Descriptor), masked by `W_total`
- **Transform**: SyN diffeomorphic (gradient step 0.25), Gaussian regularization ([3, 2, 1] mm in physical units)
- **Multi-resolution**: 3 levels (shrink factors [4, 2, 1])
- **Implementation**: `ants.registration()`

```
registration = ants.registration(
    fixed=atlas_slice,
    moving=histology_slice,
    type_of_transform='SyN',
    reg_iterations=[100, 70, 40],
    syn_metric='MIND',
    syn_sampling=2,
    mask=W_total,
    verbose=True
)
```

**Method B -- elastix B-spline (alternative)**:
- **Metric**: AdvancedMattesMutualInformation or AdvancedNormalizedCorrelation on MIND features
- **Transform**: Cubic B-spline grid, final spacing 200 µm (124 px) → refined to 80 µm (50 px)
- **Multi-resolution**: 3 levels

```
# elastix parameter file (affine + bspline):
(FixedImagePyramid "FixedShrinkingImagePyramid")
(MovingImagePyramid "MovingShrinkingImagePyramid")
(ImagePyramidSchedule 8 8 4 4 2 2 1 1)
(Metric "AdvancedMattesMutualInformation")
(NumberOfHistogramBins 32)
(Transform "BSplineTransform")
(FinalGridSpacingInPhysicalUnits 80.0)
```

**Output**: Per-slice deformation field `DVF(slice_i)` in physical coordinates.

### 4.4 Stage 4: Coordinate Application

Apply the composite transform to map atlas labels onto histology coordinates:

```
For each histology slice:
  T_composite = T_affine ∘ DVF
  atlas_labels_on_histology = apply_transform(T_composite, atlas_label_map)
```

For neuronal coordinate mapping (if Golgi neurons are traced/segmented):
```
For each neuron coordinate (x, y) on slice_i:
  (x_atlas, y_atlas, z_atlas) = T_composite(x, y, z_slice)
```

This is a coordinate transform, not a pixel warp. Sparse neuronal coordinates are cheap to transform regardless of raw image resolution.

---

## 5. Validation

### 5.1 Mask Quality (per slice)

| Check | Method | Pass criterion |
|---|---|---|
| Tissue completeness | Napari overlay of `M_tissue` on `I` | No tissue excluded |
| Background exclusion | Histogram of `I[M_tissue == 0]` | 99th percentile ≤ 10 |
| Hole classification | Visual sweep of flagged holes | No misclassifications |
| Edge falloff | Inspect `W_total` overlay | Smooth transition |

### 5.2 Affine Registration Quality

| Check | Method | Pass criterion |
|---|---|---|
| Gross alignment | Napari: atlas edges overlaid on histology | Visible match of major structures |
| NMI improvement | Compare NMI pre/post affine | Increase ≥ 10% |
| No divergence | Check final transform parameters | Rotation ≤ 30°, scale ∈ [0.5, 1.5] |

### 5.3 Elastic Registration Quality

| Check | Method | Pass criterion |
|---|---|---|
| Target Registration Error | 5–10 manual landmarks per slice (corpus callosum boundary, ventricle edges, white matter tracts visible within ROI) | TRE < 80 µm (~50 px) |
| Topology preservation | Jacobian determinant of DVF within `M_tissue` | All `|J| > 0`, median `|J| ∈ [0.7, 1.3]` |
| Visual overlay | Napari: warped atlas labels on histology | Boundary alignment within 2–3 atlas voxels |
| No overfitting | DVF smoothness (Laplacian of DVF within `M_tissue`) | Mean Laplacian ||∇²DVF|| < 0.1 µm⁻¹ |

### 5.4 Cross-Slice Consistency

| Check | Method | Pass criterion |
|---|---|---|
| AP monotonicity | Registered Z-coordinates vs slice index | Monotonically increasing or decreasing; flag if not |
| Structure continuity | Atlas label agreement between adjacent slices | Same anatomical regions present in expected order |

---

## 6. Implementation Stack

| Component | Library | Purpose |
|---|---|---|
| Image I/O | `tifffile`, `nibabel` | Histology TIFF, atlas NIfTI |
| Masking & preprocessing | `scikit-image`, `scipy.ndimage`, `numpy` | Morphological ops, distance transform, gradients |
| Registration | `SimpleITK`, `ANTsPy` (or `elastix` CLI) | Affine + deformable registration |
| MIND computation | `SimpleITK` (`sitk.MindEdgePotentialImageFilter`) or custom | Multi-modal metric |
| Visualization | `napari` with atlas overlay, `matplotlib` for reports | Visual QA + report figures |
| Orchestration | Single Python script (~300 lines) or Jupyter notebook | Pipeline execution |

---

## 7. File Outputs

```
project_root/
├── masks/
│   ├── slice_s000_mask.tif           # Binary tissue mask (M_tissue)
│   ├── slice_s000_weight.tif         # Float32 weight map (W_total)
│   └── ...
├── transforms/
│   ├── slice_s000_affine.txt         # Affine transform parameters
│   ├── slice_s000_dvf.npy            # Deformation vector field (H, W, 2)
│   └── ...
├── results/
│   ├── slice_s000_labels.tif         # Atlas labels warped to histology
│   ├── slice_s000_overlay.png        # Napari screenshot with atlas overlay
│   ├── registration_report.pdf       # TRE, NMI curves, Jacobian maps
│   └── ...
└── pipeline.py                       # Self-contained pipeline script
```

---

## 8. Phases & Timeline

| # | Phase | Activity | Effort |
|---|---|---|---|
| 1 | Atlas setup | Download WHS v4, resample coronal slices, compute MIND | 1 day |
| 2 | Masking | Implement 4-layer masking, manual QA per slice | 1 day |
| 3 | Coarse matching | NMI-based AP search, affine registration | 1 day |
| 4 | Elastic registration | SyN/B-spline parameter tuning, apply to all slices | 2 days |
| 5 | Validation | Landmark annotation, TRE calculation, Jacobian check, report | 1 day |

**Total**: ~1 week (single developer, interactive workflow).

---

## 9. Risk Mitigations

| Risk | Probability | Mitigation |
|---|---|---|
| **AP search ambiguity** | Medium | 6 slices over 0.5 mm may have flat NMI curves. Fallback: assume s000 = most anterior (+2.5 mm), s005 = most posterior (+2.0 mm), evenly spaced |
| **Low contrast for MIND** | Medium | If MIND features are too sparse (Golgi-only contrast), fall back to normalized gradient field (NGF) metric or direct Mattes MI on gradient magnitude images |
| **Tissue tears within ROI** | Low | Layer 2 hole classification catches most tears. Large tears get masked out; the SyN regularization naturally interpolates |
| **Registration failure on individual slices** | Low | Affine-only fallback with manual landmark refinement. 6 slices makes manual correction feasible |
| **Atlas annotation inaccuracy at 1.6 µm/px** | Low | WHS labels are macroscopic (39 µm native). Resampling to 1.6 µm doesn't add information. Map labels at atlas-native resolution, then upsample the label coordinates |

---

*Adapted from PLAN.md, reduced from 14 weeks to ~1 week by scoping to the actual data: 6 ROI subregion slices at known AP position with 2D slice-to-volume registration.*

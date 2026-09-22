# Architecture

**Analysis Date:** 2026-09-22

## Pattern Overview

**Overall:** Script-oriented scientific image-processing pipeline with a current v4 orchestration path and three retained legacy pipelines.

The production path is a staged, batch-oriented registration workflow centered on `pipeline_v4.py`. It is not a package with service boundaries: reusable functions are imported directly from the older monolith (`pipeline.py`) and v2 feature helpers (`pipeline_v2.py`). Intermediate and final artifacts are persisted in repository directories and reused by companion scripts.

**Key Characteristics:**
- Atlas volumes, masks, TIFF sections, transforms, reports, and QA images are filesystem-backed inputs/outputs.
- Registration is explicitly staged: calibration and orientation, AP-constrained rigid search, bounded affine, bounded elastic, then parcel resampling.
- Every slice has a report and a best-so-far transform; failed later stages fall back to the preceding accepted stage.
- The v1–v3 files remain executable comparison implementations rather than internal modules of v4.
- Geometry uses NumPy/scipy arrays for image operations and SimpleITK transforms/resampling for registration and label projection.

## Layers

**Data and atlas I/O:**
- Purpose: Load NIfTI atlas volumes, affine metadata, brain masks, labels, label descriptions, and histology TIFFs.
- Location: `pipeline.py`, `pipeline_v4.py`, `atlas/`, `slices/`.
- Contains: `load_atlas_volume`, `load_brainmask`, coordinate conversion, `load_histology_data`, and filename/path constants.
- Depends on: nibabel, tifffile, NumPy, the atlas files in `atlas/`.
- Used by: all pipeline generations and post-processing scripts.

**Histology masking and preparation:**
- Purpose: Turn raw Golgi–Cox images into tissue masks, clean holes/fragments, and provide weighted/centroid-aligned working frames.
- Location: `pipeline.py` (legacy four-layer mask), `slice_detection.py` (current v2 detector), `masks/`, `masks_v2/`.
- Contains: `mask_layer1_binary` through `process_slice_masking` in `pipeline.py`; `detect_slice` and morphology helpers in `slice_detection.py`.
- Depends on: scipy ndimage, scikit-image morphology/measurement, raw TIFFs in `slices/`.
- Used by: `pipeline_v4.py` through `apply_mask_source`; `extract_s1.py` and `make_overlay.py` also select the configured masks.

**Atlas slice/crop and feature layer:**
- Purpose: Identify the AP axis, extract coronal atlas data, crop it to the calibrated histology field of view, and compute gradient/MIND/NGF-style features.
- Location: `pipeline.py`, `pipeline_v2.py`, and the v4 functions in `pipeline_v4.py`.
- Contains: `extract_coronal_slices`, `atlas_crop_working_k`, `fixed_frame_features`, `compute_gradient_feature`, resizing, and AP conversion helpers.
- Depends on: NIfTI affine orientation, configured physical pixel sizes, NumPy/scipy.
- Used by: v4 orientation and registration stages; legacy phases write precomputed atlas slices under `atlas_slices/`.

**Registration orchestration:**
- Purpose: Run the per-slice lifecycle and enforce physical/quality gates.
- Location: `pipeline_v4.py`, especially `main`, `stage0_orientation`, `register_slice`, and `stage1_rigid`–`stage3_elastic`.
- Contains: area-conservation pixel calibration, discrete rotation selection, AP-prior search, rigid grid search, SimpleITK affine refinement, B-spline refinement, and fallback selection.
- Depends on: data/feature helpers from `pipeline.py` and `pipeline_v2.py`, `config_v4.yaml`, SimpleITK.
- Used by: the command line (`python pipeline_v4.py all`) and by `make_overlay.py` for transform replay.

**Parcel and QA output:**
- Purpose: Project WHS labels into the original histology grid, quantify regions, and create human-review artifacts.
- Location: `pipeline_v4.py` (`stage4_parcels`, `parcels_to_csv`, `generate_montage`), `make_overlay.py`, `extract_s1.py`, `v4/`.
- Contains: inverse transform chains, nearest-neighbor label resampling, boundary-distance confidence, CSV summaries, montages, overlays, and S1-specific extraction.
- Depends on: accepted transform files/reports, atlas labels, label descriptions, configured tissue masks.
- Used by downstream analysis and QA; `extract_s1.py` restricts the registered labels to S1 subregions.

**Legacy comparison implementations:**
- Purpose: Preserve earlier approaches and their outputs for comparison and debugging.
- Location: `pipeline.py`, `pipeline_v2.py`, `pipeline_v3.py`, `atlas_slices/`, `transforms/`, `transforms_v2/`, `transforms_v3/`.
- Contains: v1 monolithic phases, v2 working-resolution/affine rewrite, and v3 pseudo-Nissl + ANTs SyN workflow.
- Depends on: the same atlas and histology data, with v3 additionally using ANTsPy.
- Used by: direct script execution and historical QA; v4 does not call their top-level phase runners.

## Data Flow

**Current v4 batch:**

1. `pipeline_v4.py:main` reads `config_v4.yaml`, label descriptions, atlas T2*, brain mask, label volume, and all raw TIFFs.
2. `apply_mask_source` replaces v1 mask data with matching files from `masks_v2/` when configured, falling back per slice to `masks/`.
3. `calibrate_pixel_size` compares masked histology area with an atlas brain-mask slice and writes `v4/pixel_calibration.json`; `calibrate_roi_position_2d` establishes a shared R/S ROI center.
4. `stage0_orientation` tests `k ∈ {0,1,2,3}` 90-degree rotations on the configured reference section and writes `v4/orientation_choice.json`.
5. Each `register_slice` builds coarse and fine centroid-aligned frames, derives `ap_prior_mm` from the section name, and searches a bounded AP grid.
6. `stage1_rigid` performs coarse and fine rotation/scale/translation searches using weighted gradient NMI. An area-derived scale anchor can trigger a second bounded search.
7. Stage 2 attempts a SimpleITK Mattes-MI affine refinement. Implausible or non-improving results are replaced by the deterministic bounded grid fallback or the rigid result.
8. Stage 3 optimizes a B-spline on top of the current transform, clamps displacement, checks Jacobian bounds, and accepts it only when the configured NMI gate passes.
9. The accepted transform resamples gradient/raw images for QA, then `stage4_parcels` maps the atlas label plane back through the inverse chain to the original histology orientation.
10. `parcels_to_csv` writes parcel measurements and boundary confidence; the driver writes per-slice reports and merges them into `v4/batch_summary_v4.json`.

**Legacy v1 flow:**

1. `pipeline.py:run_phase1` loads the atlas and generates resampled coronal material under `atlas_slices/` and `atlas_slices_full/`.
2. `pipeline.py:run_phase2` creates four-layer tissue/void/weight masks under `masks/`.
3. `pipeline.py:run_phase3` performs AP matching and 2D affine registration, persisting transforms and QA under `transforms/`.
4. `pipeline.py:run_phase4` performs B-spline registration and parcel/QA output.

**State Management:**
- No database or in-memory batch service exists. State is reports, JSON summaries, TIFF/CSV products, and SimpleITK transform files.
- The v4 process recomputes calibration/orientation on each batch invocation, while `make_overlay.py` and `extract_s1.py` consume persisted v4 reports, centers, orientation, and final transforms.
- `pipeline_v4.py` caches only parsed YAML in `_CONFIG_CACHE`; image and transform state is local to each operation.

## Key Abstractions

**Histology frame:**
- Purpose: Represent a rotated, resized, centroid-aligned section plus mask and gradient.
- Examples: `pipeline_v4.py:histology_frame`, `pipeline_v4.py:_hist_pyramid_from_hd`.
- Pattern: dictionaries carry arrays, physical pixel size, shape, centroid shift, and pyramid level rather than a formal class.

**Atlas fixed frame:**
- Purpose: Represent the AP-selected, R/S-oriented atlas crop corresponding to a histology frame.
- Examples: `pipeline_v4.py:fixed_frame_features`.
- Pattern: dictionaries carry crop arrays, mask, physical origin, crop offsets, and gradient features.

**Transform chain:**
- Purpose: Maintain one explicit sampling convention from histology frame to atlas frame and invert it for parcel output.
- Examples: `pipeline_v4.py:rigid_to_sitk_sampling`, `_compose_sampling`, `stage4_parcels`.
- Pattern: SimpleITK `CompositeTransform`; the v4 self-test documents and verifies image-resampling order versus point-map order.

**Acceptance gate/report:**
- Purpose: Make every stage auditable and preserve the best valid transform.
- Examples: `pipeline_v4.py:register_slice`, `write_report`, and `v4/reports/*_report.json`.
- Pattern: stage quality dictionaries and `report["gates"]` record accepted/rejected paths, reasons, NMI, geometric bounds, and final stage.

**Label extraction:**
- Purpose: Convert registered geometry into atlas parcel IDs and confidence-aware measurements.
- Examples: `pipeline_v4.py:stage4_parcels`, `parcels_to_csv`.
- Pattern: nearest-neighbor resampling for categorical labels, rotation back to source orientation, then pixel counts and boundary-distance metrics.

## Entry Points

**Current registration CLI:**
- Location: `pipeline_v4.py:main`.
- Triggers: `python pipeline_v4.py all [--slice NAME]` or `python pipeline_v4.py selftest`.
- Responsibilities: initialize output directories, load inputs, calibrate shared geometry, choose orientation, run slices, and merge the batch summary.

**Mask detector CLI:**
- Location: `slice_detection.py:main`.
- Triggers: direct execution with optional slice-name filters.
- Responsibilities: detect masks for all TIFFs and write `masks_v2/*_mask.tif`, contours, detection summary, and QA.

**Overlay/replay CLI:**
- Location: `make_overlay.py:main`.
- Triggers: direct execution with `--slice`, `--selftest`, and optional `--relabel`.
- Responsibilities: reload reports/transforms, verify geometry chains, render overlays, and optionally refresh parcel outputs without rerunning registration.

**S1 extraction CLI:**
- Location: `extract_s1.py:main`.
- Triggers: direct execution with optional `--slice`.
- Responsibilities: reload registered v4 state and extract S1 masks, symmetry statistics, CSV data, and QA figures.

**Legacy pipeline CLIs:**
- Locations: `pipeline.py:if __name__ == "__main__"`, `pipeline_v2.py:...`, and `pipeline_v3.py:...`.
- Triggers: direct execution; their phase runners implement the historical workflows described in `README.md`.

**Exploration/probe utilities:**
- Locations: `explore_atlas.py:main`, `probe_ap_scan.py:main`, and `render_rim_qa.py`.
- Responsibilities: inspect atlas labels/AP coverage and produce targeted diagnostic figures; they are not required by the v4 batch driver.

## Error Handling

**Strategy:** Fail fast for missing required inputs, record recoverable registration failures in reports, and fall back to the last accepted stage.

**Patterns:**
- `pipeline.py:load_atlas_volume` and `load_brainmask` raise `FileNotFoundError` for missing atlas files.
- SimpleITK optimizer runtime errors are caught in `stage2_affine` and `stage3_elastic`; quality dictionaries mark the stage rejected.
- Invalid or non-improving transforms are rejected by rotation/scale/shear/determinant, NMI, displacement, and Jacobian gates.
- `main` returns status `1` for unknown slices or all-invalid ROI calibration; per-slice reports remain the diagnostic source.
- Post-processing skips slices when `make_overlay.py` chain verification fails.

## Cross-Cutting Concerns

**Logging:** `print` statements provide stage timings and gate decisions; JSON reports in `v4/reports/` are the durable execution log.

**Validation:** Input existence and array shapes are checked during loading/mask replacement; transform semantics are validated by `pipeline_v4.py:selftest` and `make_overlay.py` chain probes.

**Coordinate conventions:** NIfTI orientation codes determine the AP axis; image arrays use row/column indexing while SimpleITK physical coordinates use x/y (column/row). Rotation, centroid shifts, crop offsets, and inverse transforms are explicitly composed in `stage4_parcels`.

**Configuration:** `config_v4.yaml` is the tuning surface for mask source, pixel calibration, orientation, AP prior, rigid search, affine/elastic gates, parcel confidence, and QA.

---

*Architecture analysis: 2026-09-22*

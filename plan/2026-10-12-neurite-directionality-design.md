# Neurite directionality per atlas parcel — design

Date: 2026-10-12. Status: approved in conversation, awaiting spec review.

## Goal

For every registered Golgi-Cox section of the MIA / Sham batch (68 sections,
`slices/MIA`, `slices/Veh_MIA`), segment individual neurons (soma + neurites:
dendrites, axons and terminals) on the full-resolution scans, compute each
neuron's arbor direction with `directionality-quantification`, and report the
average direction per WHS parcel and hemisphere, for an MIA vs Sham
comparison.

Decisions taken with the user:

| Topic | Decision |
|---|---|
| Direction reference | Relative to the nearest pial surface (package target mode); 0° = arbor toward the pia, 90° tangential, 180° toward the white matter |
| Scope | Only the 68 registered MIA + Sham sections; no engineering for the rest of the archive |
| Validation | Visual review only: per-section review page, scored 1-5 |
| Segmentation approach | Soma-seeded, depth-aware arbor assignment (approach 1), with the flattened-projection watershed as a baseline behind a config switch |

## Data

- Originals: `/media/antonio/b65e2f77-6df8-48ef-b1e2-ba6ea4b4fbfb/slides_prin_pnrr2022_Golgi/groups/{MIA,MIA_veh}/<slide>.czi`, one file per slide (17-21 GB), one scene per section.
- Each scene: mosaic of ~240 camera tiles (2056 x 2464 px), 20 z-planes at 5 µm (100 µm section), 8-bit BGR, 0.347 µm/px, ~40,900 x 27-31k px. ~73 GB raw per section.
- The `slices/` TIFFs used by the registration are byte-identical to the
  `brainreg_input` exports of these scenes, ~19.95x downsampled
  (pinned registration pixel 6.759 µm/px).
- Measured: region reads via `aicspylibczi.read_mosaic` take 68 s per
  0.52 x 0.52 mm x 20 planes (~5 h per section) — too slow; see Throughput.
- At full resolution somata are 30-60 px dark blobs; single planes keep
  neighbouring arbors largely apart, while the 20-plane minimum projection
  merges them into a dense mesh (~15 % dark pixels in cortex).

## Architecture

New package `neurites/` in the repo, one module per stage. Every stage writes
its output per section and is skipped when that output exists (resumable).
Configuration: new `neurites:` section in `config_v4.yaml`. Outputs:
`v4/neurites/` (tracked in git, except large label volumes).

1. `czi_io` — maps section `sNNN` to CZI scene `NNN`, verified by matching
   the downsampled scene to the `slices/` TIFF (also fixes the scene →
   TIFF rotation/flip once per slide). Streams a scene's camera tiles
   sequentially (subblock decoding) instead of region reads.
2. `soma` — 3D detection of dark blobs 8-20 µm across, each with its
   in-focus plane; only somata inside the registered tissue mask are kept.
3. `neurite` — per-plane ridge filter + threshold → 3D neurite mask at
   0.7 µm/px (full resolution binned 2x).
4. `assign` — each neurite voxel goes to the soma it connects to by the
   shortest path through the 3D neurite mask (seeds compete), capped at a
   300 µm arbor radius → per-tile 3D neuron labels, flattened to a 2D label
   image. Baseline (config switch): geodesic watershed from soma seeds on
   the minimum projection.
5. `direction` — runs `directionality-quantification` per tile on the 2D
   labels in target mode; target = pial surface (see Angles). One row per
   neuron: soma position, vector, angle to the pia, arbor length.
6. `aggregate` — soma → registration → WHS parcel and hemisphere;
   per-parcel statistics (see Statistics); one CSV per section plus a batch
   table with group (MIA / Sham), animal and slide.
7. `review` — per-section review page in the style of `review_gui.py`:
   sample crops with neurons outlined, vectors drawn and parcel shown;
   1-5 scores appended to a scores JSON.

### Tiling

~1 mm square tiles with a 300 µm halo. A neuron belongs to the tile whose
core (halo excluded) contains its soma; neurons are never stitched across
tiles and never counted twice.

## Coordinates

Full-res pixel → `slices/` TIFF grid (scene rotation/flip from `czi_io`, scale
~1/19.95) → existing `v4/transforms/<name>_final.tfm` chain → WHS. The scale
fit re-checks the pinned 6.759 µm/px; > 1 % disagreement stops the run. A
soma's parcel is read through the registration, never from a re-derived
grid. Somata within 78 µm of a parcel boundary (`boundary_um`) are kept
and flagged low-confidence.

## Angles

The package returns, per neuron, the soma-to-arbor vector and the target
direction (gradient of the distance to the target). Relative angle = the
difference, folded to 0-180°: 0° toward the pia, 90° tangential, 180° toward
the white matter. It is computed in the image plane against the local
surface, so it needs no rotation into atlas space and is hemisphere
symmetric.

Target = brain outline from the registered tissue mask (upscaled to tile
resolution) minus straight scan/cut edges, ventricles excluded. Neurons
farther than 2 mm from any valid surface get angle NaN; they still count
toward n and arbor length.

## Statistics (per parcel x hemisphere x section)

- n neurons (somata in the parcel)
- circular mean of the 0-180° angle (axial: double the angles, average,
  halve) and coherence (resultant length, 0 random - 1 aligned)
- mean and median arbor length
- fraction of somata near a parcel boundary

Parcels with n < 10 report NaN statistics. Section rows are pooled per
animal for MIA vs Sham; group statistics stay in the user's analysis.

## Failure handling

- CZI read error: retry once, then mark the tile failed in a per-section
  manifest; > 2 % failed tiles → section flagged, not silently dropped.
- Tiles without somata are skipped; tiles with > 500 somata are flagged
  (staining artifact / debris) with QA crops.

## Environment

The package pins `numpy==2.1.3`, `scikit-image==0.24.0`, `pandas==2.2.3`
(Python ≥ 3.11), so it runs in its own `uv` environment `neurites/.venv`
(Python 3.12, + `aicspylibczi`, SimpleITK, scipy, tifffile). The
registration pipeline is untouched; data is exchanged through files only.

## Throughput

Target ≤ ~1 h per section (68 sections ≈ 3 days with 6 workers). The first
milestone benchmarks sequential subblock decoding on one scene. If the
target is out of reach, fall back to 1.4 µm/px (4x binning) after checking
on two crops that dendrites stay ≥ 2 px wide.

## Testing

TDD on synthetic data:
- two neurons crossing in different planes → two labels (depth-aware
  assignment);
- a neuron pointing at a synthetic pia → angle ≈ 0°, pointing away ≈ 180°;
- axial circular mean;
- halo rule: a soma on a tile border is counted exactly once;
- coordinates: known scene points land in the same parcel as through the
  registration, within one working pixel.

Regression: one small reference tile (`3_MIA_vetrino3_s000`, cortex) with
stored outputs.

## Milestones (user review after each)

1. CZI reader, scene ↔ section mapping, speed benchmark.
2. Soma + neurite segmentation, 5 QA crops on the review page.
3. Neuron assignment, depth-aware vs flattened baseline on the same crops.
4. Package run + pia angle on one full section.
5. Parcel aggregation, batch run, per-section review page.

## Out of scope

Group statistics; other groups of the archive (CCI, SNI, SNL, BTZ); manual
ground-truth annotation; 3D direction vectors (directions stay in the
section plane).

## Amendments (2026-10-12, found while writing the implementation plan)

These supersede the text above where they differ.

1. **Parcel lookup.** `v4/parcels/<name>_labels.tif` is already on the unshifted working grid in the TIFF's own orientation, so a soma's parcel is read by index scaling (scene → TIFF → working grid, corner-aligned like the registration's `ndimage.zoom`); the `.tfm` chain is not needed.
2. **Pixel-size check.** The "stop when the scale disagrees by > 1 %" rule is dropped: the scene-to-TIFF pixel (~6.9 µm) differs ~2.4 % from the registration's area-calibrated 6.759 µm by construction. Physical lengths come from the CZI metadata (0.347 µm/px); indices use pixel-count ratios. The value is logged at Checkpoint 1.
3. **Hemisphere.** Dropped: the sections are hemisections and the atlas labels carry no side.
4. **Statistics.** The package's relative angle is unsigned (`|angle| mod 360`, 0-180°), so the axial doubled-angle mean and resultant length do not apply. Reported per parcel: mean cos(angle) (polarity toward the pia), mean ± SD angle, share toward (< 45°) and away (> 135°), arbor length, depth, boundary fraction.
5. **Layers.** Neurons whose xy projections overlap are placed in separate 2D label images ("layers", greedy graph colouring) so the package analyses each neuron intact; a single flattened label image would overwrite one of two overlapping neurons.
6. **Pia target.** Tissue contour pixels within 200 µm of the atlas brain surface (excludes the hemisection cut edge, ventricles, tears and ventral truncation by construction), instead of "brain outline minus straight scan/cut edges". Distance is computed once per section on the working grid and sampled per tile (the pia is usually outside a 1 mm tile).
7. **Throughput.** ~1 h per section is ~3 days for 68 sections on one worker; the machine (32 cores, 503 GB) allows parallel sections if the disk keeps up (measured at Checkpoint 1).
8. **Scene ↔ TIFF mapping (found on real data at Checkpoint 1).** The registration TIFFs are the CZI scene downsampled isotropically by 20 (≈6.94 µm per TIFF pixel), top-left aligned, zero-padded to a per-slide canvas; scene *n* is section s*n*. Intensity correlation cannot match them (different projection and background polarity); sections are matched by scanned-footprint IoU at the fixed 1/20 scale (all 68: IoU ≥ 0.865, identity orientation, zero shift). `GridMap` maps scene → TIFF by content size and TIFF ↔ working grid by canvas size.

## Amendment (2026-10-13, after the first full run)

These supersede amendments 3 and 6 where they differ.

9. **Whole-brain sections, interhemispheric pia.** The sections are whole coronal brains (both hemispheres), not hemisections; the atlas labels still carry no side and fill the interhemispheric gap, so the medial wall (cingulate, prelimbic, infralimbic) had no pia and 48-69 % of those parcels' pixels were beyond `pia.max_distance_um`. The pia is now the outer pia plus the mirror-symmetry axis of the registered cortical labels (cortical extent only) plus the tissue walls of an open fissure (`pia.interhemispheric`, default on; falls back to the outer pia if no axis is found). Effect on the 68 sections: medial parcels went from mostly parallel to the same mostly orthogonal pattern as the rest of the cortex; S1 parcel means barely move (per-section mean deviation by at most about 1 degree; group means are unchanged at the reported precision), although the depth changes at the pixel level in a few sections where the midline is close. Known limits of the midline: it is a straight line (a curved axis is fitted loosely; 3_MIA_vetrino3_s002 fails the fit and keeps the outer pia, flagged in its manifest as `pia_mode: outer`), and it can be wrong when the labels are cropped at the image edge. The outer-pia-only results are kept in `v4/neurites_outer_pia/` for comparison.

10. **Curved midline (2026-10-15, after the final review).** The straight Theil-Sen midline of amendment 9 is replaced by a per-row axis (the column with the best label mirror agreement over +-2.5 mm), fitted as a line or quadratic and extended straight down beyond the data; it is accepted only if the labels mirror about it (mean agreement >= 0.6; real sections 0.75-0.95, a 4 mm-cropped section 0.2), and fissure walls need a mirror partner. 67 of 68 sections get a midline; `5_MIA_Sham_Vetrino7_s005` (anterior, no cortex along its axis) keeps the outer pia and is flagged `pia_mode: outer`. The straight-midline results are kept in `v4/neurites_straight_midline/` and the outer-pia ones in `v4/neurites_outer_pia/`.

11. **Whole archive (2026-10-17).** The scope row "only the 68 registered MIA + Sham sections" is replaced by every slide of every folder in `groups/` except SNI and SNI_sham (CZIs only, no TIFF exports; discarded by the user). The unit of replication moves from the section to the animal: `config/animals.yaml` assigns each animal a model (MIA, BTZ, SNL, CCI) and an arm (case or control), `neurites.group_stats` averages sections per animal and compares arms per model and parcel (Mann-Whitney, Benjamini-Hochberg within a model, no p-value below 3 animals per arm; CCI has one animal per arm and stays descriptive). Slides filed twice or rescanned (suffixes `-001`, `-008`, `-Scene-N-ScanRegionM`, ...) are held out through `exclude_slices` until the user confirms them. Work proceeds in waves per model (MIA and MIA_veh, then BTZ, SNL, CCI), registration first and neurites second, restartable without `--force`; `neurites/scripts/coverage_report.py` is the definition of done. Plan: `plan/2026-10-17-full-archive-coverage-plan.md`. The neurite compute budget (about 12,000 worker-hours, about 40 days at 12 workers, measured on the first 68 sections) was accepted by the user.

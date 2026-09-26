# Golgi–Cox → Waxholm Space Atlas Registration

Registers Golgi–Cox–stained rat brain coronal ROI slices onto the Waxholm Space
(WHS) Sprague–Dawley rat atlas v4 and warps the 222-region label map onto each
histology slice, producing automatic per-parcel measurements (area, % of
tissue) plus QA montages and machine-readable acceptance reports.

Pipeline versions are kept for reference:

| File | Role |
|---|---|
| `pipeline.py` | v1 monolith (atlas prep, masking, AP match + affine + B-spline); shared utilities |
| `pipeline_v2.py` | v2 bug-fix rewrite of Phases 3–4 (10 µm working res, 6-DOF affine) |
| `pipeline_v3.py` | v3 pseudo-Nissl + ANTs SyN approach |
| **`pipeline_v4.py`** | **current pipeline** — priors + bounded optimization + acceptance gates |
| `config_v4.yaml` | single tuning surface for v4 |
| `explore_atlas.py` | atlas/label exploration helpers |
| `graphify.html` | D3 interactive code graph (open in a browser) |

## Why v4

QA of v1–v3 showed alignment was not trustworthy: post-affine NMI often
*dropped* below the AP-match score, fitted affines were physically implausible
(136–178° rotations, up to 2.4× anisotropic scale), AP estimates disagreed
between v2 and v3 by >1 mm, and SyN ran against the full 512×512 atlas slice
where the ROI occupies ~2% of the field.

v4 addresses each failure mode structurally rather than by re-tuning:

1. **Orientation is a config constant, not a degree of freedom.** A fixed
   90°×k canonical orientation (resolved once per batch by NMI, mode across
   slices) removes the 180°/mirror ambiguity class that produced the wild
   rotations in v2/v3.
2. **AP position comes from the section-order prior** (`ap_prior_mm` =
   start − 0.1 mm × slice index) and the optimizer may only refine it within
   ±0.25 mm. This made AP estimates monotonic and physically consistent,
   which no previous version achieved.
3. **Every stage is a bounded search with acceptance gates.** Transforms are
   rejected unless they improve NMI, and the *best-so-far* transform wins.
   Implausible results are flagged, never silently saved — the exact opposite
   of the v2 failure mode.
4. **Jacobi determinant and coefficient clamping** guard the elastic stage
   against folding and runaway deformation.

## Install

```bash
conda env create -f environment.yml
conda activate golgi-reg
```

(Equivalent to the tested env: Python 3.13, SimpleITK 2.5.2, nibabel 5.3,
numpy 2.2, scipy 1.15, scikit-image 0.25, tifffile, PyYAML, pandas,
matplotlib, ANTsPy 0.6.1 — ANTsPy is only used by the legacy v3 pipeline.)

## Usage

```bash
# full batch (all slices in config) — ~65 s per slice
python pipeline_v4.py all

# a single slice
python pipeline_v4.py all --slice s002

# verify transform conventions numerically (15 geometric probes)
python pipeline_v4.py selftest
```

Run v1–v3 similarly (`python pipeline.py`, `python pipeline_v2.py`,
`python pipeline_v3.py`); they remain untouched for comparison.

### Expected v4 output (6-slice batch, `v4/`)

```
slice   k  AP(mm)   st1    st2    st3   final  stage     npar  lowconf%
 s000   3   2.534  0.123  0.137  0.126  0.120  affine      5     22.3
 s001   3   2.356  0.127  0.122  0.112  0.105  rigid       3     12.2
 s002   3   2.412  0.116  0.115  0.122  0.107  elastic     5     13.2
 s003   3   2.352  0.114  0.106  0.098  0.097  rigid       4     15.8
 s004   3   2.017  0.106  0.114  0.103  0.100  affine      3     15.1
 s005   3   1.839  0.107  0.117  0.115  0.114  affine      8     20.0
```

AP estimates are monotonic (2.534 → 1.839 mm) with deviations from the prior
≤ 0.16 mm (cap: 0.25 mm). NMI values are inherently low for Golgi–Cox vs MRI
(2.4–8 Mpx sparse-neuron histology vs 39 µm MRI) but are stable stage to stage
instead of regressing as in v2/v3.

## Outputs (`v4/`)

| Path | Content |
|---|---|
| `v4/parcels/*_labels.tif` | warped WHS labels (uint32) in the histology frame |
| `v4/parcels/*_boundary_um.tif` | single-pixel parcel boundary overlay for Figure QA |
| `v4/parcels/*_parcels.csv` | `label_id, name, pixels, pct_of_tissue, minor` |
| `v4/reports/*_report.json` | per-slice stage parameters, NMI, gates, parcels |
| `v4/qa/*_montage.png` | atlas→histology overlay before/after each stage |
| `v4/transforms/*` | per-stage transform JSONs |
| `v4/batch_summary_v4.json` | per-slice rollup + runtime config |

## Reading the report / gate semantics

- `gates.ap` — refined AP within `ap_refine_cap_mm` of the section-order prior.
- `gates.stage1/2/3` — whether each stage improved NMI enough to be kept.
  A rejected stage means the previous stage's transform is used onward
  (`final_stage` records which transform produced the saved outputs).
- `stage3.jac_min/jac_max` — Jacobian determinant range of the elastic warp
  (1.0 ± `jac_threshold` required; folds are impossible by construction).
- `parcel_low_conf_pct` — % of parcel pixels whose neighborhood label
  confidence is below threshold (label uncertainty near boundaries, inherent
  to the modality gap).
- `final_nmi` is computed on a consistent gradient-magnitude score with a
  fixed mask; it is deliberately conservative and may be lower than the
  per-stage scores.

## Data layout expected by the pipeline

```
slices/                  # 6 Golgi-Cox TIFFs (2050x1566)
atlas/                   # WHS SD rat atlas v4 NIfTIs (T2*, labels, brain mask)
masks/                   # per-slice tissue masks (4-layer masking, pipeline.py)
config_v4.yaml           # all knobs: orientation, priors, bounds, gates
```

`atlas/.cache/` holds uncompressed, memory-mapped copies of the three
volumes (~2.6 GB, same values as the NIfTIs). The first run writes them;
later runs of `pipeline_v4.py`, `make_overlay.py` and `extract_s1.py`
skip the gzip decode. They are rebuilt when a NIfTI changes and are safe
to delete.

## Pixel-size calibration (important)

The scan TIFFs carry **no resolution metadata**. The nominal 1.6141 um/px
was measured to be ~3.9x too small, which silently shrank the histology
FOV to a 2.5 x 3.3 mm sliver and made the pipeline register it onto a
correspondingly magnified atlas patch (the "magnified atlas" failure
mode). v4 therefore MEASURES the pixel size at runtime by area
conservation (`pixel_calibration.json`):

    n_histology_pixels * p_um^2 = n_atlas_brainmask_pixels * atlas_px^2

Sections clipped by the camera FOV are excluded from the estimate, a
sanity window guards against pathological masks, and the fine working
grid is capped at `pixel_calibration.max_working_px` (config) with a
~450 px coarse level for the Stage 0/1 searches. On this dataset:
**6.28 um/px**, working grid 900 x 688 at 14.3 um/px.

`make_overlay.py --relabel` refreshes the Stage-4 parcel outputs
(labels TIF, CSV, report fields) from the saved transforms without
re-running registration - useful after any geometry-code fix.

Note: `pipeline.py`'s `LABELS_PATH` points at `WHS_SD_rat_atlas_v4.01.nii.gz`
while this repo ships `WHS_SD_rat_atlas_v4.nii.gz` — v4 resolves the filename
at runtime and is unaffected.

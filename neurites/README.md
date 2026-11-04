# neurites: neurite directionality per atlas parcel

For every registered Golgi-Cox section, this package segments individual neurons on the
full-resolution CZI scan (somata in 3D, neurites per plane), measures how each neuron's
arbor is oriented relative to the pial surface, and reports per-parcel statistics using
the WHS parcel labels from the registration (`v4/parcels/<name>_labels.tif`).
It has its own `uv` environment and shares data with the registration only through files.

## Environment

    cd neurites && uv sync          # Python 3.12, directionality-quantification==0.5.1

## Run order

    uv run python scripts/map_scenes.py                       # once: CZI scene <-> section (v4/neurites/scene_map.json)
    uv run python -m neurites.run_section --section NAME      # one section (resumable per tile; --force, --tile IY IX)
    uv run python -m neurites.batch --workers 4               # all sections (resumable; --only NAME ...; --force)
    uv run python scripts/render_review.py --all              # review PNGs (needs the QA bundles from run_section)
    python3 ../review_gui.py --kind neurites --no-browser     # 1-5 scoring page -> reviews/neurite_scores.json
    uv run python scripts/plot_orientation.py --section NAME [--crop Y0 X0 SIZE]   # explanatory figures
    uv run pytest

One section is ~120 tiles of 1 mm (+300 um halo) and takes roughly 9 h single-process;
`batch` parallelises over sections, `run_section` over nothing, so run several processes.

## Outputs (`v4/neurites/`)

| file | content |
|---|---|
| `scene_map.json` | per section: CZI file, scene, grid mapping, `iou` (scene/TIFF footprint match) |
| `<name>_neurons.csv` | one row per neuron (below) |
| `<name>_parcels.csv` | one row per parcel (below), with `parcel_name` |
| `parcel_stats_all.csv` | all sections concatenated, plus `section, series, animal, group` |
| `<name>/manifest.json` | `status` (complete / partial / failed), `n_tiles`, `n_neurons`, `failed_tiles`, `flags`, `seconds` |
| `<name>/tiles/`, `<name>/qa/` | per-tile CSVs and QA bundles (not committed) |
| `review/<name>.png`, `qa_orientation/` | review and explanatory figures |

`neurons.csv` columns: `section, tile_iy, tile_ix, soma_id, scene_y, scene_x` (full-resolution
scene pixels), `z_plane, soma_radius_um, parcel_id, boundary_um, near_boundary`
(closer than `stats.boundary_um` to a parcel boundary), `depth_um` (distance to the pia),
`area_px, layer, centre_offset_um` (soma to arbor centre) and the two direction estimators.

## Direction conventions (two estimators, both relative to the local pia)

The pia direction is the gradient of the distance map to the pial surface at the soma, so it
follows the local curvature of the cortex. The pial surface is the tissue contour within
`pia.atlas_tolerance_um` of the atlas brain surface (cut edges, tears and ventricles drop out),
plus the interhemispheric surface (`pia.interhemispheric`, default on). Sections are whole
coronal brains and the atlas labels carry no side, so the medial wall is not an atlas edge: the
midline is the axis the registered labels mirror about, per row the column with the best
left-right label agreement over +-2.5 mm, fitted as a straight line or a quadratic (whichever
fits clearly better) and drawn through the cortex only. It is accepted only if the labels mirror
about it over the whole window (cropped or asymmetric labels are rejected). Where the fissure
is open, the tissue walls next to it that have a mirror partner across the midline are added
(tears and cut edges have none). If no axis is found the outer pia is used alone and the manifest
says so (`pia_mode: outer`). Each manifest also stores a fingerprint of the settings and the pia
algorithm version; a resumed batch redoes sections made with another one.
Angles are blanked (NaN) for neurons farther than `pia.max_distance_um` (2000 um) from the pia.

1. **Local orientation (main readout).** `orient_dev_deg` is the axial deviation (0-90 deg)
   of the principal axis of the neuron's own skeleton within `stats.orient_radius_um`
   (100 um) of the soma from the pia normal: **0 = orthogonal to the cortical surface,
   90 = parallel**; toward and away from the pia count as the same axis.
   `orient_coherence` (0 isotropic, 1 one direction), `orient_n_px` (skeleton pixels used),
   `orient_axis_deg` (axis angle atan2(dc, dr) in tile pixels, (dr, dc) = (cos, sin)).
2. **Package vector.** `directionality-quantification` gives the mean skeleton vector from the
   soma: `rel_angle_deg` (0-180: 0 toward the pia, 90 tangential, 180 toward the white
   matter), `abs_angle_deg`, `length_um`, `has_vector`. It averages whole overlapping arbors
   and comes out close to uniform in dense neuropil; kept for comparison.

`parcels.csv` columns: `n_neurons, n_angle, mean_angle_deg, sd_angle_deg, mean_cos`
(polarity: +1 all toward the pia, -1 all away, 0 tangential or random), `frac_toward`
(< 45), `frac_away` (> 135), `mean/median_length_um, mean_depth_um, frac_near_boundary`, and for
the local orientation `n_orient, mean/median_orient_dev_deg, frac_orthogonal` (< 30 deg),
`frac_parallel` (> 60 deg), `mean_orient_coherence`. A statistic is NaN when its count is below
`stats.min_neurons`. Under uniform random axes `frac_orthogonal` is 0.33 and `frac_parallel` 0.33.

## Running the whole archive

The first batch was 68 MIA/Sham sections; the plan in `plan/2026-10-17-full-archive-coverage-plan.md`
extends it to every slide under `groups/` except SNI and SNI_sham. Tools, in the order a wave uses them:

```bash
uv run python scripts/inventory.py        # slides, TIFF counts, role conflicts -> analysis-output/inventory/
uv run python scripts/stage_slices.py --models BTZ    # copy brainreg_input TIFFs into slices/<arm folder>/
# repo root: slice_detection.py <stems>, estimate_series_ap.py, pipeline_v4.py all, make_overlay.py
uv run python scripts/map_scenes.py       # CZI scene <-> section
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run python -m neurites.batch --workers 12
uv run python scripts/compare_arms.py     # animal-level case vs control -> v4/neurites/arm_comparison.csv
uv run python scripts/coverage_report.py  # exit 0 only when every in-scope slide is complete
```

`config/animals.yaml` assigns each animal a model and an arm (it overrides the file names);
`exclude_slices` and `exclude_groups` in `config_v4.yaml` hold out duplicate scans and out-of-scope folders.
Statistics use the animal as the unit; arms with fewer than 3 animals get no p-value.

## Flags and what to do

- `low scene match iou=...` in the manifest: the CZI scene to section mapping is doubtful; check `scene_map.json` and `review/`.
- `partial` / `failed`, `failed_tiles`, ">2% of tiles failed": rerun the same command; finished tiles are reused.
- more than `tile.max_somata` (500) somata in a tile: logged as a warning; check the review image for over-detection.

## Known limits

- Direction is measured in the section plane (2D), on a 100 um thick section.
- Golgi-Cox stains glia as well as neurons; they are not distinguished.
- Neurons whose soma is not in the section are missed; arbors are truncated at the section faces.
- Parcels that are not isocortex (white matter, deep nuclei) have no pia-related orientation; interpret `frac_orthogonal` only in cortical parcels.

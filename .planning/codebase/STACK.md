# Technology Stack

**Analysis Date:** 2026-09-22

## Languages

**Primary:**
- Python 3.13 - all executable pipeline, image-processing, registration, QA, and atlas-exploration scripts in `pipeline.py`, `pipeline_v2.py`, `pipeline_v3.py`, `pipeline_v4.py`, `slice_detection.py`, `make_overlay.py`, `extract_s1.py`, `probe_ap_scan.py`, `render_rim_qa.py`, and `explore_atlas.py`.

**Secondary:**
- YAML - runtime tuning in `config_v4.yaml` and Conda dependency declaration in `environment.yml`.
- JSON - generated calibration, transform, report, parcel, and batch-summary artifacts under `transforms/`, `transforms_v2/`, `transforms_v3/`, `v4/`, `masks/`, and `masks_v2/`.
- HTML/JavaScript - static D3 code graph in `graphify.html` and generated graph views under `graphify-out/`.

## Runtime

**Environment:**
- Conda environment `golgi-reg`, defined by `environment.yml`.
- Python `3.13` is pinned in `environment.yml`.
- The scripts run as local batch processes and use `matplotlib.use("Agg")` in `pipeline_v4.py` and related scripts for headless rendering.

**Package Manager:**
- Conda with the `conda-forge` channel, plus pip for the `antspyx` package.
- Lockfile: missing. `environment.yml` is the reproducible dependency specification; there is no `conda-lock` or pip requirements lockfile.

## Frameworks

**Core:**
- NumPy `2.2` - numerical arrays, image features, geometry, and metrics.
- SciPy `1.15` - filtering, morphology, interpolation, and numerical operations.
- scikit-image `0.25` - morphology and region measurement in `slice_detection.py`.
- SimpleITK `2.5.2` - 2-D affine and B-spline registration, resampling, displacement fields, transforms, and Jacobian checks in `pipeline.py`, `pipeline_v2.py`, and `pipeline_v4.py`.
- nibabel `5.3` - NIfTI atlas/brain-mask/label loading and affine/orientation handling.
- tifffile `2025.9` - histology TIFF, mask, atlas-slice, label, and intermediate feature I/O.

**Testing:**
- No external test framework is declared. `pipeline_v4.py selftest` and `make_overlay.py --selftest` provide executable geometric/integration checks.

**Build/Dev:**
- Conda environment creation: `conda env create -f environment.yml`.
- Matplotlib `3.10` - QA montages, overlays, diagnostic plots, and atlas exploration.
- PyYAML `6.0` - loading `config_v4.yaml`.
- tqdm - progress reporting in the legacy pipelines.
- OpenCV (`cv2`) - contour and image operations in `slice_detection.py` and `render_rim_qa.py`.
- pandas `2.3` is installed for analysis workflows, although the main parcel writer in `pipeline_v4.py` emits CSV using Python's `csv` module.

## Key Dependencies

**Critical:**
- `SimpleITK==2.5.2` - current v4 registration implementation and all transform/resampling operations.
- `numpy==2.2`, `scipy==1.15`, `scikit-image==0.25` - core image processing and optimization support.
- `nibabel==5.3` - reads the WHS atlas NIfTI volumes in `atlas/`.
- `tifffile==2025.9` - reads the six source slices in `slices/` and writes derived TIFF products.
- `pyyaml==6.0` - runtime configuration parsing in `pipeline_v4.py` and `make_overlay.py`.

**Infrastructure:**
- `antspyx==0.6.1` - legacy v3 ANTs/SyN path in `pipeline_v3.py`; it is not used by the current v4 command.
- `matplotlib==3.10` - non-interactive QA image generation and interactive atlas inspection in `explore_atlas.py`.
- `opencv-python`/`cv2` - segmentation contour processing; the package is imported but its exact version is not pinned in `environment.yml`.

## Configuration

**Environment:**
- Create and activate `golgi-reg` using `environment.yml`; scripts assume execution from the repository or resolve paths relative to `PROJECT_ROOT` (`pipeline.py`).
- `config_v4.yaml` is the single tuning surface for pixel calibration, mask source, orientation, AP prior, rigid/affine/elastic bounds, parcel confidence, and QA.
- No `.env` file or environment-variable-based service configuration is present.

**Build:**
- There is no compilation or application build step.
- Current batch command: `python pipeline_v4.py all`.
- Single-slice command: `python pipeline_v4.py all --slice s002`.
- Transform convention check: `python pipeline_v4.py selftest`.
- Legacy comparisons: `python pipeline.py`, `python pipeline_v2.py`, and `python pipeline_v3.py`.
- Post-registration overlay/relabel command: `python make_overlay.py --relabel` (optionally with `--slice s002`).
- Tissue-mask generation: `python slice_detection.py`; atlas inspection: `python explore_atlas.py`.

## Platform Requirements

**Development:**
- Local filesystem with enough space for large TIFF/NIfTI atlas volumes and generated intermediate images.
- Conda capable of installing Python 3.13 and the listed `conda-forge` packages.
- A headless-compatible Matplotlib backend is sufficient for batch execution; `explore_atlas.py` is the interactive exception.

**Production:**
- Not detected. The repository is a local scientific batch workflow rather than a deployed service. Inputs are expected under `slices/` and `atlas/`; outputs are written under `atlas_slices/`, `masks/`, `transforms*`, and `v4/`.

---

*Stack analysis: 2026-09-22*

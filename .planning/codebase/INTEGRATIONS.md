# External Integrations

**Analysis Date:** 2026-09-22

## APIs & External Services

**Atlas distribution:**
- NITRC WHS Sprague-Dawley atlas - upstream source for the Waxholm Space rat atlas referenced by `pipeline.py` and project planning documents.
  - SDK/Client: None. The code only checks local files; it does not make HTTP requests.
  - Auth: NITRC manual download/login may be required for the label volume, as noted in `pipeline.py`; no credentials or tokens are configured.
  - Reference URL: `https://www.nitrc.org/projects/whs-sd-atlas` and the manual-download URL printed by `pipeline.py`.
- No runtime REST, GraphQL, cloud SDK, telemetry, webhook, or remote job API integration is detected in the Python sources.

## Data Storage

**Databases:**
- None. There is no SQL, NoSQL, ORM, or database client. Metadata and results are file-based JSON/CSV.

**File Storage:**
- Local filesystem only.
- Source histology TIFFs are read from `slices/`.
- WHS atlas NIfTI volumes and the label description are read from `atlas/`: `WHS_SD_rat_T2star_v1.01.nii.gz`, `WHS_SD_rat_brainmask_v1.01.nii.gz`, `WHS_SD_rat_atlas_v4.nii.gz`, and `WHS_SD_rat_atlas_v4.label`.
- `pipeline.py` also supports the legacy label filename `WHS_SD_rat_atlas_v4.01.nii.gz` in its constant, while `pipeline_v4.py` uses the shipped `WHS_SD_rat_atlas_v4.nii.gz`.
- Derived atlas slices/features are written to `atlas_slices/` and `atlas_slices_full/`; tissue masks to `masks/` or `masks_v2/`; transform artifacts to `transforms/`, `transforms_v2/`, and `transforms_v3/`.
- Current v4 outputs are grouped under `v4/parcels/`, `v4/reports/`, `v4/qa/`, and `v4/transforms/`, with run-level metadata in `v4/pixel_calibration.json`, `v4/orientation_choice.json`, and `v4/batch_summary_v4.json`.
- `WHS_SD_rat_atlas_v4_pack.zip` is a local atlas package/archive; it is not accessed as a remote storage service.

**Caching:**
- None. `pipeline_v4.py` caches only the parsed YAML configuration in the process (`_CONFIG_CACHE`); generated files are persistent local intermediates, not a shared cache.

## Authentication & Identity

**Auth Provider:**
- None in the application.
  - Implementation: local filesystem access with no user identity, session, API key, OAuth, or service-account handling.
  - Upstream atlas access can require a human NITRC account for manual download, but credentials are deliberately not stored or read by this repository.

## Monitoring & Observability

**Error Tracking:**
- None detected. Errors use Python exceptions, return codes, and printed warnings.

**Logs:**
- Standard output from the command-line scripts reports stage progress, NMI scores, gate decisions, AP positions, and output paths.
- Structured diagnostics are written as JSON, especially per-slice reports under `v4/reports/`, run summaries under `v4/batch_summary_v4.json`, and calibration/orientation files under `v4/`.
- QA visualization is written as PNG under `v4/qa/`; no centralized log collector is used.

## CI/CD & Deployment

**Hosting:**
- None detected. The workflow runs locally from the repository root.

**CI Pipeline:**
- None detected. There is no CI configuration, container definition, task runner, or deployment manifest.

## Environment Configuration

**Required env vars:**
- None detected. Paths are derived from `PROJECT_ROOT = Path(__file__).resolve().parent` in `pipeline.py`.
- Required local inputs are the atlas files under `atlas/`, source TIFFs under `slices/`, and the selected masks under `masks_v2/` (with v1 fallback behavior described in `config_v4.yaml`).

**Secrets location:**
- None. `.env` files are not present in the repository inventory, and no secret-bearing configuration is consumed by the scripts.

## Webhooks & Callbacks

**Incoming:**
- None. The project exposes no server or callback endpoint.

**Outgoing:**
- None at runtime. The only external boundary is the manually documented NITRC download; source code performs no outgoing network call.

## Integration Boundaries

- `pipeline.py` is the shared I/O boundary: it loads NIfTI volumes through nibabel, TIFFs through tifffile, and establishes repository-relative paths and atlas geometry.
- `pipeline_v4.py` is the current orchestration boundary: it combines local histology/masks with local atlas volumes, applies SimpleITK transforms, and writes local parcel/report/QA artifacts.
- `pipeline_v3.py` is the only legacy path importing `ants` (`antspyx`) for ANTs-based registration; changing the current v4 dependency set does not remove that historical executable path.
- `make_overlay.py` consumes saved local transforms and reports to regenerate overlays or parcel labels without contacting an external service.

---

*Integration audit: 2026-09-22*

# Codebase Concerns

**Analysis Date:** 2026-09-22

## Executive Summary

The current v4 pipeline has several useful safety controls: stage acceptance gates, affine plausibility checks, a Jacobian check, transform-convention self-tests, `yaml.safe_load`, and no network or subprocess execution in the reviewed Python code. The main operational risk is not an obvious security exploit; it is scientific reproducibility and silent validity drift. Large ignored inputs/outputs, nondeterministic registration sampling, stale versioned pipelines, and limited automated validation make it difficult to reproduce or detect a wrong-but-successful parcel result.

## Tech Debt

**Multiple generations of the pipeline remain active:**
- Issue: `pipeline.py`, `pipeline_v2.py`, `pipeline_v3.py`, and `pipeline_v4.py` contain overlapping implementations and duplicate concepts. The v4 pipeline still imports core loading and scoring helpers from `pipeline.py` and image-feature helpers from `pipeline_v2.py`.
- Files: `pipeline.py`, `pipeline_v2.py`, `pipeline_v3.py`, `pipeline_v4.py`, `README.md`
- Impact: A change to a shared helper can alter the current pipeline through an old module; documentation and bug analyses can describe behavior that is no longer the executed path. New contributors must determine which constants and functions are authoritative.
- Fix approach: Keep v4-specific shared code in a small package/module, mark v1–v3 explicitly as archival, and add an executable version/entry-point matrix. Remove or isolate legacy imports after parity checks.

**Documentation and configuration describe inconsistent runs:**
- Issue: The v4 module docstring says `s000 = +2.5 mm` and a ±0.2 mm cap, while `config_v4.yaml` uses `first_slice_ap_mm: -1.4` and `ap_refinement_search_mm: 0.45`. `README.md` also presents positive AP sample outputs and older expected values.
- Files: `pipeline_v4.py`, `config_v4.yaml`, `README.md`, `BUGS_AND_FIXES.md`
- Impact: A user can believe a successful result used a different AP prior or acceptance range than it actually did. This undermines scientific interpretation and makes QA comparisons ambiguous.
- Fix approach: Generate documented parameter tables from the active config, remove stale numeric examples, and record a config hash plus code revision in every report.

**Hard-coded dataset dimensions limit reuse:**
- Issue: `_effective_working_px_um()` uses `(1566, 2050)` rather than the actual image shape, while the pipeline assumes a fixed naming/layout convention and an exact configured reference slice.
- Files: `pipeline_v4.py`, `pipeline.py`, `config_v4.yaml`
- Impact: A different scan size can receive an incorrect working resolution; a missing or renamed reference slice fails with `StopIteration` rather than a useful validation error.
- Fix approach: Derive dimensions from loaded data, validate all required assets and reference names before processing, and fail with an actionable diagnostic.

## Known Bugs / Correctness Risks

**Area-based pixel calibration uses one atlas mask slice for every histology slice:**
- Symptoms: `calibrate_pixel_size()` computes `n_atlas` once at `first_slice_ap_mm`, then uses that count for every section's area estimate. The individual section AP positions are refined only later.
- Files: `pipeline_v4.py` (`calibrate_pixel_size`, `main`)
- Trigger: Sections span multiple AP levels with materially different brain-mask cross-sectional areas.
- Impact: The calibrated microns-per-pixel can be biased, affecting all working-grid geometry, scale anchoring, parcel areas, and displacement limits. The median across slices reduces outliers but does not remove a systematic AP mismatch.
- Fix approach: Estimate atlas brain-mask area at each slice's prior/refined AP, or calibrate against a registered/section-specific area model; report sensitivity and excluded slices.

**Elastic registration is accepted when it does not degrade NMI:**
- Issue: `config_v4.yaml` sets `elastic.min_improvement_frac: 0.0`; the caller accepts `s3_q["nmi"] >= nmi_current` subject to the Jacobian gate.
- Files: `config_v4.yaml`, `pipeline_v4.py` (`register_slice`, `stage3_elastic`)
- Impact: A numerically equal or trivially better metric can introduce a deformation that is not anatomically justified. The Jacobian lower bound prevents folding but does not prove correspondence.
- Fix approach: Require a meaningful improvement or retain the simpler transform unless an independent shape/landmark QA metric also improves. Record the pre/post metric delta and confidence interval.

**Registration quality is based on a very weak cross-modal proxy without a ground-truth check:**
- Issue: v4 uses smoothed gradient magnitude plus NMI for AP selection and transform gates. Reports include NMI and parcel boundary confidence, but no manual landmarks, known transform fixtures, or anatomical landmark error.
- Files: `pipeline_v4.py`, `README.md`, `extract_s1.py`
- Impact: A gradient/NMI maximum can be a texture or mask artifact while still passing every current gate. Parcel measurements can therefore look complete while being spatially wrong.
- Fix approach: Add a small reviewed landmark set or structure-boundary benchmark, and make a minimum anatomical QA criterion part of batch acceptance.

## Security Considerations

**Large ignored datasets and generated outputs are outside version control:**
- Risk: Required atlas/input data and results can be absent on another checkout, silently replaced, or regenerated from an untracked local state. The repository contains approximately 9G in `atlas/` and a large ignored atlas archive.
- Files: `.gitignore`, `atlas/`, `WHS_SD_rat_atlas_v4_pack.zip`, `v4/`, `masks/`, `masks_v2/`
- Current mitigation: The pipeline checks some required paths with `FileNotFoundError`; generated data is intentionally excluded by `.gitignore`.
- Recommendations: Document exact asset versions/checksums and acquisition instructions, verify checksums before processing, and preserve immutable run manifests. Do not commit credentials or unpacked secrets.

**Dependency environment is not lockfile-reproducible:**
- Risk: `environment.yml` pins broad major/minor versions but has no lockfile or package hashes; the pip dependency is separately pinned as `antspyx==0.6.1`.
- Files: `environment.yml`
- Impact: Solver/build changes can produce different numerical behavior or an unavailable Python 3.13/ANTs combination.
- Recommendations: Export a tested lock/explicit-spec file, record platform and package versions in reports, and run a clean-environment smoke test in CI.

## Performance Bottlenecks

**Full atlas volumes are materialized as float64 arrays:**
- Problem: `load_atlas_volume()` calls `nibabel.get_fdata()` without a dtype, and `main()` loads T2*, labels, and the brain mask together.
- Files: `pipeline.py` (`load_atlas_volume`, `load_brainmask`), `pipeline_v4.py` (`main`)
- Cause: Full-volume float64 materialization plus working arrays and registration fields creates multi-gigabyte resident memory; the repository's `atlas/` directory is approximately 9G.
- Impact: Batch execution is hardware-sensitive and may swap or fail before a slice is processed.
- Improvement path: Use memory-mapped/proxy reads, `dtype=np.float32` where adequate, load only required planes/crops, and explicitly release per-slice intermediates.

**Grid-search cost scales multiplicatively with image size and parameter grids:**
- Problem: `rigid_grid_search()` loops over rotations, scales, translations in both axes and repeatedly calls `ndimage.affine_transform`; Stage 0 repeats this for four orientations and an AP grid.
- Files: `pipeline_v4.py` (`stage0_orientation`, `rigid_grid_search`, `register_slice`)
- Impact: Runtime and memory pressure grow quickly when scan dimensions or AP bounds increase. There is no cache of repeated atlas feature crops or a progress checkpoint within a slice.
- Improvement path: Cache fixed AP/orientation features, use a coarse-to-fine optimizer with bounded candidate counts, and persist resumable per-stage state.

## Fragile Areas

**Transform composition and inverse mapping are high-risk geometry code:**
- Files: `pipeline_v4.py` (`_compose_sampling`, `invert_point_map_numeric`, `stage4_parcels`), `make_overlay.py` (`composite_inverse`)
- Why fragile: SimpleITK image-resampling and point-map composite order intentionally differ; elastic inversion uses fixed-point/Newton sampling and nearest extrapolation at the domain rim.
- Safe modification: Run `python pipeline_v4.py selftest`, `python make_overlay.py --selftest`, and compare label overlays plus round-trip errors on representative affine-only and elastic transforms.
- Test coverage: The self-test covers synthetic conventions, but no repository test suite exercises saved transforms or real atlas/histology outputs.

**Mask and calibration heuristics are tightly coupled to this dataset:**
- Files: `slice_detection.py`, `pipeline_v4.py`, `config_v4.yaml`
- Why fragile: Histogram valleys, hard-coded thresholds, component fractions, morphology radii, ellipse completion, and the fallback from `masks_v2/` to `masks/` all affect area calibration and registration masks.
- Safe modification: Save threshold/component diagnostics for every slice, require review of mask overlays, and keep a fixed set of mask fixtures before changing `slice_detection.py`.
- Test coverage: No automated tests assert mask topology, clipped-side decisions, or calibration error on known fixtures.

**Single-slice reruns can produce a mixed batch summary:**
- Issue: `main()` merges a new report into any existing `v4/batch_summary_v4.json` and retains rows for slices not processed in the current invocation.
- Files: `pipeline_v4.py` (`main`)
- Impact: A summary can combine outputs made with different source data, configuration, code, or calibration state without marking that fact. It is easy to treat the file as one coherent batch.
- Fix approach: Store run IDs/manifests and invalidate or version summaries when inputs/config/code differ; make merge behavior explicit in the CLI.

## Scaling Limits

**The workflow is designed around a small fixed batch and local filesystem:**
- Current capacity: `README.md` documents a six-slice batch and `config_v4.yaml` uses a 900-pixel working-grid cap.
- Limit: Full-volume loading, repeated grid searches, per-slice PNG montages, TIFF intermediates, and unbounded retained outputs become expensive as slice count or resolution rises.
- Scaling path: Process sections independently after a shared immutable calibration stage, use a job queue/checkpoint manifest, and provide a no-montage/low-memory mode.

## Missing Critical Features

**No provenance manifest or input integrity record:**
- Problem: Reports record parameters and stage results but do not record hashes for atlas files, masks, histology TIFFs, config, or source revision.
- Files: `pipeline_v4.py` (`write_report`, `main`), `v4/`
- Blocks: Reliable comparison of two registration batches and audit of which ignored data produced a parcel CSV.

**No automated batch acceptance command:**
- Problem: `selftest` validates synthetic transform conventions only; it does not run mask detection, calibration, registration, parcel extraction, or report consistency checks.
- Files: `pipeline_v4.py` (`selftest`), `slice_detection.py`, `make_overlay.py`
- Blocks: CI/regression detection for numerical changes and repeatable validation after dependency upgrades.

## Test Coverage Gaps

**Real-data registration and artifact handling:**
- What's not tested: AP matching, calibration bias, mask fallback, stage rejection, Jacobian/clamp behavior, label nearest-neighbor resampling, and report/CSV consistency.
- Files: `pipeline_v4.py`, `slice_detection.py`, `make_overlay.py`, `extract_s1.py`
- Risk: A plausible-looking result can change materially without a failing test.
- Priority: High. Add synthetic fixtures with known transforms and a small checked-in/externally fetched fixture dataset with expected metrics and parcel IDs.

**Repository test infrastructure:**
- What's not tested: No `tests/` directory, test runner configuration, or test command is present. `python -m py_compile *.py` and the v4 self-test pass in the inspected checkout, but those are not regression tests.
- Files: repository root, `pipeline_v4.py`
- Risk: Refactors and dependency changes have no automated behavioral safety net.
- Priority: High.

## Operational Risks

**Untracked working-tree utilities are part of the apparent workflow:**
- Observed fact: `git status --short` reports `probe_ap_scan.py`, `semantic_extract.py`, and `graphify-out/` as untracked, while `config_v4.yaml` comments and documentation reference some of these artifacts.
- Files: `probe_ap_scan.py`, `semantic_extract.py`, `graphify-out/`, `config_v4.yaml`
- Impact: A clean checkout may not contain analysis tools or generated evidence used to tune/document v4; results are not fully reconstructable from tracked files.
- Fix approach: Decide which utilities are source, generated evidence, or local experiments; track reviewed source and manifests, and exclude only reproducible generated artifacts.

---

*Concerns audit: 2026-09-22*

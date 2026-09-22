# Golgi-Cox / WHS_SD Slice Co-registration

## What This Is

This project develops an automatic, unsupervised method to co-register rat brain coronal sections stained with Golgi-Cox against virtual coronal slices from the WHS_SD rat brain atlas. It is intended for neuroscientists who need a trustworthy visual assessment of registration quality and downstream atlas parcel correspondence, with both reproducible batch processing and review-oriented outputs.

The existing repository is a script-oriented scientific image-processing pipeline. Its current v4 path already performs staged calibration, orientation, rigid/affine/elastic registration, parcel projection, reports, and QA artifacts; this project formalizes and improves that capability into a dependable method.

## Core Value

Produce anatomically credible slice-to-atlas registrations that neuroscientists can inspect and trust without manual landmark placement.

## Requirements

### Validated

- ✓ TIFF histology slice loading and preprocessing — existing pipeline
- ✓ WHS atlas NIfTI volume, mask, label, and metadata loading — existing pipeline
- ✓ Staged rigid, affine, and elastic registration with fallback behavior — existing v4 pipeline
- ✓ Per-slice transforms, reports, parcel outputs, overlays, and batch summaries — existing v4 pipeline
- ✓ Headless QA montage and overlay generation — existing pipeline

### Active

- [ ] Define and implement a reliable end-to-end unsupervised registration workflow for TIFF Golgi-Cox slices and WHS_SD virtual coronal slices.
- [ ] Establish automatic preprocessing, tissue masking, orientation, scale, and AP-position handling that works across the available rat brain sections without manual landmarks.
- [ ] Produce quantitative registration-quality measures and diagnostics that complement visual inspection.
- [ ] Provide clear visual review artifacts for neuroscientists, including overlays, atlas boundaries/labels, and failure or low-confidence indicators.
- [ ] Preserve reproducible batch execution and support processing or reprocessing an individual slice.
- [ ] Validate registration behavior on representative slices and document known failure modes, assumptions, and acceptance criteria.
- [ ] Keep atlas parcel projection and derived measurements geometrically consistent with the accepted registration transform.

### Out of Scope

- [ ] Fully automated neuroscientific interpretation of Golgi-stained neuronal morphology — this project registers images and supports review; biological interpretation remains with researchers.
- [ ] A hosted multi-user web service or cloud deployment — the current workflow is a local scientific batch pipeline and no service boundary is required for the first milestone.
- [ ] Support for arbitrary species, stains, or atlases — initial scope is rat Golgi-Cox coronal slices and the WHS_SD rat atlas.
- [ ] Requiring manual landmarks as part of the normal workflow — manual review is in scope, but manual registration input would contradict the unsupervised objective.

## Context

- The repository already contains a v4 orchestration path in `pipeline_v4.py`, legacy v1-v3 implementations, atlas data under `atlas/`, source TIFFs under `slices/`, mask-generation code, transform outputs, parcel extraction, and QA scripts.
- The current implementation uses Python 3.13 in the `golgi-reg` Conda environment with NumPy, SciPy, scikit-image, SimpleITK, nibabel, tifffile, Matplotlib, PyYAML, and related scientific-image tooling.
- The v4 workflow is staged: pixel calibration and orientation, AP-constrained rigid search, bounded affine refinement, bounded B-spline refinement, then inverse label resampling and QA/report generation.
- Input and quality-measure details beyond TIFF input are not yet fixed. Registration metrics, acceptance thresholds, atlas-slice representation, and the exact review workflow must be selected and validated during implementation.
- The primary users are neuroscientists, so outputs must make anatomical fit and uncertainty understandable through images and concise diagnostics rather than requiring them to inspect implementation details.
- Existing self-tests are executable checks in `pipeline_v4.py` and `make_overlay.py`; there is no conventional external test suite yet.

## Constraints

- **Input compatibility**: Initial histology input is TIFF and atlas input is WHS_SD rat atlas data — this is the project’s defined scientific use case.
- **Unsupervised operation**: Normal processing must not depend on manually selected landmarks — the method should infer alignment from image and atlas information.
- **Reproducibility**: Batch runs, single-slice reruns, transforms, reports, and QA artifacts must be deterministic or record all relevant configuration and decisions.
- **Scientific reviewability**: Every accepted result needs visual evidence and enough quantitative diagnostics for a neuroscientist to judge goodness-of-fit.
- **Local scientific runtime**: Continue to support the existing Conda/local-filesystem execution model unless a later decision explicitly changes scope.
- **Open validation criteria**: Exact metrics and thresholds are not yet decided — early phases must compare plausible measures against visual expert assessment before locking gates.

## Key Decisions

| Decision | Rationale | Outcome |
|----------|-----------|---------|
| Target both batch processing and visual review | Users need reproducibility at scale and a way to assess anatomical fit | — Pending |
| Use TIFF Golgi-Cox sections and WHS_SD rat atlas slices as the initial data scope | Matches the current repository and scientific objective | — Pending |
| Keep the workflow unsupervised | Manual landmarks would undermine the intended automatic method | — Pending |
| Treat visual assessment by neuroscientists as the practical quality reference | Registration quality must be meaningful anatomically, not only numerically | — Pending |
| Preserve the current v4 staged pipeline as the starting implementation | It already contains calibration, registration, fallback, parcel, and QA machinery | — Pending |

## Evolution

This document evolves at phase transitions and milestone boundaries.

**After each phase transition** (via `/gsd-transition`):
1. Requirements invalidated? → Move to Out of Scope with reason
2. Requirements validated? → Move to Validated with phase reference
3. New requirements emerged? → Add to Active
4. Decisions to log? → Add to Key Decisions
5. "What This Is" still accurate? → Update if drifted

**After each milestone** (via `/gsd-complete-milestone`):
1. Full review of all sections
2. Core Value check — still the right priority?
3. Audit Out of Scope — reasons still valid?
4. Update Context with current state

---
*Last updated: 2026-09-22 after project initialization*

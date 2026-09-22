# Coding Conventions

**Analysis Date:** 2026-09-22

## Naming Patterns

**Files:**
- Python modules use lowercase snake_case, with versioned pipeline scripts named `pipeline.py`, `pipeline_v2.py`, `pipeline_v3.py`, and `pipeline_v4.py`.
- Generated artifacts use descriptive stage/slice names such as `*_report.json`, `*_montage.png`, and `*_mask.tif`; preserve this convention when adding outputs. See `pipeline_v4.py` and `slice_detection.py`.

**Functions:**
- Functions use lowercase snake_case (`load_atlas_volume`, `calibrate_pixel_size`, `verify_chains`).
- Private implementation helpers use a leading underscore (`_effective_working_px_um`, `_longest_true_run`, `_to_sitk`). Follow this for helpers that are not part of the script/module interface. See `pipeline_v4.py` and `slice_detection.py`.
- CLI entry functions are generally named `main`; script-specific checks are named `selftest`. See `pipeline_v4.py`, `make_overlay.py`, and `extract_s1.py`.

**Variables:**
- Local variables and arguments are snake_case; constants are uppercase (`PROJECT_ROOT`, `ATLAS_PIXEL_SIZE_MM`, `WORKING_PIXEL_SIZE_MM`).
- Short scientific/image variables are common (`H`, `W`, `m`, `p`, `k`, `hd`), but new code should use descriptive names where the value is not obvious. See `pipeline_v4.py` and `slice_detection.py`.
- Dictionaries are used for records passed between pipeline stages, with keys such as `name`, `mask`, `weight`, `ap_mm`, and `quality`. Maintain stable keys when extending reports. See `pipeline.py`, `pipeline_v4.py`, and `make_overlay.py`.

**Types:**
- There are no project-wide dataclasses, Protocols, or explicit type aliases. Runtime objects are primarily NumPy arrays, paths, SimpleITK objects, and dictionaries.
- `slice_detection.py` opts into postponed annotations with `from __future__ import annotations`, but most modules have no annotations. Match the local module when editing; use annotations for new reusable helpers without introducing a broad annotation migration.

## Code Style

**Formatting:**
- No Black, Ruff, autopep8, or formatter configuration is present. Existing style is conventional PEP 8: four-space indentation, spaces around operators, wrapped calls, and section separators made from comments.
- Imports are typically grouped as standard library, third-party packages, then local modules. GUI plotting uses the noninteractive backend before importing `pyplot` in `pipeline.py`, `pipeline_v4.py`, `make_overlay.py`, and `slice_detection.py`.
- Keep physical units explicit in names and comments (`*_mm`, `*_um`, `px`) and preserve the repository's row/column versus x/y distinction. `pipeline_v4.py` documents transform conventions and is the reference for geometry changes.

**Linting:**
- No lint configuration, lint command, CI workflow, or pre-commit configuration was detected.
- Before submitting changes, at minimum run `python -m py_compile` on changed modules and execute the relevant self-test CLI; manually inspect imports and unused code because no automated lint gate exists.

## Import Organization

**Order:**
1. Standard-library imports (`argparse`, `json`, `pathlib`, `sys`, `time`).
2. Third-party numerical, imaging, and plotting imports (`numpy`, `scipy`, `nibabel`, `SimpleITK`, `tifffile`, `yaml`, `matplotlib`).
3. Local project imports (`from pipeline import ...`, `from pipeline_v4 import ...`).

This ordering is visible in `pipeline_v4.py`, `make_overlay.py`, and `slice_detection.py`; preserve it and keep `matplotlib.use("Agg")` before `pyplot`.

**Path Aliases:**
- No import aliases or package path aliases are configured.
- Resolve repository data relative to `Path(__file__).resolve().parent`, as in `pipeline.py`, `pipeline_v4.py`, and `slice_detection.py`, rather than relying on the caller's working directory.

## Error Handling

**Patterns:**
- Required inputs fail fast with specific built-in exceptions and paths (`FileNotFoundError` in `pipeline.py` and `pipeline_v4.py`).
- Expected algorithmic failures are caught at stage boundaries and converted into a fallback, diagnostic, or rejected stage. Examples include `RuntimeError` fallback in `pipeline_v2.py`, failed registration handling in `pipeline_v3.py`, and acceptance gates in `pipeline_v4.py`.
- CLI validation uses `argparse` choices and explicit usage output; see `pipeline_v4.py` and `make_overlay.py`.
- Avoid broad `except Exception` in new code. Existing broad catches in `pipeline.py` and `pipeline_v3.py` are used for optional label/loading paths and print a warning; preserve the distinction between optional inputs and fatal inputs.
- Keep rejection reasons in report dictionaries or printed stage diagnostics. `pipeline_v4.py` records gate outcomes and `make_overlay.py` treats geometric identity checks as fatal while treating Dice as informational.

## Logging

**Framework:** `print`

**Patterns:**
- There is no logging framework or logging configuration. Long-running scripts print numbered stages, per-slice metrics, output paths, warnings, and concise failure messages. See `pipeline.py`, `pipeline_v2.py`, and `pipeline_v4.py`.
- Use stable prefixes and human-readable units (`[1/5]`, `WARNING:`, `FAILED`, `QA saved`) so batch output remains useful. Do not introduce ad hoc debug output into inner pixel loops.
- Machine-readable diagnostics are written beside visual outputs as JSON/CSV, including `v4/reports/*_report.json` from `pipeline_v4.py` and `masks_v2/detection_summary.json` from `slice_detection.py`.

## Comments

**When to Comment:**
- Comments explain scientific assumptions, coordinate conventions, failure modes, parameter rationale, and stage boundaries rather than restating simple code. `pipeline_v4.py` and `slice_detection.py` contain the strongest examples.
- Preserve comments that specify physical units, transform direction, interpolation semantics, and acceptance thresholds; these are part of the algorithm contract.
- Versioned legacy scripts contain historical rationale and should not be “normalized” without checking behavior across `pipeline.py`, `pipeline_v2.py`, and `pipeline_v3.py`.

**JSDoc/TSDoc:**
- Not applicable. Python functions commonly have docstrings, especially public image/geometry helpers (`load_atlas_volume`, `calibrate_pixel_size`, `verify_chains`).
- Add a docstring for new reusable functions describing array shape, units, coordinate frame, return values, and failure behavior.

## Function Design

**Size:** Functions range from small numerical helpers to large pipeline stages. Prefer small pure helpers for geometry, masking, and scoring, while keeping orchestration in stage functions. Existing large orchestration functions occur in `pipeline.py` and `pipeline_v4.py`.

**Parameters:** Parameters are explicit and often passed as arrays plus physical dimensions/config dictionaries. Configuration is loaded from `config_v4.yaml` through `load_config()` and passed into calibration/search functions; do not scatter new tunables across module globals.

**Return Values:** Helpers return NumPy arrays, scalar metrics, tuples, or dictionaries. Preserve shape and unit contracts and use `None` for an unavailable optional estimate only where the caller already handles it, as in `slice_detection.py`'s `ellipse_area_px`.

## Module Design

**Exports:** Modules are executable scripts but also expose reusable functions imported by later scripts. `make_overlay.py` imports helpers from `pipeline.py` and `pipeline_v4.py`; keep imports acyclic and avoid putting expensive execution at import time.

**Barrel Files:** None. There is no package `__init__.py` or barrel module; import directly from the owning script.

---

*Convention analysis: 2026-09-22*

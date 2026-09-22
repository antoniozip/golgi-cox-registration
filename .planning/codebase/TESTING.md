# Testing Patterns

**Analysis Date:** 2026-09-22

## Test Framework

**Runner:**
- No pytest, unittest, nose, or other test runner dependency/configuration is present.
- No files matching `test_*.py`, `*_test.py`, `spec_*.py`, or `*_spec.py` were detected.

**Assertion Library:**
- No assertion library is configured. Validation is implemented with plain Python conditionals, NumPy comparisons, printed status, and process return codes in self-test routines.

**Run Commands:**
```bash
python pipeline_v4.py selftest       # transform and geometry checks
python make_overlay.py --selftest    # saved-transform chain and Dice diagnostics
python slice_detection.py            # data-dependent mask/QA smoke run
python pipeline_v4.py all --slice s002  # single-slice pipeline smoke run
```

The first two commands are documented in `README.md`, `pipeline_v4.py`, and `make_overlay.py`. The latter commands exercise the real input data and write generated artifacts; run them in a disposable working tree when validating changes.

## Test File Organization

**Location:**
- Tests are not separated from production code. Validation routines are embedded in executable modules, principally `pipeline_v4.py` and `make_overlay.py`.

**Naming:**
- Self-check functions are named `selftest`; verification helpers use names such as `verify_chains`. There is no test filename convention beyond these functions. See `pipeline_v4.py` and `make_overlay.py`.

**Structure:**
```text
pipeline_v4.py
  selftest()
  if __name__ == "__main__": argparse dispatch
make_overlay.py
  verify_chains(...)
  selftest()
```

## Test Structure

**Suite Organization:**
```python
# pipeline_v4.py
def selftest():
    ok_all = True
    # construct small synthetic transforms/points
    # compare numerical results with np.allclose-like tolerances
    print(f"[selftest] {'ALL OK' if ok_all else 'FAILED'}")
    return 0 if ok_all else 1
```

The concrete implementation is at `pipeline_v4.py:1614` and checks affine sampling, composite transform ordering, shifts, rotations, and stage-4 point chains. `make_overlay.py:selftest` loads one real slice and delegates detailed checks to `verify_chains`.

**Patterns:**
- Synthetic numerical probes use deterministic points and arrays; fixed tolerances are printed with the measured error. See `pipeline_v4.py`.
- Real-data verification checks transform round trips and a tissue Dice score. Exact identity checks can fail the overlay; Dice is diagnostic rather than the fatal gate. See `make_overlay.py`.
- Pipeline stages use acceptance gates and best-so-far fallback rather than test assertions. `pipeline_v4.py` records stage acceptance, NMI, Jacobian bounds, and final stage in per-slice reports.

## Mocking

**Framework:** None.

**Patterns:**
```python
# make_overlay.py
rng = np.random.default_rng(1)
q_pts = np.stack([
    rng.uniform(m * px, (W - m) * px, 2000),
    rng.uniform(m * px, (H - m) * px, 2000),
], axis=-1)
```

The repository uses deterministic synthetic inputs and actual SimpleITK/NumPy operations instead of mocks. No dependency, filesystem, or network mocking exists.

**What to Mock:**
- No established mock boundary exists. If unit tests are added, isolate file loading and external/large-volume operations around `load_atlas_volume`, `load_histology_data`, and `load_brainmask` in `pipeline.py`.

**What NOT to Mock:**
- Do not mock the numerical transform implementation when validating geometry; the existing self-tests intentionally compare real SciPy and SimpleITK behavior in `pipeline_v4.py`.
- Keep at least one real-data smoke path for mask and registration output because shape, spacing, orientation, and metadata interactions are central failure modes.

## Fixtures and Factories

**Test Data:**
```python
# pipeline_v4.py selftest pattern
pts = np.array([...])             # small deterministic geometry probes
expected = ...                    # analytically known mapping
err = np.max(np.abs(actual - expected))
ok_all &= err < tolerance
```

There are no reusable fixture factories. Repository data directories (`slices/`, `atlas/`, `masks/`, and tracked `masks_v2/`) act as implicit integration fixtures, while `config_v4.yaml` supplies runtime parameters.

**Location:**
- No dedicated fixtures directory exists. QA and reports are generated under `masks_v2/qa/` and `v4/qa/`/`v4/reports/`; these are outputs, not isolated test fixtures. See `slice_detection.py` and `pipeline_v4.py`.

## Coverage

**Requirements:** None enforced. No coverage configuration, threshold, or coverage report was detected.

**View Coverage:**
```bash
# Not configured; no repository coverage command exists.
```

## Test Types

**Unit Tests:**
- Not present as discoverable test files. The closest equivalent is the synthetic geometry self-test in `pipeline_v4.py`, which covers transform conventions but not most masking, calibration, parcel, or error branches.

**Integration Tests:**
- Manual, data-dependent CLI runs cover atlas loading, mask selection, registration, acceptance gates, parcel extraction, and JSON/CSV/PNG/TIFF outputs. Relevant entry points are `pipeline_v4.py`, `slice_detection.py`, `extract_s1.py`, and `make_overlay.py`.

**E2E Tests:**
- No automated end-to-end framework is present. `python pipeline_v4.py all` is the documented batch smoke path, and `README.md` describes expected six-slice summaries and output locations.

## Common Patterns

**Async Testing:**
```python
# Not applicable: the pipeline is synchronous and CLI-driven.
```

**Error Testing:**
```python
# Existing convention: test a numerical invariant and return a failing status.
if err >= tol:
    return False
```

`make_overlay.py:verify_chains` uses this pattern for inverse-transform identity, while `pipeline_v4.py` returns a nonzero result from `selftest` when any check fails. File and optional-resource errors are exercised only through manual runs; `pipeline.py` raises `FileNotFoundError`, while several legacy paths catch and print warnings.

## Coverage Gaps

- No automated tests cover adaptive threshold selection, component filtering, hole filling, or clipped-section ellipse completion in `slice_detection.py`.
- No automated tests cover area-based pixel calibration, configuration validation, AP-prior bounds, NMI gates, affine bounds, elastic Jacobian gates, or parcel confidence calculations in `pipeline_v4.py`.
- Legacy behavior across `pipeline.py`, `pipeline_v2.py`, and `pipeline_v3.py` has no regression suite despite materially different transform and fallback logic.
- Input corruption and missing-file branches are not systematically tested; examples include atlas loading in `pipeline.py`, label fallback behavior in `pipeline.py`, and report/transform loading in `make_overlay.py`.
- No coverage measurement exists, so changes can silently reduce exercised paths. Prioritize small synthetic tests for pure geometry/masking helpers, temporary-directory tests for report/output serialization, and one marked integration test using the real six-slice fixture set.

---

*Testing analysis: 2026-09-22*

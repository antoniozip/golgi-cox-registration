# Lateral-branch analysis Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Per-neuron branch metrics (direction of smaller arbors, lateral branch number and length, whole-arbor axis) from the stored label images, and case-vs-control tests on them.

**Architecture:** A pure module `neurites.branches` turns a neuron's label window into branches and per-neuron metrics; script 41 feeds it the archive's QA tiles (pilot first, gated, then the full run, cached per section); script 42 aggregates to animal means and runs the exact permutation tests with a new helper module `neurites.permtest`.

**Tech Stack:** Python, numpy, pandas, scipy (`ndimage`, `sparse.csgraph`), scikit-image (`skeletonize`), pytest; run with `uv run` from `neurites/`.

**Spec:** `plan/2026-12-15-lateral-branch-analysis-design.md`

## Global Constraints

- Neuron's own label only, inside a disk of 100 µm around the soma; soma disk (radius + 3 µm) excluded from the graph.
- QA tile: `v4/neurites/<section>/qa/tile_YY_XX.npz` with `labels` int32, `gray_min`, `origin` (2,), `scale` 0.5; 1 label px = 0.3465 / 0.5 = 0.693 µm.
- Lateral = axial angle to the pia normal at the soma >= 50° (also report 45° and 60°). Random directions give 44 % lateral.
- Spur pruning 8 µm (sensitivity 4 and 12); branches under 10 µm count toward length but not toward counts; trunk = longest soma-rooted path.
- Population: rows of `/tmp/rel_depth_hemi.pkl` with thickness 1200-2600 µm and not `near_boundary`; MIA, SNL, BTZ only.
- Animal = unit, >= 20 neurons per animal and cell, exact two-sided permutation over all relabellings, bootstrap 95 % CI 3,000 resamples with `default_rng(0)`, BH within model x family via `neurites.group_stats.bh_adjust`.
- Left - right: |dx_um| > 50, side L if dx_um < 0, always tested as case - control of (L - R).
- Primary family: SSp-hl, bands below L1 (0.10-1.01) and deep L5+L6 (0.50-1.01), readouts `f_lateral` and `theta_smaller`, both hemispheres and left - right: 8 tests per model. Secondary: counts and `L_lateral`. Exploratory: other regions. The existing 1,426 tests are untouched.
- Run from `neurites/` with `uv run python`; lint with `uvx ruff check` from the file's own folder; temporary files in the scratchpad.
- **Commit steps run only when the user asks** (standing instruction); use Conventional Commits ending with the attribution lines from the session reminder.

## Review Focus

1. Neuron whose label has no skeleton inside the radius, or a skeleton fully inside the soma disk: no row metrics, no crash (Task 1, Task 2).
2. Neuron near a tile edge: the window is padded, branches are not invented outside the tile (Task 3).
3. Skeleton with a loop or a label in several pieces: branches and trunk still defined, pieces not connected to the soma ignored (Task 1).
4. Neuron with no branch >= 10 µm, or no non-trunk branch: counts 0, `theta_smaller` NaN, not 0 (Task 2).
5. Animal or cell with < 20 neurons, or arm with < 3 animals: reported as untestable, not tested (Task 5).

---

### Task 1: Branch graph

**Files:**
- Create: `neurites/src/neurites/branches.py`
- Test: `neurites/tests/test_branches.py`

**Interfaces:**
- Produces: `Branch` frozen dataclass: `length_um: float`, `axis_rad: float` (doubled-angle mean of the ridge angle, in (-pi/2, pi/2]), `n_px: int`, `on_trunk: bool`, `ys: np.ndarray`, `xs: np.ndarray` (window coordinates).
- Produces: `skeleton_branches(own: np.ndarray, soma_r_px: float, radius_px: float, spur_px: float, px_um: float) -> list[Branch]`. `own` is a boolean window with the soma at its centre (`shape // 2`); returns `[]` when no skeleton remains.
- Consumes: `neurites.orientation._ridge_phi(mask) -> np.ndarray` (angle `atan2(dc, dr)` per pixel).

- [ ] **Step 1: Write failing tests** in `test_branches.py`, on synthetic windows (px_um = 1, soma_r_px = 3, radius_px = 40):
  - `test_straight_line_is_one_trunk_branch`: a one-pixel-wide vertical line from the soma to the edge gives one branch, `on_trunk` True, `length_um` within 5 % of its pixel length, `axis_rad` within 0.05 of the vertical ridge angle.
  - `test_y_shape_gives_trunk_plus_two_side_branches`: a stem with two arms after a junction gives 3 branches; exactly the longest soma-to-tip path is `on_trunk`.
  - `test_short_spur_is_pruned`: a 5-px side spur disappears with `spur_px=8` and stays with `spur_px=0`.
  - `test_loop_does_not_break_trunk`: a ring-shaped skeleton attached to a stem returns branches and exactly one trunk path.
  - `test_disconnected_piece_is_ignored`: a line not connected (8-neighbour) to the soma ring contributes no branch.
  - `test_empty_or_inside_soma_returns_empty`: an all-False window, and a label confined to the soma disk, both return `[]`.
- [ ] **Step 2:** Run `uv run pytest tests/test_branches.py -v`; expected: FAIL (module not found).
- [ ] **Step 3: Implement `skeleton_branches`.** Skeletonise `own`, keep skeleton pixels with soma_r_px + 3 µm < distance <= radius_px, build the 8-neighbour pixel graph with step-length weights, keep only the component(s) that touch the ring just outside the soma disk, prune terminal branches shorter than `spur_px` (repeat until none), split at pixels of degree >= 3 into branches. Trunk = geodesic shortest path (`scipy.sparse.csgraph.dijkstra`) from the ring pixels to the farthest skeleton pixel; a branch is `on_trunk` when more than half of its pixels lie on that path. Branch axis from `_ridge_phi(own)` at its pixels.
- [ ] **Step 4:** Run the tests; expected: all PASS.
- [ ] **Step 5: Commit** (only when the user asks): `feat(neurites): skeleton branch graph with spur pruning and trunk`.

### Task 2: Per-neuron metrics

**Files:**
- Modify: `neurites/src/neurites/branches.py`
- Test: `neurites/tests/test_branches.py`

**Interfaces:**
- Consumes: `Branch` and `skeleton_branches` from Task 1.
- Produces: `neuron_branch_metrics(branches: list[Branch], pia_phi: float, lateral_deg: float = 50.0, min_branch_um: float = 10.0) -> dict` with keys `n_branches, n_lateral, L_total, L_lateral, f_lateral, theta_all, theta_trunk, theta_smaller`. Angles in degrees on 0-90, axial, against `pia_phi` (same convention as `orientation.local_axis`); `theta_*` and `f_lateral` are NaN when undefined.

- [ ] **Step 1: Write failing tests:**
  - `test_lateral_branch_counted_at_50_deg`: a branch at 49° is not lateral, one at 51° is; `n_lateral`, `L_lateral` and `f_lateral = L_lateral / L_total` follow.
  - `test_branch_under_min_length_counts_for_length_only`: a 6 µm lateral branch adds to `L_total` and `L_lateral` but not to `n_branches` or `n_lateral`.
  - `test_no_non_trunk_branch_gives_nan_theta_smaller`: one trunk branch only gives `theta_smaller` NaN, `n_lateral` 0 or 1 by its angle.
  - `test_empty_branch_list_gives_zero_counts_and_nan_angles`.
  - `test_theta_all_matches_local_axis`: on a synthetic line with `soma_r_px=0`, `spur_px=0`, `theta_all` equals the axial deviation computed from `orientation.local_axis` on the same window to within 0.5°.
- [ ] **Step 2:** Run `uv run pytest tests/test_branches.py -v`; expected: the new tests FAIL.
- [ ] **Step 3: Implement `neuron_branch_metrics`.** `theta_all`, `theta_trunk`, `theta_smaller`: length-weighted doubled-angle mean of the branch axes of the respective set, then axial angle to `pia_phi`. Counts use `min_branch_um`.
- [ ] **Step 4:** Run the tests; expected: all PASS.
- [ ] **Step 5: Commit** (only when the user asks): `feat(neurites): per-neuron lateral-branch metrics`.

### Task 3: Extraction script, pilot mode

**Files:**
- Create: `analysis-output/regions/41_lateral_branches.py`
- Test: `neurites/tests/test_lateral_branches_script.py`

**Interfaces:**
- Consumes: `skeleton_branches`, `neuron_branch_metrics`; from script 38: the logic of `section_frame` (pia normal from `inp.dist_work_um`, `_pia_phi` convention) and tile reading (`np.load(.../qa/tile_YY_XX.npz)`, pad by `radius_px`). The script copies what it needs (script names start with digits and are not importable).
- Produces: `window_for(labels: np.ndarray, origin, scale: float, scene_y: float, scene_x: float, soma_id: int, radius_px: int) -> np.ndarray` (boolean window centred on the soma, zero-padded at tile edges); `process_section(sec: str, rows: pd.DataFrame, spur_um: float, radius_um: float) -> pd.DataFrame` (one row per neuron: ids, the metrics, `ring_cov`, `theta_stored` = stored `orient_dev_deg`); CLI `--pilot`, `--spur`, `--radius`, `--out`.

- [ ] **Step 1: Write failing tests** (script loaded with `importlib` from its path): `test_window_for_pads_at_tile_edge` (soma 5 px from the edge: window shape is `(2*radius_px+1,)*2`, label pixels outside the tile are False, soma pixel at the centre); `test_window_for_selects_only_own_label` (a second label next to the soma does not appear).
- [ ] **Step 2:** Run `uv run pytest tests/test_lateral_branches_script.py -v`; expected: FAIL.
- [ ] **Step 3: Implement the script.** Pilot mode uses the 37 sections of `basal_feasibility.csv` (the `section` column) and the same filters as script 6's pickle (thickness 1200-2600 µm, not near boundary), at most 70 neurons per section as script 38. Writes `lateral_branches_pilot.csv` and a gallery PNG in the scratchpad: about 40 neurons, skeleton coloured trunk / lateral (>= 50°) / other, soma marked, scale bar, θ printed.
- [ ] **Step 4:** Run the tests; expected: PASS. Then `uv run python ../analysis-output/regions/41_lateral_branches.py --pilot`; expected: a CSV with one row per neuron and a gallery PNG; print the run time per neuron.
- [ ] **Step 5: Commit** (only when the user asks): `feat(stats): lateral-branch extraction script, pilot mode`.

### Task 4: Pilot validation and gate (stop and report)

**Files:**
- Create: `analysis-output/regions/lateral_branches_pilot.txt`

- [ ] **Step 1:** Report from the pilot CSV: mean absolute difference between `theta_all` and `theta_stored` (overall and per band); share of neurons with at least one branch; median `n_branches`, `L_total`, `f_lateral`.
- [ ] **Step 2:** Rerun the pilot with `--spur 4` and `--spur 12`; report median `n_branches` and `n_lateral` for each.
- [ ] **Step 3:** Look at the gallery and write a one-line verdict per neuron class (clean, spur-dominated, merged/broken).
- [ ] **Step 4: Gate.** If median `n_branches` changes by more than 2x between spur 4 and 12, or the gallery shows the graph is mostly wrong: **stop, report to the user, do not continue to Task 5**. Otherwise report the estimated archive run time (pilot seconds per neuron x number of neurons passing the filters, on the tiles that hold them) and ask the user to confirm the full run.

### Task 5: Archive run and statistics

**Files:**
- Modify: `analysis-output/regions/41_lateral_branches.py` (add `--archive`, resumable)
- Create: `neurites/src/neurites/permtest.py`, `neurites/tests/test_permtest.py`, `analysis-output/regions/42_lateral_branch_tests.py`

**Interfaces:**
- Produces: `permtest.exact_perm_p(a: np.ndarray, b: np.ndarray) -> float` (two-sided, all relabellings); `permtest.compare_arms_exact(case: np.ndarray, ctrl: np.ndarray, nboot: int = 3000, seed: int = 0) -> dict` with keys `n_case, n_ctrl, diff, ci_lo, ci_hi, g, p` (only counts when either arm has < 3 animals).
- Produces: `lateral_branches.csv` (one row per neuron, archive), cached per section in `lateral_branches_cache/<section>.csv`.

- [ ] **Step 1: Write failing tests** in `test_permtest.py`: `exact_perm_p([1,2,3],[4,5,6]) == 0.1`; `exact_perm_p` of identical arms is 1.0; `compare_arms_exact` with 2 animals in an arm returns no `p`; `diff` equals the mean difference; two calls with the same seed give identical CI.
- [ ] **Step 2:** Run `uv run pytest tests/test_permtest.py -v`; expected: FAIL. Implement `permtest.py` (same algorithm as `perm_p` and `compare` in script 40); run again; expected: PASS.
- [ ] **Step 3:** Add `--archive` to script 41: processes the neurons of `/tmp/rel_depth_hemi.pkl` for MIA, SNL and BTZ with `multiprocessing.Pool` (`OMP_NUM_THREADS=2`), skips sections that already have a cache file, then concatenates into `lateral_branches.csv`. Add a test that a second call with an existing cache file does not recompute (counter or mocked `process_section`).
- [ ] **Step 4:** Run the archive after the user confirmed the run time (Task 4). Check: row count equals the number of filtered neurons that have a skeleton; report neurons dropped.
- [ ] **Step 5: Script 42.** From `lateral_branches.csv` joined to the pickle's `rel_depth`, `dx_um`, `parcel_id`: animal means per band (>= 20 neurons), `compare_arms_exact` per model, left - right as in script 40 (`lr_vals` logic). Families: primary (SSp-hl, 8 tests per model), secondary (counts and `L_lateral`, SSp-hl), exploratory (other regions listed in script 40's `NAMES`, plus M1 and M2 when present in the pickle). BH per model x family. Write `lateral_branch_tests.csv` and `.txt` (families, raw hits, smallest raw and adjusted p, effect sizes with CI). Also report the lateral share per arm against the 44 % random baseline.
- [ ] **Step 6:** Run `uv run python ../analysis-output/regions/42_lateral_branch_tests.py`; check that the animal counts per model equal those of the primary analysis (MIA 6/7, SNL 5/5, BTZ 7/7 where cells have enough neurons).
- [ ] **Step 7: Commit** (only when the user asks): `feat(stats): lateral-branch tests across the archive`.

### Task 6: Sensitivity, figure and report

**Files:**
- Modify: `analysis-output/regions/42_lateral_branch_tests.py` (sensitivity switches, figure)
- Create: `analysis-output/regions/figures/fig5_lateral_branches.{png,pdf,svg}`
- Modify: `analysis-output/regions/2026-11-17--neurite-orientation--r01--methods-and-results.md` and its `.html`

- [ ] **Step 1:** Sensitivity runs of the primary family: thresholds 45° and 60°, spur 4 and 12 µm, radius 250 µm (extraction with `--radius 250` on the sections of the primary region only), and with `L_total` as an animal-level covariate (animal mean of `L_total` regressed out of the animal means by OLS across all animals of the model, residuals tested). Report in the `.txt`.
- [ ] **Step 2:** Figure 5 in the style of `methods_fig_common` and Figure 4: panels for `f_lateral` and `theta_smaller`, case minus control with 95 % CI per model, both hemispheres and left - right, n per arm; PNG at 200 dpi, PDF and SVG.
- [ ] **Step 3:** Add a report section after §4.12 with the design, the validation numbers from Task 4, the family table, the main result with its caveat (counts and lengths are not anatomical values), and update §5 totals, §6 (Figure 5), §7 and §10 (scripts 41, 42). Rebuild HTML from the repo root: `uvx --with markdown python analysis-output/regions/12_build_html_report.py <md>`.
- [ ] **Step 4:** Check: no stale totals (grep the old test total), one "5. Statistical" heading, figures embedded.
- [ ] **Step 5: Commit** (only when the user asks): `docs(stats): lateral-branch analysis, figure 5 and report section`.

---

## Self-review

- **Spec coverage:** (a)-(d) in Tasks 1-2; validation, gate, compute time in Tasks 3-4; archive in Task 5; primary, secondary and exploratory families in Task 5; sensitivity (45/60°, spur 4/12, 250 µm, covariate) in Task 6; deliverables and report in Tasks 5-6.
- **Names:** `skeleton_branches`, `neuron_branch_metrics`, `exact_perm_p`, `compare_arms_exact`, `process_section`, `window_for` are used identically where they appear.
- **Proportion:** code appears only as signatures and test assertions.

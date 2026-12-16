# Lateral-branch analysis: design (2026-12-15)

Status: draft for approval. Nothing is built yet.

## Intent and why

The current readout, θ (`orient_dev_deg`), is one number per neuron: the mean axis of all skeleton pixels
of the neuron's own label within 100 µm of the soma, as an axial angle to the pia normal (0° radial,
45° random, 90° tangential). It cannot say whether a neuron has *extra branches that run sideways*.
The hypothesis to test: in the injury/disease models (MIA, SNL, BTZ) neurons carry more, or longer,
lateral branches than controls, and the smaller arbors point more tangentially. The earlier
registration, segmentation and arbor-axis stages are validated, so the new readout reuses them.

## Goals

Per neuron, from the neuron's own label within 100 µm of the soma:
- (a) direction of the smaller arbors (all branches except the trunk), as an axial angle to the pia normal;
- (b) number of lateral branches (axial angle to the pia normal >= 50°);
- (c) total length of the lateral branches, and the lateral share of total length;
- (d) mean axis of the whole arbor (the existing θ, recomputed from the branch graph as a check).

Then case-versus-control tests at animal level, with the existing design.

## Non-goals and anti-goals

- No apical/basal identity (script 38 showed it cannot be told apart). "Trunk" means only the longest path
  from the soma.
- No 3D branching, no Sholl analysis, no causal claim about sprouting.
- The existing 1,426 tests and their BH families are not touched.
- Anti-goal: presenting branch counts or lengths as true anatomical values. Segmentation is incomplete
  (median 36 % of stained pixels near the soma belong to the neuron's label) and the 100 µm section cuts
  arbors. Only group differences within the same region and layer are interpretable.
- Anti-goal: a result that exists at 50° only. Thresholds 45° and 60° are reported alongside.

## Constraints

- Input: label images `v4/neurites/<section>/qa/tile_YY_XX.npz` (`labels` int32, `gray_min`, `origin`, `scale` 0.5;
  0.693 µm/px), 1,160 sections, about 410 MB per section. Neuron rows and filters come from
  `/tmp/rel_depth_hemi.pkl` (script 6): thickness check 1200-2600 µm, not near a boundary.
- Pia normal at the soma: the one the pipeline already uses (`_pia_phi`), so θ_all reproduces the stored value.
- Animal = unit; >= 20 neurons per animal and cell; exact two-sided permutation; BH within model x family;
  MIA, SNL, BTZ only. Re-use `neurites.group_stats.bh_adjust` and the code pattern of script 40.
- Run from `neurites/` with `uv run python`; temporary files in the scratchpad; do not commit unless asked.

## Approaches considered

- **A. Branch graph from the label images (chosen).** Skeleton split at junctions, spurs pruned; gives (a)-(d).
  Weak point: branch counts depend on skeleton spurs and gaps.
- B. Pixel-level lateral length only. Robust for (c) and (d), no real (b) and no "smaller arbor" object. Rejected.
- C. Same as A with a 250 µm radius. Closer to "new arborizations" but more truncation and noise.
  Kept as a sensitivity check, not the main analysis.

## Design (calls marked "my call")

1. **Skeleton and branches.** Skeletonise the neuron's label inside a disk of 100 µm around the soma, excluding the
   soma disk (radius + 3 µm). Prune spurs shorter than 8 µm (my call; 4 and 12 µm as sensitivity). Split the graph at
   junctions into branches. Branches shorter than 10 µm are kept for length but not counted (my call).
2. **Branch direction.** Length-weighted doubled-angle mean of the ridge angle along the branch (same estimator
   as θ), axial angle to the pia normal at the soma. Lateral = >= 50°. The expected lateral share for random directions is 44 %.
3. **Trunk.** The longest soma-rooted path in the graph. Smaller arbors = all other branches (my call).
4. **Per-neuron outputs.** n_branches, n_lateral, L_total, L_lateral, f_lateral = L_lateral / L_total,
   θ_all, θ_trunk, θ_smaller, plus the covariates ring_cov (stained fraction of the ring that is in the
   own label) and L_total.
5. **Primary tests (pre-specified, my call).** Region SSp-hl; bands below L1 and deep L5+L6; readouts f_lateral and
   θ_smaller; both hemispheres and left - right (case - control). 8 tests per model, one family.
   Counts and L_lateral are a secondary family, other regions (SSs, SSp subregions, M1, M2) a third.
   f_lateral is primary because a ratio is less sensitive to segmentation completeness than counts or lengths.
6. **Validation before any group test.**
   - θ_all from the graph reproduces the stored `orient_dev_deg` (report the mean absolute difference).
   - Pilot on the 37 sections of script 38: gallery of about 40 neurons with branches coloured lateral/radial/trunk,
     looked at by eye; also branch counts under spur settings 4/8/12 µm.
   - **Gate:** if counts change by more than 2x across spur settings, or the gallery shows
     the graph is mostly wrong, stop, report, and do not run the archive.
   - Report the compute time of the pilot before the archive run.
7. **Archive run.** Multiprocessing, per-section results cached, resumable. Only tiles that hold neurons that pass the
   filters are read.
8. **Sensitivity.** Threshold 45/60°, spur 4/12 µm, radius 250 µm, with ring_cov or L_total as covariate
   (animal-level adjustment is left to the builder).

## Deliverables

`41_lateral_branches.py` (extraction, pilot and archive modes), `42_lateral_branch_tests.py` (tests and figure),
`lateral_branches.csv`, `lateral_branch_tests.csv/.txt`, `figures/fig5_lateral_branches.{png,pdf,svg}`, and a new
section in the methods-and-results report with the family counts.

## Left to the builder

Skeleton library (skimage graph code or a small own implementation; `skan` is not installed), spur pruning details,
gallery layout, figure layout, and how to adjust for completeness at animal level.

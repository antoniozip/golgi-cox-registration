# Hippocampal arbor orientation without the 2 mm cut-off and without an atlas reference (2026-11-05)

Why: the first look at CA1, CA2, CA3 and DG (report §5c) could not support an orientation endpoint. Orientation existed only for neurons within 2 mm of the pia (34-50 % of hippocampal neurons, different by arm and by whether a midline was found), and neither the pia, the atlas-parcel shape nor the soma cloud gave a usable layer reference (mean deviation 47-53 deg, random 45).

User decision (2026-11-05): go ahead with a layer reference taken from the images and with orientation for the neurons beyond 2 mm.

## Route chosen (a call of mine, cheaper than re-running segmentation)

1. **Orientation beyond 2 mm from the saved QA label images.** `process_tile` computes the arbor orientation for every neuron and only then sets the angle columns to NaN when `depth_um > 2000`. Each tile's `qa/tile_*.npz` keeps the composite neuron-label image (first layer wins, later layers fill gaps), so `neurites.orientation.local_axis` can be applied to it again without reading the CZI or re-segmenting. Neurons that overlapped another neuron in xy can lose pixels in the composite; the estimator is therefore validated against the stored axis for neurons that have both (spike on one section: median difference 0.9-1.6 deg, 81-85 % within 10 deg). Fallback if the validation fails in a subfield: re-run `process_tile` on those tiles without the cut-off.
2. **Layer reference from the images: the local neuropil grain.** Sparse Golgi-Cox staining makes the pyramidal layer invisible in the minimum projection and the soma cloud of stained cells is too sparse (tried, near random). Pyramidal and granule cell dendrites run perpendicular to their layer, so the doubled-angle mean ridge direction of all other neurons' skeleton within 300 um of a soma is a layer-normal proxy that needs no atlas and no registration. Own axis vs grain (`dev_grain`) is registration-free; grain coherence is a tissue-order measure.
3. **Is the grain a usable proxy? Checked before any group test** (`18_orientation_qa_validation.py`): positive control in SSp-hl (grain vs pia normal), and in the hippocampus grain vs the atlas-shape normal.

## Decision rules fixed before the results

- Group tests are run only if the grain tracks a known layer normal in SSp-hl (mean deviation clearly below 45 deg at the coherence gate) AND the composite estimator reproduces the stored axis (median below 5 deg).
- If the grain does not track the pia normal in SSp-hl, no hippocampal layer-relative claim is made; coverage-corrected reference-free metrics (own arbor coherence, grain coherence) are still reported.
- Coherence gate for `dev_grain`: chosen from the SSp-hl positive control (first coherence bin where grain vs pia normal is at or below 30 deg), applied identically to all groups; the share of neurons passing the gate is itself reported by arm.
- Statistics as before: animal is the unit, exact permutation test on animal means, BH within model x family, MIA and SNL cases vs controls, BTZ as bilateral noise calibration, CCI and SNI excluded, left-right only as the case-vs-control difference.

## Not in scope

Manual layer tracing section by section (about 300 sections with hippocampus); changes to the production `neurites` package (everything lives in `analysis-output/regions/`, scripts 17 onwards).

## Outcome (2026-11-05)

- **Rule 1 passed:** the composite estimator reproduces the stored axis (median 0.39 deg, 88 % within 10 deg, 44,682 hippocampal neurons). Orientation now exists for 82 % of the 103,424 hippocampal neurons (34-50 % before), with arm differences of at most 3 points.
- **Rule 2 passed narrowly:** in SSp-hl the grain is 29.5 deg from the pia normal at grain coherence >= 0.10 (gate), 31.2 deg overall; above coherence 0.25 it turns tangential. In the hippocampus the grain agrees with neither the atlas-shape normal (49-53 deg in CA1-CA3) nor clearly with the pia, so `dev_grain` is read as neighbour alignment, not as a layer-perpendicular measure.
- **Tests (87):** no difference survives correction; the first-pass MIA CA3 hit does not replicate (p 0.009 -> 0.25). Details in report section 5d.
- **Still open:** a validated layer reference. Proposed next step: hand-trace the cell layers on about 20 sections and compare atlas shape, soma cloud and grain against the trace.
- **A mistake on the way:** `soma_id` is unique only within a tile; a first join on (section, soma_id) multiplied rows four-fold. All outputs now carry `tile_iy`, `tile_ix` and `scene_y`, `scene_x`, and the joins are one-to-one by construction.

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

## Layer tracing (2026-11-05, written before any trace was drawn)

User decision: go ahead with hand tracing to find out which reference is wrong.

**What is traced, and why not the cell layers themselves.** Stitched minimum-projection mosaics of the QA tiles (script 22, about 2.8 um per pixel, one image per hemisphere) show the anatomy clearly, which the single tiles did not. The unstained pyramidal and granule cell layers are still not visible, but the hippocampal fissure (a bright arc, open or closed, between CA1 and the dentate molecular layer, with CA1 on its pial side and DG on the other) is, and the hippocampal layers run parallel to it. So the traced object is the **fissure line**, one polyline per hemisphere; the reference normal at a neuron is the normal of the traced line at its nearest point (a distance-map gradient, which is right for concentric layers). This is my reading of the images (a model's judgement, not an anatomist's); every trace is saved as a JSON of waypoints with an overlay image so it can be corrected by hand.

**Sections.** Script 22 draws one section per animal (>= 300 hippocampal somata, >= 100 per side; MIA, SNL, BTZ), round-robin over the six arms, seed 0. Stage 1 traces the first 6 of the draw (12 hemispheres); the section `6_SNLsham_vetrino7_s004`, used to build the tracing and evaluation code, is a development section and is excluded from the evaluation. Extend to 20 sections only if the stage-1 verdict is ambiguous.

**Waypoints** are read off the grid of the clean mosaic (no somata shown); the identification image (somata by subfield) is used only to tell CA1 side from DG side. A smoothing spline through the waypoints gives the line; the tangent is averaged over +-150 um.

**Metrics (hippocampal neurons with an arbor axis, within 1,500 um of the line, per subfield; hemispheres of a section are independent traces, the animal-level summary is reported but there are 6 animals):**
1. arbor axis against the fissure normal (0 = perpendicular to the layer);
2. each automatic reference (atlas-shape normal, local neuropil grain at coherence >= 0.10, soma-cloud axis where it exists) against the fissure normal;
3. trace reliability: three hemispheres traced a second time from a differently cropped mosaic without looking at the first trace; angular difference of the tangents along the line.

**Decision rules.**
- The fissure normal is a usable layer reference if the reliability check gives a median tangent difference below 10 deg.
- If so: arbors of CA1 and DG neurons are layer-perpendicular if their mean deviation from the fissure normal is clearly below 45 deg (random) with a bootstrap interval over sections excluding 45; they are then compared with the references. A reference is called wrong if its mean deviation from the fissure normal is above 35 deg in subfields where the arbors are layer-perpendicular; it is called usable if at or below 25 deg.
- If the arbors are not clearly perpendicular to the fissure normal in any subfield, the problem is the arbor estimator (a 2-D projection within 100 um of the soma), not the reference; no hippocampal layer-relative group test is then planned.
- If the arbors are perpendicular and a usable automatic reference exists, rerun the group tests with that reference on all sections (script 19 variant). If none exists, rerun them with the fissure-distance-map normal built from per-section traces only on the traced sections (low power, reported as such), or ask for the full trace set.

### Outcome of the tracing stage (2026-11-05): stopped after the development section

- **What was done:** scripts 22-24. Fissure traced by eye in both hemispheres of the development section `6_SNLsham_vetrino7_s004` (open fissure, bright arc); mosaics (clean and with somata) rendered for the first 6 drawn sections (`layer_trace/`, the draw of 20 sections, one per animal, is in `layer_trace/sections.csv`).
- **What was not done:** the 6 evaluation sections were not traced. In the BTZ sections the fissure is not an obvious bright arc; I could see dark neuropil bands, a pale stippled band (probably the granule layer) and tangential fibre tracts, and could not say with enough confidence which line is the fissure or the cell layer. Traces I cannot defend would give an answer that looks firmer than it is. The reliability check (second independent trace) was therefore also not done.
- **Development-section result** (2 hemispheres, 1,350 neurons within 1,500 um of the line and not at a line end, 1,152 with an arbor axis; deviation from the traced fissure normal, random = 45): atlas-shape normal CA1 20, DG 19, CA3 33, CA2 47 deg; arbor axis CA1 57, CA2 54, CA3 51, DG 49 (52 overall); neuropil grain 66; soma-cloud normal 41; pia normal 54. Arbor deviation rises with arbor coherence (50 deg at coherence <= 0.3, 62 deg above 0.7). If every trace error (up to 20 deg) favoured the arbors, CA1 would still be 38 deg and DG 31 deg.
- **Reading against the rules above:** rule 3 applies provisionally: arbors are not clearly perpendicular to the layer in any subfield of this section (DG not excluded under the 20-deg bound), and the atlas-shape normal is the one reference that tracks the traced direction in CA1 and DG. If reproduced on more sections the limit is the arbor estimator or what is detected as a neuron in the hippocampus (a guess to check: dark blobs in the tangential fibre tracts along the alveus and fissure, segmented as neurons), not the layer reference, and no layer-relative hippocampal group test is planned. One section is a development check, not a test.
- **Needed to settle it:** traces on more sections by someone who can identify the layers (the six prepared mosaics would do), and a look by eye at what the CA1 detections with tangential axes are.

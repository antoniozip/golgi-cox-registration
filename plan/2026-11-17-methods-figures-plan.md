# Methods figures: plan (2026-11-17)

Goal: six figures that explain the steps every result depends on, for the methods-and-results
report (`analysis-output/regions/2026-11-17--neurite-orientation--r01--methods-and-results.md`, §3).
They show the method on real data from one example section where possible, plus archive-wide
numbers where a step has a quality gate. No new analysis: the numbers come from existing outputs.

Example section: `9_MIAveh_vetrino6_s000` (MIA control, AP −1.0 mm, final stage elastic, tissue Dice
0.92, SSp-hl neurons on both sides, dorsal hippocampus present). Displayed dorsal up, image-left =
animal-left, as in the TIFF.

## Figures

| # | Step it explains | Panels | Data |
|---|---|---|---|
| M1 | Whole pipeline | flow from scan to statistics, with the number of sections, neurons and animals that survive each step | inventory, gate CSVs, report counts |
| M2 | Atlas registration and its gate | (a) section TIFF; (b) warped WHS parcels on the section, analysed regions filled; (c) tissue Dice of all 1,238 registered sections with the 0.80 gate; (d) which stage's transform was kept (the AP level is not refined in the archive runs, so an AP panel would be empty) | `slices/`, `v4/parcels/`, `analysis-output/waves/*_registration_gate.csv` |
| M3 | Neuron segmentation at full resolution | one ~350 µm crop of SSp-hl L5: (a) one focal plane; (b) minimum projection over 20 planes (why 2D merging fails); (c) detected somata and neurite mask; (d) neurons after geodesic 3D assignment | CZI scene read through `neurites.czi_io`, `neurites.soma/neurite/assign` |
| M4 | Arbor axis and the reference frame | (a) section map: pial surface (outer + interhemispheric), distance-to-pia isolines, relative-depth layer bands in cortex that passes the thickness check; (b) one neuron: skeleton within 100 µm, principal axis, pia normal, deviation θ; (c) the crop of M3 with every neuron's axis coloured by θ; (d) how θ is read: 0° radial, 90° tangential, 45° = random; (e) relative depth and the layer proxies | `neurites.inputs.load_section_inputs`, `neurites.orientation.local_axis`, M3 crop |
| M5 | Validation of the arbor axis (blind review) | (a–c) review examples rated Good / Acceptable / Wrong with drawn and estimated axes; (d) cumulative distribution of the axial difference per stratum against chance (uniform 0–90°); (e) ratings per stratum | `axis_review/axis_review_scores.json`, `items_meta.json`, QA label images |
| M6 | Statistical unit and test | (a) nesting: neurons → sections → animal → arm, with the variance shares of the mixed model; (b) primary endpoint per animal in MIA; (c) the exact permutation distribution of all 1,716 relabellings with the observed difference and p | `/tmp/rel_depth_hemi.pkl` (cache of script 6), `config/animals.yaml`, `mixed_model.txt` |

## Design rules

- Static PNG at 200 dpi plus PDF and SVG (text kept as text), white background, 7.2 in (two-column) width, sans-serif 8–9 pt,
  panel letters a, b, c ... in bold.
- Case/control colours as in the results figures: control `#0072B2`, case `#D55E00` (validated, CVD
  ΔE 21.9). Deviation colour scale: diverging, blue (radial, 0°) through neutral grey at 45° (random)
  to red (tangential, 90°), as in the existing orientation figures.
- Every image panel has a scale bar; no axis ticks on images.
- Each figure gets a caption in the report that says what to notice.

## Scripts and outputs

`analysis-output/regions/32_methods_fig_registration.py` (M2), `33_methods_fig_segmentation.py` (M3; reads
the CZI crop once and caches it in `/tmp/methods_fig_cache/crop.npz`), `34_methods_fig_reference.py` (M4, from that cache),
`35_methods_fig_validation.py` (M5), `36_methods_fig_statistics.py` (M6), `37_methods_fig_pipeline.py` (M1), shared style in
`methods_fig_common.py`. Outputs in `analysis-output/regions/figures/methods/`. Run from `neurites/`
with `uv run python`.

## Done when

All six figures render, are checked by eye for label collisions and scale, carry the numbers stated in
the report, and are embedded in §3 of the methods-and-results report with captions.

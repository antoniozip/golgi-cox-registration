---
type: results-report
date: 2026-11-17
experiment_line: neurite-orientation
round: 1
purpose: methods-and-results
status: active
source_artifacts:
  - analysis-output/regions/2026-11-04--neurite-orientation--r01--region-layer-hemisphere-analysis.md
  - analysis-output/regions/region_tests.csv
  - analysis-output/regions/layer_tests.csv
  - analysis-output/regions/thickness_tests.csv
  - analysis-output/regions/hemisphere_tests.csv
  - analysis-output/regions/mia_sensitivity.csv
  - analysis-output/regions/extended_regions_tests.csv
  - analysis-output/regions/hippocampus_qa_tests.csv
  - analysis-output/regions/neuron_count_tests.csv
  - analysis-output/regions/ap_adjusted_tests.csv
  - analysis-output/regions/leave_one_out.csv
  - analysis-output/regions/mixed_model.csv
  - analysis-output/regions/axis_review_summary.txt
  - analysis-output/regions/axis_review_by_group.txt
  - analysis-output/regions/ssp_subregions.txt
  - analysis-output/regions/ssp_subregion_tests.csv
  - analysis-output/regions/lateral_branches.csv
  - analysis-output/regions/lateral_branch_tests.csv
  - analysis-output/regions/lateral_branch_sensitivity.txt
  - analysis-output/regions/lateral_branch_checks.txt
  - analysis-output/regions/lateral_branches_cortex_tests.csv
  - analysis-output/regions/lateral_branches_cortex_animals.csv
  - analysis-output/regions/lateral_branches_cortex_checks.txt
  - analysis-output/inventory/archive_inventory.csv
  - analysis-output/waves/wave1_registration_gate.csv
  - analysis-output/waves/wave2_registration_gate.csv
  - analysis-output/waves/wave34_registration_gate.csv
linked_experiments:
  - plan/2026-12-15-lateral-branch-analysis-design.md
  - plan/2026-12-16-lateral-branches-other-cortex-plan.md
  - plan/2026-10-12-neurite-directionality-design.md
  - plan/2026-10-17-full-archive-coverage-plan.md
  - plan/2026-11-04-statistical-analysis-overview.md
  - plan/2026-11-05-hippocampus-orientation-plan.md
linked_results:
  - analysis-output/regions/2026-11-04--neurite-orientation--r01--region-layer-hemisphere-analysis.md
---

# Neurite Orientation / Round 1 / Methods and Results / 2026-11-17

This is the consolidated account of the methods and the current results of round 1. It replaces the round-1 report of 2026-11-04 as the document to read; that report stays the detailed log of every check, in the order the checks were made, and is cited here as "log §n". Except for the somatosensory subregions (§4.11, §4.12) and the branch-level analysis (§4.13, §4.14), which were added later, no new analysis was run for it; every number comes from the tables and outputs listed in the frontmatter. Not Obsidian-bound (no `.claude/project-memory/registry.yaml`), so no write-back was attempted.

## 1. Executive Summary

- **Question.** Does the direction of Golgi-Cox-stained neuronal arbors, measured relative to the pial surface, differ between injured or treated rats and their controls, in somatosensory, prefrontal and cingulate cortex, by cortical layer and by hemisphere?
- **Data.** 1,160 whole-brain coronal sections from 39 animals in four models, each section registered to the Waxholm Space (WHS) rat atlas and segmented into individual neurons: about 1.9 million cortical neurons in the analysed regions after the thickness check, and 103,000 hippocampal neurons. Inference uses 5–7 animals per arm in MIA, SNL and BTZ. CCI (1 animal per arm) is descriptive only, and SNI was discarded.
- **Highest-confidence result: no group difference.** None of the 1,426 case-versus-control tests survives correction for multiple comparisons. This covers four target regions, six further regions, each somatosensory subregion by layer and hemisphere, the hippocampus, neuron densities, layers and hemispheres. The pre-specified primary endpoint is null:
  - **What it measures:** SSp-hl layers 5+6, left minus right, case minus control.
  - **MIA:** −1.9°, p 0.64.
  - **SNL:** −4.2°, p 0.15.
  - **Robustness:** the result holds under a mixed model, adjustment for anterior-posterior level and exclusion of doubtful sections.
- **Branch-level directionality (SSp-hl, §4.13).** The smaller arborizations show no lateral preference on average: below L1 they point 35–40° from the pia normal, against 45° for random directions. No case-versus-control difference survives correction in any of the four measures: smaller-arbor direction, number and length of lateral branches, whole-arbor direction (smallest adjusted p 0.070, MIA deep layers, the same direction as θ).
- **Branch-level directionality, rest of the cortex (§4.14).** The same four measures in 25 more areas (373,032 neurons) show no difference that survives correction either: 45 of 1,368 tests have raw p < 0.05, fewer than chance, and the smallest adjusted p is 0.52. In ventral and ventrolateral orbital cortex the pia reference is wrong, so those two areas cannot be read.
- **What the design can see.** Only hemisphere differences of about 8° (SNL) to 11° (MIA) are detectable with 80 % power. The effects of interest are 4–6°.
- **The measurement works but is noisy.** In a blind review of 240 neurons the arbor-axis estimate lay a median 9.8° from an axis drawn by eye (14.6° in SSp-hl), with no detectable difference between arms. This noise lowers power but cannot create a group difference.
- **Two tentative patterns, neither an injury effect so far:**
  1. MIA cases are about 5° less radial than controls in deep SSp-hl and PL. The pattern is fragile: it keeps p < 0.05 in only 8 of 13 leave-one-animal-out runs.
  2. In ACA, left minus right differs between case and control by about −6° in the two right-injury models. The difference comes from the control arms, not the cases, and in the mixed model it drops to −3.9° with BH 0.073.
- **Decision.** Claim no group effect from these data. Keep the primary endpoint for new animals. Add sections (the held slides) and, above all, animals. Further exploratory slicing of the existing animals will not change the answer.

## 2. Experiment Identity and Decision Context

The line asks whether arbor orientation in cortex carries a trace of peripheral injury or treatment.

- **Earlier work and its limit:** per-parcel rank tests on 60+ parcels could not reach significance with 5–7 animals per arm. With 5 vs 5 animals the smallest possible exact p is 0.0079, and BH over 60 parcels needs about 0.001.
- **Round 1 (2026-11-04 to 2026-11-17):** narrowed the question to pre-specified regions set by the user (SSp, especially the hindlimb area SSp-hl, plus PL, ILA and ACA). It also added relative cortical depth and used the within-animal hemisphere contrast, because the injury is on one side.
- **Uncertainty to resolve:** whether these choices make a group difference detectable at the current number of animals.
- **Answer:** they do not. What changed during the round is the reason we are confident in that answer:
  - the null survives every robustness check (§5);
  - the measurement has been validated by eye (§3.10);
  - the limit is the number of animals, not neuron counts or analysis choices.

## 3. Setup and Evaluation Protocol (Methods)

![Pipeline from scan to test](figures/methods/m1_pipeline.png)

**Figure M1. The pipeline.** The six steps from scan to test, the settings that matter at each, and what survives each step (archive without SNI). The figures that show each step are named in the boxes.

### 3.1 Animals, models and arms

| Model | Side of injury or treatment | Affected hemisphere | Control procedure | Animals case / control | Sections case / control | Use |
|---|---|---|---|---|---|---|
| MIA | right hindlimb | left hemisphere | vehicle | 6 / 7 | 184 / 203 | inferential |
| SNL | right hindlimb | left hemisphere | sham surgery | 5 / 5 | 149 / 138 | inferential, limited |
| BTZ | bilateral | none (bilateral) | not stated | 7 / 7 | 182 / 218 | inferential; noise calibration for hemisphere contrasts |
| CCI | right hindlimb | left hemisphere | sham surgery | 1 / 1 | 43 / 43 | descriptive only |
| SNI | right hindlimb | – | – | – | – | discarded (CZI files only, no TIFF exports) |

- **Assignment.** Model and arm come from `config/animals.yaml`, which overrides the slide folder names.
- **Animals 5 and 12** carry slides in both MIA folders. They were assigned to the control arm by the majority of their slide names (user-accepted, 2026-11-04). The key MIA results were re-run with them excluded and with them as cases (§5, Figure 3).
- **Unit of replication.** The animal. Sections and neurons are summarised per animal before any test.
- **Hemisphere convention.** Image-left is animal-left on every slide (user, 2026-11-04). The left hemisphere is the affected side in MIA, SNL and CCI.

### 3.2 Tissue and imaging

- **Tissue.** Golgi-Cox-stained, 100 µm-thick coronal sections of whole brains (both hemispheres), several sections per slide (*vetrino*).
- **Full-resolution scans.** Each slide is one CZI file of 17–21 GB with one scene per section. A scene is a mosaic of about 240 camera tiles: 20 z-planes at 5 µm, 8-bit colour, 0.347 µm per pixel, about 41,000 × 30,000 pixels. Neuron segmentation reads the scenes at half resolution (0.694 µm per pixel).
- **Registration images.** Registration uses TIFF exports of the same scenes, downsampled 20-fold. Scene and TIFF are matched by footprint overlap: IoU ≥ 0.865 in the first 68 sections, and sections below 0.8 are flagged.

### 3.3 Inventory and coverage

| Folder | Slides | Animals | Sections available | Registered | Measured (neuron table) | Measured share |
|---|---|---|---|---|---|---|
| MIA | 63 | 9 | 340 | 221 | 207 | 61 % |
| MIA_veh | 66 | 8 | 312 | 195 | 180 | 58 % |
| SNL | 36 | 5 | 203 | 160 | 149 | 73 % |
| SNL_sham | 40 | 5 | 239 | 146 | 138 | 58 % |
| BTZ | 52 | 7 | 267 | 205 | 182 | 68 % |
| BTZ_veh | 53 | 7 | 280 | 225 | 218 | 78 % |
| CCI | 8 | 1 | 47 | 43 | 43 | 91 % |
| CCIsham | 8 | 1 | 48 | 43 | 43 | 90 % |
| **Total** | **326** | **41 (39 measured)** | **1,736** | **1,238** | **1,160** | **67 %** |

Counts are by slide folder; animals 5 and 12 appear in both MIA folders, which is why the folder counts differ from the arm counts of §3.1.

- **Excluded at registration:** 78 registered sections. 77 fail the registration gate (tissue Dice < 0.80, §3.4) and one (`6_SNLsham_vetrino6_s001`) has no detectable pial surface.
- **Never registered:** about 500 sections, on slides held out in `config_v4.yaml` (`exclude_slices`, 105 entries):
  - duplicate or rescanned slides awaiting the user's confirmation;
  - slides without an anterior-posterior (AP) starting level;
  - `3_MIA_vetrino8`, which is mis-sliced.

### 3.4 Registration to the Waxholm atlas (`pipeline_v4.py`, `config_v4.yaml`)

Each section's TIFF is registered to the WHS Sprague-Dawley rat atlas v4 (39 µm MRI, 222 labelled regions). The atlas label map is then warped onto the section. Version 4 replaces earlier pipelines whose fits were physically implausible: rotations of 136–178°, up to 2.4-fold anisotropic scale, and AP estimates that disagreed by more than 1 mm.

- **Pixel size** is measured, not taken from the files (the TIFFs carry no resolution). It comes from area conservation between the tissue mask and the atlas brain mask, and is pinned at 6.759 µm per pixel. Registration runs on a 10 µm working grid.
- **Orientation** is a fixed 90° multiple per batch, not a free parameter, which removes the 180° and mirror ambiguities.
- **AP level:**
  - *Prior per section:* the slide's starting level minus 0.1 mm per section. Starting levels come from a similarity scan for frontal slides and from atlas landmarks read by eye for the rest.
  - *No refinement:* the registration does not move the level (`ap_refinement_search_mm: 0`; the change is 0 in all 1,238 sections). Within one section spacing the similarity score is noise, so a search flipped between reruns.
  - *Accuracy:* the per-section AP is an estimate, accurate to about ±0.3–0.5 mm.
- **Stage 1:** a bounded similarity search (rotation ±16°, scale 0.8–1.25, translation ±1 mm) on normalised mutual information (NMI) of gradient features at 100 µm scale.
- **Stage 2:** a bounded affine fit (rotation ≤ 15°, scale 0.7–1.4, shear ≤ 10°), kept only if it improves NMI by at least 5 %.
- **Stage 3:** a B-spline elastic warp (300 µm control grid, displacement clamped at 150 µm, Jacobian determinant > 0.05 everywhere in tissue).
- **Stage acceptance:** each stage is kept only if it improves the fit; otherwise the previous transform is used.
- **Gate:** a section enters the neuron analysis if the Dice overlap between the warped atlas and the section's tissue mask is at least 0.80 (`analysis-output/waves/registration_gate.py`).
- **Parcel labels** in the histology frame are used for each neuron's region (§3.5). Neurons within 78 µm (2 atlas voxels) of a parcel boundary are flagged and excluded from the tests.

![Registration to the Waxholm atlas and the registration gate](figures/methods/m2_registration.png)

**Figure M2. Registration and its gate.** (a) Example section `9_MIAveh_vetrino6_s000` (MIA control, AP −1.0 mm). (b) WHS parcels after registration (kept stage B-spline, tissue Dice 0.92); white lines are parcel boundaries, filled regions are analysed regions present in this section. (c) Tissue Dice of all 1,238 registered sections: 1,161 pass the 0.80 gate. (d) Stage whose transform was kept: rigid 514, affine 44, B-spline 680 sections; 94 % pass the gate after a rigid or elastic fit and 86 % after an affine one.

### 3.5 Neuron detection and arbor segmentation (`neurites/` package)

Each section is processed in tiles: a 1 mm square core with a 300 µm halo. A neuron belongs to the tile whose core contains its soma, so it is counted once and never stitched across tiles.

1. **Stain density.** For each plane, darkness is the intensity below the bright background (the 90th percentile of the stack), scaled to 0–1.
2. **Somata.** A soma is a 3D dark blob:
   - each plane is thresholded at darkness 0.55 and opened with a disk of 6 µm radius, so thin processes drop out;
   - blobs must be connected across at least 2 planes;
   - the equivalent diameter must be at most 70 µm, with an axis ratio of at most 3.
   - Detected somata are 12–70 µm across (median about 19 µm in a sample section).
3. **Neurites.** For each plane, neurites are found with a ridge filter (Sato; scales 0.8 and 1.6 µm) on the darkness image. A pixel counts as neurite if:
   - the ridge response exceeds 40 % of the plane's 99.5th-percentile response (and an absolute floor of 0.06);
   - its darkness is above 0.12;
   - it belongs to a component at least 40 µm long.
4. **Assignment.** Each neurite voxel goes to the soma it reaches by the shortest path through the 3D neurite mask (geodesic, 26-connected), up to 300 µm. Neurites that cross in different planes therefore stay with different neurons. Neurons whose 2D projections overlap are placed in separate label images, so each arbor is analysed intact.
5. **Region.** Each soma's parcel is read from the warped atlas labels by scaling indices from scene to TIFF to the working grid.
6. **Outputs.** One row per neuron (`v4/neurites/<section>_neurons.csv`), plus per-tile QA label images and a per-section manifest. A section is complete when all tiles succeed; runs can resume after a failure. Per-section review images allow a visual check.

![Neuron segmentation on one crop](figures/methods/m3_segmentation.png)

**Figure M3. Neuron segmentation at full resolution.** A 347 µm crop of SSp-hl in the example section, 1.0–1.5 mm from the pia. (a) One focal plane (9 of 20). (b) Minimum projection over the 20 planes: arbors from different depths merge into one mesh, which is why assignment is done in 3D. (c) Detected somata (orange) and the neurite mask (dark). (d) Each neurite voxel assigned to the soma it reaches through the 3D mask, one colour per neuron (13 somata).

### 3.6 Reference frame: pia, depth and hemisphere

- **Pial surface:**
  - the tissue contour within 200 µm of the registered atlas brain surface, so cut edges, tears and ventricles drop out;
  - plus the interhemispheric surface. The atlas labels carry no side, so the midline is taken as the axis about which the registered labels are mirror-symmetric: for each row, the column with the best left-right label agreement within ±2.5 mm, fitted as a line or a quadratic. The axis is accepted only if the mean mirror agreement is ≥ 0.6. Open-fissure walls with a mirror partner are added.
  - Sections without an accepted midline use the outer pia only.
- **Pia direction** at a soma: the gradient of the distance map to the pial surface, so it follows local curvature. Orientation is set to missing more than 2,000 µm from the pia.
- **Relative cortical depth:** d_pia / (d_pia + distance to the nearest non-cortical tissue).
  - *Thickness check:* only neurons where this local cortical thickness is 1,200–2,600 µm are used, 62 % of cortical neurons.
  - *Layer bands:* proxies fixed before the results were seen: L1 0–0.10, L2/3 0.10–0.35, L4 0.35–0.50, L5 0.50–0.75, L6 0.75–1.0; ten equal deciles are used as well. They are not histological layers.
- **Hemisphere:** the side of the fitted midline. Neurons within 50 µm of it are excluded, and 49 sections without a fitted midline drop out of the hemisphere tests.

### 3.7 Arbor orientation, the main readout (`neurites.orientation.local_axis`)

1. **Local skeleton.** The neuron's own label is skeletonised within 100 µm of the soma; at least 20 skeleton pixels are required.
2. **Local direction.** At each skeleton pixel, the direction comes from the structure tensor of the label mask.
3. **Principal axis.** The doubled-angle mean of these directions gives the arbor's axis and its coherence (0 isotropic, 1 one direction).
4. **Readout.** `orient_dev_deg` is the axial angle between this axis and the pia normal: 0° means radial (perpendicular to the cortical surface), 90° tangential, and two random axes differ by 45° on average. Toward and away from the pia count as the same axis.
5. **Alternative readout, not used.** The `directionality-quantification` package's mean soma-to-arbor vector averages whole overlapping arbors and comes out close to random in dense neuropil. It is kept in the tables for comparison only.

![Reference frame and arbor-axis measure](figures/methods/m4_reference_and_axis.png)

**Figure M4. Reference frame and the arbor axis.** (a) Example section: pial surface (red: tissue edge near the atlas surface, plus the interhemispheric midline drawn through cortex), 0.5 mm isolines of distance to the pia, and the relative-depth layer bands in cortex that passes the thickness check. The box is the crop of b, c and Figure M3. (b) One neuron: its label (orange), the skeleton used (black, inside the dashed 100 µm circle), the principal axis (blue) and the direction to the pia; θ = 1°, a radial neuron. (c) Every neuron of the crop with an axis, coloured by θ; line length grows with coherence. (d) Colour key for θ. (e) Relative depth and the layer proxies.

**Hippocampus (log §5c–§5d).**

- **Why the pia reference fails here:** hippocampal pyramidal and granule arbors are expected perpendicular to their cell layer, not to the pia.
- **Orientation beyond 2 mm:** the same estimator was re-run on the stored QA label images, which gives an axis for 82 % of hippocampal neurons (34–50 % before). It agrees with the stored axis to a median of 0.39°.
- **References tested:**
  - the atlas parcel shape;
  - the soma cloud;
  - the local neuropil grain (the doubled-angle mean direction of neighbouring skeletons within 300 µm, which needs no registration);
  - in four sections, a layer line traced by hand along the hippocampal fissure.

### 3.8 Inclusion

A neuron enters a test if:

- it passes the thickness check (cortex only);
- it is not flagged near a parcel boundary;
- it has an orientation;
- for hemisphere tests, it lies more than 50 µm from the midline.

An animal enters a test cell with at least 20 such neurons in that cell (per side for left − right). A test needs at least 3 animals per arm.

### 3.9 Statistics

- **Animal means.** Each animal contributes the mean over its neurons in a test cell (region × depth band or layer, and side).
- **Case versus control:**
  - exact two-sided permutation test on animal means, enumerating all label assignments;
  - bootstrap 95 % confidence interval over animals (3,000 resamples, `default_rng(0)`);
  - standardised difference g with the pooled SD.
- **Hemisphere effects** are always the case-minus-control difference of (left − right), never a case-only left-right test. Both arms share a left-right offset (§4.6), which would bias a case-only test.
- **Multiplicity:** Benjamini-Hochberg (BH) within model × test family; 1,426 tests in all (§5).
- **Primary endpoint.** It was fixed after the exploratory looks, so it is confirmatory only for new animals:
  - *Measure:* per animal, mean `orient_dev_deg` of SSp-hl neurons at relative depth 0.50–1.0 (the L5+L6 proxy), left hemisphere minus right.
  - *Test:* case versus control, MIA and SNL separately, α 0.025 each.
  - *BTZ*, being bilateral, is a noise calibration.
- **Robustness checks on the nominal results (§5):**
  - roles of animals 5 and 12;
  - slide, tilt, single-animal and midline checks of the ACA contrast;
  - adjustment for AP level (within-animal slope);
  - leave-one-animal-out;
  - linear mixed models: `v ~ case + (1 | animal) + (1 | section)`, with side terms and an animal × side effect for left − right; REML, best of three optimisers, p from a t reference with animals − 2 degrees of freedom;
  - re-runs without the 11 sections whose midline is more than 1 mm from the tissue centre.
- **Power** comes from a normal approximation with the observed between-animal SD.

![Unit of replication and the exact permutation test](figures/methods/m6_statistics.png)

**Figure M6. Unit of replication and the test.** (a) Neurons are nested in sections, animals and arms. In the mixed models neurons carry 89 % of the variance, sections 9 % and animals 2 % (median over cells); every test uses one mean per animal. (b) Primary endpoint per MIA animal (θ left minus right, SSp-hl L5+L6); bars are arm means. (c) Exact permutation test: the case − control difference for all 1,716 ways of choosing 6 cases among the 13 animals; 1,092 are as or more extreme than the observed −1.9°, so p = 0.64.

### 3.10 Validation of the measurement

- **Geometry.** The pia deviation recomputed independently from the work-grid distance map matches the stored value for 990,075 cortical neurons (median difference 0.35°, r 0.993).
- **Blind review of the arbor axis** (`29_`–`31_*.py`, `axis_review/`):
  - *Sample:* 240 neurons, stratified (SSp-hl 60, PL/ILA/ACA 60, CA1, CA3, DG 40 each; 37 animals, 199 sections).
  - *Display:* the page hides animal, group and region.
  - *Procedure:* the rater draws the arbor axis first (or marks "no dominant axis" or "cannot judge"). The estimate is then revealed and rated Good, Acceptable or Wrong. One rater scored all 240.
- **Hippocampal layer traces.** Four sections, one per animal, traced by hand along the fissure (log §5f). No second independent trace was made, so trace reliability is not measured.

![Blind review of the arbor-axis estimate](figures/methods/m5_axis_validation.png)

**Figure M5. Validation of the arbor axis.** (a–c) SSp-hl neurons from the blind review, one typical item per rating (the one nearest its rating's median difference). The rater drew the axis (dashed) before the estimate (blue) was shown. Acceptable ratings had a median difference of 48° (13 neurons), so a rating reflects the rater's judgement of the arbor, not a fixed angle. (d) Cumulative distribution of the axial difference per stratum, 186 neurons with a drawn axis; the dotted line is chance (two random axes, uniform on 0–90°). (e) Ratings per stratum (number rated in brackets).

### 3.11 Deviations from the original design

- **Scope:** CCI and SNI dropped from inference.
- **Readout:** the package vector replaced by the local skeleton axis.
- **Tests:** per-parcel rank tests replaced by pre-specified regions and depth bands.
- **Mixed models:** used as a check, not as the main inference.
- **Primary endpoint:** chosen after exploration.

## 4. Main Findings (Results)

### 4.1 Arbors are radial in mid-cortex and turn tangential with depth

- **Depth profile:** the animal-mean deviation is 25–35° at relative depth 0.1–0.6 and rises to 50–60° in the deepest decile.
- **Consistency:** the same profile appears in all three models and in both arms, with case and control curves overlapping (Figure 1).
- **Variance:** most of it lies between neurons. Intraclass correlation is 0.01–0.06 with about 1,200 neurons per animal, a design effect of 6–28. The mixed models attribute 89 % of the variance to neurons, 9 % to sections and 2 % to animals.
- **Layer contrasts:** layer means correlate only 0.17–0.42 across animals, so within-animal contrasts between layers add little.

### 4.2 No case-versus-control difference survives correction

1,426 tests in eight families gave 17 raw p < 0.05. At the correction level used throughout (BH over a model's tests in a family), all have adjusted p ≥ 0.12. Two narrower corrections give lower values: MIA ACA left − right is 0.038 when corrected only across the six depth bands of ACA (0.17 over all hemisphere tests of the model), and SNL hippocampal left − right sits in a family of one test per model (0.46 over the model's 29 tests).

- **Cortical thickness:** does not differ by arm (p 0.25–0.91 in SSp-hl and PL). In the other somatosensory subregions one of 15 tests has raw p < 0.05 (MIA SSp-dz, adjusted 0.15; §4.12).
- **Neuron density:** does not differ by arm either (§4.8).

### 4.3 Primary endpoint: null in both models

| Model | Animals case / control | Case − control (permutation) | p | Mixed model | p |
|---|---|---|---|---|---|
| MIA | 6 / 7 | −1.9° (g −0.27) | 0.64 | −1.7° | 0.67 |
| SNL | 5 / 5 | −4.2° (g −1.05) | 0.15 | −4.1° | 0.12 |
| BTZ (calibration) | 7 / 7 | +1.4° | 0.79 | +1.6° | 0.74 |

- **SNL:** four of five cases are below zero (Figure 2). The shift is possible but not supported at 5 vs 5.
- **Power:** the between-animal SD of the left-right measure is about 7° in MIA and 4° in SNL. Detecting a 4° difference with 80 % power needs about 16 animals per arm in SNL and about 48 in MIA.

### 4.4 Tentative: MIA cases less radial in deep layers

- **Effect:**
  - SSp-hl L5+L6, both hemispheres: +5.2° (6 vs 7, g 1.40, p 0.030);
  - PL below L1: +5.6° (p 0.053);
  - not lateralised.
- **Robustness:**
  - same size with animals 5 and 12 excluded (+5.4°, p 0.041);
  - smaller when they are counted as cases (+4.2°, p 0.085);
  - +4.5° after AP adjustment (p 0.044);
  - +5.95° in the mixed model (p 0.022).
- **Fragility:**
  - keeps p < 0.05 in only 8 of 13 leave-one-animal-out runs;
  - BH-adjusted 0.16 within its own sensitivity table;
  - the same sign but smaller in M1 and M2 (+2.8°, +3.0°, n.s.) and in the other six somatosensory parcels (+1.1° to +3.8°, p ≥ 0.24; §4.12). All these regions come from the same 13 animals, so the agreement in sign is not independent replication;
  - absent in BTZ (−0.45°), opposite in SNL (−2.0°).

### 4.5 Tentative: an ACA left-right pattern carried by the control arms

**The contrast.** In ACA (Cg1+Cg2, below L1), case minus control of (left − right):

| Model | Difference | p | Note |
|---|---|---|---|
| MIA | −6.0° (g −1.66) | 0.006 | BH 0.038 across ACA's depth bands, 0.17 model-wide |
| SNL | −5.8° | 0.21 | |
| BTZ | +0.9° | 0.70 | |

**Robustness of the MIA contrast:**

- it keeps p < 0.05 with any one animal removed;
- it is unchanged after AP adjustment;
- it does not depend on slide composition, tilt in a lateral reference region, or distance from the midline (log §5b);
- in the mixed model it falls to −3.9° (p 0.012, BH 0.073).

**Where it comes from:**

- case arms sit at about −2.5° in all three models, as do the BTZ controls;
- the MIA and SNL controls are offset (+3.2° and +3.3°);
- the controls received vehicle (MIA) or sham surgery (SNL), so a lateralised effect of the right-sided control procedure fits as well as an injury effect, and chance is not excluded;
- in CCI (1 vs 1, descriptive) the sign reverses (+11.3°).

It is a hypothesis about the controls, not an injury effect.

### 4.6 A left-right offset exists in both arms

- **PL:** left minus right is +1.4° pooled over 32 animals (22 positive); +3.0° in MIA (9 of 12), +0.8° in SNL, +0.3° in BTZ.
- **SSp-hl:** −1.6° (11 of 37 positive), shrinking to −0.65° after matching depth.
- **Not explained** by distance from the midline, pia distance or depth sampling. This is why hemisphere effects are tested only as case − control.

### 4.7 Other regions: SSs, M1, M2 null

- **Both hemispheres:** 108 tests, none with raw p < 0.05 (smallest 0.19).
- **Left − right:** 18 tests, smallest p 0.091 (BTZ M1).
- **Thickness:** no difference.

### 4.8 Hippocampus: null, and the arbors are not layer-perpendicular

- **Group tests, full coverage:** with orientation for 82 % of 103,424 neurons and a registration-free neighbourhood reference, 87 tests give no difference after correction.
  - *Two nominal results, not reproduced elsewhere:* MIA DG alignment +6.9° (p 0.045, adjusted 0.23; not seen in SNL or BTZ) and SNL left − right grain alignment −3.6° (p 0.016, 0.46 over the model's tests).
  - *An earlier hit that did not replicate:* MIA CA3 (p 0.009) came from restricting to neurons within 2 mm of the pia; with all neurons it is p 0.25.
- **The layer reference:** the atlas shape tracks the hand-traced layer direction in CA1 and DG (8–20° from the traced normal in four sections) and is a usable reference there.
- **Arbor direction relative to the layer:**
  - 48–57° from the layer normal in CA1, CA3 and DG, at or beyond the random 45°, in every traced section;
  - bootstrap intervals all include 45° (CA1 50.3° [44.6, 55.1]).
- **What this rules out:** the blind review shows the estimate follows the arbor drawn by eye in the hippocampus (median 5.7–8.8°). The likelier limit is therefore what is detected as a neuron, or the arbors themselves (a 2D section, 100 µm window), not the estimator.
- **Consequence:** no layer-relative hippocampal group test is planned.

### 4.9 Neuron density: no difference

- **Data:** about 80 detected neurons per mm² in cortex, 54–69 in the hippocampus.
- **Tests:** 236 tests on density, density by layer, left-right ratio, share with an arbor and area coverage. No test survives correction (smallest adjusted p 0.15); the two raw hits are BTZ hippocampal left − right, where no effect is expected.
- **Detectable differences:** about 18–20 % in SSp-hl, 26–29 % for pooled cortex, 33–48 % in the hippocampus. Golgi-Cox density reflects impregnation as well as cell number, so it cannot show neuron loss.

### 4.10 Accuracy of the arbor axis (blind review)

| Stratum | Drawn axes | Good / Acceptable / Wrong | Median axial difference [95 % CI] | Within 20° | Within 35° |
|---|---|---|---|---|---|
| SSp-hl | 52 | 41 / 6 / 8 | 14.6° [10.4, 23.3] | 0.58 | 0.73 |
| PL / ILA / ACA | 46 | 35 / 7 / 15 | 9.3° [6.1, 15.0] | 0.72 | 0.74 |
| CA1 | 30 | 28 / 5 / 4 | 8.8° [6.1, 16.2] | 0.80 | 0.87 |
| CA3 | 32 | 30 / 3 / 3 | 7.5° [3.9, 19.8] | 0.66 | 0.91 |
| DG | 26 | 24 / 4 / 6 | 5.7° [4.2, 9.3] | 0.85 | 0.92 |
| All | 186 | | 9.8° [7.7, 12.4] | 0.70 | 0.81 |

- **Excluded from the table:** 20 neurons had no dominant axis and 34 could not be judged.
- **Cause tags (any rating):** "radial, no axis" 37 (an arbor without one dominant direction), "label misses processes" 24, merged neurons 9, fibre or streak 8, truncated arbor 6.
- **Medial cortex:** 26 % of ratings are Wrong, the highest share, so the ACA result rests on the weakest estimates.
- **By arm:** the share rated Wrong and the median error do not differ between arms in any model (smallest p 0.16 for Wrong ratings). The single nominal result, "no dominant axis" in SNL hippocampus (p 0.048 in about 21 uncorrected comparisons), is not interpreted.
- **Somatosensory coverage:** of the seven somatosensory parcels, only SSp-hl was sampled. The axial difference in the other six is not measured (§4.11).

### 4.11 Somatosensory subregions: the same depth profile, with a less radial L5 in the barrel field and trunk

θ in each of the seven WHS somatosensory parcels: the median over neurons after the thickness check, pooled over models and arms. This describes the anatomy and the measurement, not a group effect (0° radial, 45° random, 90° tangential). The last column compares L5 with SSp-hl within each animal: the median of the per-animal differences, and the number of animals in which the subregion is less radial.

| Subregion (WHS label) | Neurons | Animals | Median θ | L1 | L2/3 | L4 | L5 | L6 | L5 minus SSp-hl, within animals |
|---|---|---|---|---|---|---|---|---|---|
| SSp-hl (hindlimb) | 46,434 | 37 | 27.7° | 42.7 | 20.7 | 20.0 | 22.8 | 55.3 | – |
| SSp-fl (forelimb) | 123,904 | 37 | 25.7° | 48.9 | 22.9 | 19.3 | 22.5 | 51.9 | +0.3° (20 of 37) |
| SSp-f (face) | 191,865 | 37 | 29.0° | 52.7 | 21.6 | 21.4 | 28.2 | 47.8 | +6.5° (29 of 37) |
| SSp-dz (dysgranular zone) | 24,563 | 37 | 29.0° | 55.0 | 24.1 | 23.1 | 25.8 | 48.4 | +2.9° (26 of 37) |
| SSs (secondary) | 143,508 | 37 | 31.8° | 52.0 | 21.3 | 21.5 | 28.0 | 55.1 | +4.0° (28 of 37) |
| SSp-bf (barrel field) | 125,537 | 36 | 35.1° | 51.1 | 23.6 | 24.9 | 34.7 | 58.6 | +12.0° (35 of 36) |
| SSp-tr (trunk) | 25,923 | 34 | 41.9° | 55.1 | 20.4 | 25.4 | 36.5 | 63.3 | +11.9° (32 of 34) |

- **Same depth profile everywhere:** L2/3 and L4 are radial in all seven parcels (19–25°); L1 and L6 are at or beyond random (43–63°).
- **L5 is where the parcels differ:**
  - about 22° in the hindlimb and forelimb areas, 26–28° in SSp-f, SSp-dz and SSs, and 35–36° in the barrel field and trunk;
  - within animals, SSp-bf L5 is less radial than SSp-hl L5 in 35 of 36 animals and SSp-tr in 32 of 34 (sign test p < 0.001 for both);
  - L4 shows the same ordering, smaller (SSp-bf +6.3°, 28 of 36 animals).
- **L6 goes the other way in the face and dysgranular areas:** SSp-f is 8.2° more radial than SSp-hl (30 of 37 animals) and SSp-dz 5.2° (31 of 37).
- **Accuracy is measured only in SSp-hl:** median axial difference 14.6° (§4.10).
  - *Indirect evidence for the other parcels:* the stored coherence of the axis estimate has the same median in all seven (0.20–0.22). Among the reviewed SSp-hl neurons, the difference falls as coherence rises: 18.4° below 0.3 (34 neurons), 9.1° at 0.3–0.5 (12) and 4.0° above 0.5 (6), with coherence recomputed on the review labels.
  - *What this means:* nothing suggests that any parcel is measured worse than SSp-hl, but this is not a measurement.
- **Anatomy or artefact: untested.** Two artefacts could raise L5 θ:
  - the strong curvature of lateral cortex, which makes the pia direction less exact at L5 depth (barrel field);
  - a narrow parcel with many neurons near its edges (trunk).
- **Consequence for the group tests:** the "SSp (all)" family pools six parcels whose L5 θ differs by up to 12°. Animals with a different mix of parcels therefore differ for anatomical reasons, which adds noise to that family. The SSp-hl endpoint is not affected.

### 4.12 Somatosensory subregions: no case-versus-control difference

Each subregion was tested with the design used for SSs, M1 and M2 (script 15, §4.7):
- θ and the share of radial neurons (θ < 30°), both hemispheres: below L1, in each layer band and in L5+L6;
- left − right, case − control: below L1 and in L5+L6;
- cortical thickness (animal median).

SSp-fl, SSp-f, SSp-dz, SSp-bf and SSp-tr form a new family, with BH within model × family. SSp-hl and SSs were rerun with the same code as a check. They reproduce the published values exactly: the SSp-hl L5+L6 left − right is −1.88° (p 0.636) in MIA and −4.20° (p 0.151) in SNL.

| New family | Tests | Raw p < 0.05 | Smallest raw p | Smallest adjusted p |
|---|---|---|---|---|
| Both hemispheres, by layer, two measures | 174 | 2 | 0.020 | 0.88 |
| Left − right, case − control | 30 | 1 | 0.016 | 0.16 |
| Cortical thickness | 15 | 1 | 0.034 | 0.15 |
| **Total** | **219** | **4** | | |

Six of the 180 planned both-hemisphere tests could not be run: SSp-tr L2/3 and L4 in SNL, and L2/3 in BTZ, have fewer than 3 animals in one arm.

**L5+L6, case − control (°, exact p).** θ is the both-hemisphere readout; L − R is the primary-endpoint contrast. SSp-hl and SSs are reference rows (tested before).

| Subregion | MIA θ | MIA L − R | SNL θ | SNL L − R | BTZ θ | BTZ L − R |
|---|---|---|---|---|---|---|
| SSp-hl (ref.) | +5.2 (0.030) | −1.9 (0.64) | −2.0 (0.52) | −4.2 (0.15) | −0.5 (0.86) | +1.4 (0.79) |
| SSs (ref.) | +1.2 (0.61) | −1.8 (0.59) | +1.2 (0.29) | +3.0 (0.24) | −0.1 (0.96) | −0.7 (0.74) |
| SSp-fl | +1.2 (0.69) | −2.3 (0.53) | −0.3 (0.96) | −3.9 (0.42) | −1.8 (0.54) | +1.1 (0.65) |
| SSp-f | +1.4 (0.62) | +0.7 (0.79) | −2.5 (0.43) | +0.4 (0.90) | −2.3 (0.19) | −2.9 (0.12) |
| SSp-dz | +3.8 (0.25) | +1.3 (0.72) | −1.8 (0.49) | +1.6 (0.78) | −0.2 (0.94) | +1.0 (0.77) |
| SSp-bf | +1.1 (0.72) | −2.4 (0.47) | −3.3 (0.056) | −3.9 (0.12) | +0.5 (0.85) | −1.4 (0.66) |
| SSp-tr | +2.0 (0.53) | −4.0 (0.53) | −1.6 (0.77) | −4.0 (0.50) | +3.1 (0.46) | +3.0 (0.41) |

- **Nothing survives correction:** 4 of 219 tests have raw p < 0.05, fewer than the 11 expected by chance; the smallest adjusted p is 0.15.
- **The four nominal results do not form a pattern:**
  - *SNL SSp-bf, left − right below L1:* −4.2° (5 vs 4 animals, p 0.016, adjusted 0.16). In L5+L6 alone it is −3.9° (p 0.12).
  - *BTZ SSp-f L6:* cases are 4.4° more radial (p 0.020) with more radial neurons (p 0.030); adjusted 0.88 for both. No other layer or subregion in BTZ shows it.
  - *MIA SSp-dz thickness:* +350 µm (p 0.034, adjusted 0.15), with SSp-fl +419 µm (p 0.058). Both intervals are wide (bootstrap 28–764 µm for SSp-dz).
- **MIA deep layers (§4.4):** the L5+L6 difference is positive in all seven somatosensory parcels, but outside SSp-hl it is smaller (+1.1° to +3.8°) and p ≥ 0.24 throughout. The parcels share the same 13 animals, so this is one observation seen seven times, not seven replications.
- **SNL left − right:**
  - *where it is negative:* SSp-hl, SSp-fl, SSp-bf and SSp-tr (−3.9° to −4.2°);
  - *where it is near zero or positive:* SSp-f, SSp-dz and SSs;
  - *significance:* none of them is significant.
- **Power:** the 95 % intervals are typically 10–12° wide (median; range 6–21°), so they cannot resolve the 4–6° effects of interest, so the subregions add no power over SSp-hl. SSp-tr has the fewest animals; with 3 vs 3 animals (SNL left − right) the smallest attainable p is 0.10.
- **First round:** the earlier whole-region tests of these five subregions (absolute depth ≤ 2 mm, `region_tests.csv`) were also null (p ≥ 0.16).
- **Figure 4** shows the L5+L6 results with their intervals.

### 4.13 Branch-level directionality in SSp-hl: no case-versus-control difference

**Question.** The whole-neuron axis θ describes the main arbor. Do the smaller arborizations arise preferentially in lateral directions (at least 50° from the pia normal), and do cases differ from controls?

**Method** (script 41, `neurites/branches.py`; design and plan in `plan/2026-12-15-lateral-branch-analysis-*.md`):
- the neuron's own label inside the 100 µm disk is skeletonised, the soma disk is removed, and only skeleton connected to the soma ring is kept;
- terminal spurs under 8 µm are pruned (4 and 12 µm as sensitivity) and the skeleton is split at junctions into branches;
- lengths leave out the junction pixels, so heavily branched neurons are somewhat underestimated;
- the trunk is the longest path from the soma; every branch, trunk included, gets an axial angle to the pia normal;
- per neuron: number of branches, number of lateral branches (branches under 10 µm count toward length only), lateral length, lateral share of length, angle of all branches, angle of the smaller (non-trunk) branches;
- random directions give 44 % lateral. The primary readouts are the lateral share of length and the angle of the smaller arbors. Region and design match §4.4: SSp-hl, below L1 and deep L5+L6, both hemispheres and left − right, animal = unit, at least 20 neurons per animal.

![Branch-level method: branches of one neuron and the 50° rule](figures/methods/m4b_lateral_branches.png)

**Figure M4b. Branch-level measure.** (a) One neuron: its label (orange), the skeleton kept (black) and the pruned spurs (red). (b) Its branches, coloured by angle to the pia normal; the thicker line is the trunk. (c) Branches of 11 neurons in the crop of Figures M3 and M4. (d) Colour key and the 50° rule. (e) Lateral share of skeleton length in 36,353 SSp-hl neurons with at least three branches; orange, those with under 600 µm of skeleton.

**Data.** 46,434 SSp-hl neurons from 327 sections. The animal counts match §4.4 (MIA 6 vs 7, SNL 5 vs 5, BTZ 7 vs 7). The branch-based axis agrees with the stored θ within 10° for 64 % of neurons in the pilot, and within 4° (median) when the skeleton exceeds 600 µm. Neurons with under 200 µm of skeleton agree poorly, and 5 % have no skeleton in the window.

**Values of the four measures** (mean ± SD of animal means, both hemispheres, neurons with a traced skeleton; number of animals in brackets). Lateral means at least 50° from the pia normal; counts use branches of at least 10 µm:

| Model | Layers | Group | (a) Smaller-arbor angle (°) | (b) Lateral branches, of all branches | (c) Lateral length (µm) | (d) Whole-arbor angle (°) |
|---|---|---|---|---|---|---|
| MIA | below L1 | control (7) | 36.1 ± 2.6 | 10.5 ± 0.9 of 25.4 ± 2.0 | 311 ± 27 | 35.5 ± 3.1 |
| MIA | below L1 | case (6) | 39.5 ± 2.0 | 11.0 ± 1.6 of 25.4 ± 3.7 | 325 ± 48 | 38.8 ± 2.1 |
| MIA | L5+L6 | control (7) | 37.5 ± 2.8 | 11.5 ± 0.9 of 27.5 ± 2.2 | 344 ± 25 | 37.1 ± 3.2 |
| MIA | L5+L6 | case (6) | 42.6 ± 3.1 | 12.0 ± 1.9 of 26.5 ± 4.3 | 355 ± 56 | 42.2 ± 3.6 |
| SNL | below L1 | control (5) | 37.4 ± 3.9 | 12.1 ± 1.2 of 29.0 ± 1.5 | 356 ± 34 | 37.2 ± 4.2 |
| SNL | below L1 | case (5) | 35.5 ± 3.8 | 10.9 ± 1.7 of 27.0 ± 4.3 | 324 ± 51 | 35.3 ± 4.0 |
| SNL | L5+L6 | control (5) | 39.1 ± 3.8 | 13.3 ± 0.8 of 31.0 ± 0.9 | 392 ± 22 | 39.0 ± 4.5 |
| SNL | L5+L6 | case (5) | 36.7 ± 4.2 | 11.5 ± 1.7 of 28.0 ± 4.5 | 347 ± 50 | 36.5 ± 4.2 |
| BTZ | below L1 | control (7) | 35.6 ± 2.8 | 10.4 ± 1.7 of 25.4 ± 4.3 | 308 ± 48 | 35.3 ± 2.9 |
| BTZ | below L1 | case (7) | 35.2 ± 4.1 | 10.8 ± 1.2 of 26.7 ± 2.9 | 326 ± 36 | 34.8 ± 3.9 |
| BTZ | L5+L6 | control (7) | 38.3 ± 4.1 | 12.3 ± 1.1 of 29.1 ± 3.2 | 368 ± 31 | 38.1 ± 4.0 |
| BTZ | L5+L6 | case (7) | 37.9 ± 4.3 | 11.9 ± 1.4 of 28.4 ± 3.1 | 362 ± 39 | 37.7 ± 3.9 |

Counts and lengths compare groups measured in the same way; they are not anatomical values (see Limits).

| Family | Tests | Raw p < 0.05 | Smallest raw p | Smallest adjusted p |
|---|---|---|---|---|
| Primary (lateral share, smaller-arbor angle) | 24 | 3 | 0.011 | 0.087 |
| Secondary (branches, lateral branches, lateral length), traced neurons | 36 | 0 | 0.051 | 0.25 |
| Small arbors only (under 600 µm of skeleton), post hoc | 24 | 0 | 0.069 | 0.32 |
| Whole-arbor angle, traced neurons, post hoc | 12 | 1 | 0.017 | 0.070 |

**Findings.**
- **No lateral preference on average.** Below L1 the mean lateral share of length is 0.40–0.43 in every arm, just under the 0.44 expected for random directions. In deep L5+L6 it is 0.41–0.45; the MIA cases (0.453) are the only arm above 0.44, and 9 of 37 animals are. The smaller arbors point 35–43° from the pia normal, slightly more radial than random (45°).
- **Nothing survives correction.** All three primary hits are MIA, both hemispheres: deep L5+L6 smaller-arbor angle +5.1° (p 0.011), below-L1 smaller-arbor angle +3.4° (p 0.029) and deep L5+L6 lateral share +0.033 (p 0.033); the smallest adjusted p is 0.087. SNL and BTZ show nothing (p ≥ 0.18). No primary left − right test is near significance (p ≥ 0.18).
- **Same direction as §4.4.** In MIA the smaller arbors are more lateral, by about the same amount as the whole-neuron θ. This is one observation read two ways, not independent confirmation: across the 13 MIA-model animals the smaller-arbor angle and the stored θ correlate at r = 0.96, and with θ as a covariate the case effect falls from +5.1° to +1.3° and from +0.033 to +0.006.
- **Whole-arbor angle.** The axis of all branches together gives the same picture: MIA deep L5+L6 +5.1° (95 % CI 1.8 to 8.6, p 0.017, adjusted 0.070) and below L1 +3.3° (p 0.057, adjusted 0.11). SNL and BTZ show nothing (p ≥ 0.32), nor does any left − right test. This family was added after the first results were known, and it measures almost the same thing as θ (§4.4), so it is not new evidence.
- **Secondary and small-arbor families.** Neither has a raw hit. The secondary family uses only neurons with a traced skeleton, because a failed trace does not mean zero branches. This rule was set after the first run: with the 5 % untraced neurons counted as zero there were four raw hits (MIA left − right, SNL both hemispheres; smallest p 0.023, adjusted 0.15), so those hits depended on failed traces. The small-arbor family was added after the pilot showed merged labels, so it is not pre-specified.

**Sensitivity** (MIA deep L5+L6 primary tests). The smaller-arbor angle does not depend on the lateral threshold, so its first three rows are the same test. The lateral share keeps its sign but weakens at 60° (p 0.093). Script 45 recomputes every row:

| Variation | Smaller-arbor angle (p, adjusted) | Lateral share (p, adjusted) |
|---|---|---|
| Reference (50°, spur 8 µm) | +5.1° (0.011, 0.087) | +0.033 (0.033, 0.087) |
| Lateral from 45° | +5.1° (0.011, 0.089) | +0.032 (0.045, 0.12) |
| Lateral from 60° | +5.1° (0.011, 0.089) | +0.024 (0.093, 0.25) |
| Spur 4 µm | +4.8° (0.011, 0.089) | +0.029 (0.042, 0.11) |
| Spur 12 µm | +4.9° (0.010, 0.084) | +0.032 (0.040, 0.11) |
| Sample of 300 neurons per animal, 100 µm | +4.3° (0.033, 0.25) | +0.023 (0.11, 0.30) |
| Same sample, 250 µm | +4.7° (0.026, 0.21) | +0.021 (0.15, 0.40) |

- **Radius:** a 250 µm window was run on 11,100 neurons (300 from each of the 37 animals). It gives the same picture as 100 µm on the same neurons (lateral share r = 0.97, smaller-arbor angle r = 0.93). The higher p values in both sample rows come from using fewer neurons, not from the radius. The window adds only 12 % to the median skeleton length (588 to 660 µm), because neurites are assigned to the nearest soma: in a check of 264 neurons the label reached a median of 105 µm from the soma (90th percentile 193 µm), and none lay within 250 µm of a tile edge. Segmentation, not the window, therefore limits how far arbors are followed, and more distal branches remain untested.
- **Arbor length:** mean skeleton length does not differ detectably in MIA (case 784 µm, control 817 µm, p 0.60). With it as an animal-level covariate the effects are +4.8° (p 0.012) and +0.033 (p 0.033).
- **Whole-neuron θ:** with θ as the covariate nothing is left in MIA: +1.3° (p 0.24) and +0.006 (p 0.65). These p values come from residuals and are conservative when θ itself differs between arms.
- **Other regions:** §4.14.

**Limits.** Large labels are lattices of crossing neurites from several cells, so branch counts and lengths are not reliable for big neurons; the small-arbor family exists for this reason. About a third of the neurons have under 200 µm of skeleton, and 5 % have none and are left out. In 20 % of the 45,158 neurons below L1 the label image carries another neuron's label at the soma centre. These neurons are poorly traced (median skeleton 51 µm against 752 µm), but their share is similar in all arms (18–21 %), and without them the MIA result is the same (deep smaller-arbor angle +5.9°, p 0.009, adjusted 0.075; deep lateral share +0.030, p 0.041). The pia axis is rebuilt from the stored axis and θ, with the sign from the distance-to-pia gradient; on 15 random sections (1,659 neurons) it lies a median of 0.2° from that gradient, and over 10° away in 0.2 %. Refitting the direction over 400 µm of the same distance map (36 random sections, 5,114 neurons) moves it by more than 20° in 1.3 % or fewer of neurons in each layer below L1. In L1 the 46 µm grid is too coarse for neurons next to the pia, and L1 is excluded from every test here. Pruning is repeated, so it can shorten a real dendrite covered in short spurs: in 640 random neurons 1.7 % lost more than 10 µm of reach. Script 46 recomputes these checks and the label reach above.

### 4.14 Branch-level directionality in the rest of the cortex: no case-versus-control difference

**Question.** Do the four measures of §4.13 differ between cases and controls in any other cortical area?

**Method** (script 47; rules fixed before any result in `plan/2026-12-16-lateral-branches-other-cortex-plan.md`). Same extraction, bands, modes and tests as §4.13, in the 25 other areas of the pipeline's cortex mask. Auditory, perirhinal, postrhinal and entorhinal cortex have no segmented neurons. To keep the run feasible, at most 600 neurons per animal and area were drawn at random (seed 0): 373,032 neurons, 1,074 sections, 37 animals. This adds about 1° of sampling error, against 3–4° between animals in the well-sampled areas. BH runs within model × family over all areas together.

**Values below L1** (mean of animal means over all models and arms, ± SD between animals where given; traced neurons). Random directions give 45° and a share of 0.44:

| Area | Animals | Neurons | (a) Smaller-arbor angle (°) | (b) Lateral branches, of all | (c) Lateral length (µm) | Lateral share | (d) Whole-arbor angle (°) |
|---|---|---|---|---|---|---|---|
| SSp-fl | 37 | 22,200 | 33.3 ± 3.3 | 10.0 of 26.3 | 297 | 0.38 | 33.1 |
| SSp-f | 37 | 22,200 | 35.7 ± 3.0 | 10.6 of 26.4 | 315 | 0.40 | 35.3 |
| SSp-bf | 36 | 21,319 | 39.8 ± 3.5 | 11.2 of 26.5 | 328 | 0.42 | 39.6 |
| SSp-tr | 34 | 16,498 | 44.2 ± 4.9 | 11.6 of 25.3 | 342 | 0.46 | 43.9 |
| SSp-dz | 37 | 19,691 | 35.6 ± 3.5 | 9.9 of 25.6 | 295 | 0.39 | 35.2 |
| SSs | 37 | 22,200 | 38.7 ± 3.6 | 11.6 of 27.5 | 343 | 0.42 | 38.2 |
| M1 | 37 | 22,200 | 35.3 ± 3.5 | 9.9 of 25.1 | 296 | 0.40 | 34.9 |
| M2 | 37 | 22,194 | 36.9 ± 3.5 | 8.9 of 22.4 | 263 | 0.40 | 36.7 |
| PL | 32 | 18,334 | 32.8 ± 3.9 | 9.2 of 24.3 | 278 | 0.37 | 32.3 |
| ILA | 18 | 1,436 | 45.4 ± 12.5 | 9.6 of 20.7 | 293 | 0.45 | 45.2 |
| Cg1 | 37 | 20,968 | 39.7 ± 4.2 | 8.4 of 20.8 | 254 | 0.40 | 39.5 |
| Cg2 | 36 | 16,058 | 32.0 ± 5.7 | 7.8 of 21.8 | 241 | 0.37 | 31.5 |
| RSC dysgranular | 36 | 8,794 | 41.5 ± 4.4 | 6.8 of 16.5 | 207 | 0.41 | 41.3 |
| RSC granular † | 23 | 2,150 | 49.9 ± 9.3 | 6.3 of 12.2 | 200 | 0.54 | 50.2 |
| insular granular | 37 | 21,725 | 35.2 ± 4.0 | 10.6 of 27.2 | 313 | 0.39 | 34.8 |
| insular dysgranular | 37 | 20,476 | 34.2 ± 3.7 | 10.0 of 26.5 | 294 | 0.38 | 33.9 |
| insular agranular dorsal | 35 | 11,814 | 34.2 ± 6.4 | 9.6 of 25.5 | 283 | 0.38 | 33.9 |
| insular agranular ventral | 32 | 6,154 | 37.0 ± 8.9 | 11.7 of 30.0 | 348 | 0.40 | 36.9 |
| insular agranular posterior † | 37 | 7,975 | 41.7 ± 5.7 | 12.5 of 28.8 | 367 | 0.43 | 41.5 |
| orbital medial † | 27 | 3,119 | 43.0 ± 8.0 | 9.4 of 21.4 | 273 | 0.44 | 43.2 |
| orbital ventral ‡ | 30 | 16,539 | 57.0 ± 3.9 | 14.0 of 26.4 | 412 | 0.52 | 57.5 |
| orbital ventrolateral †‡ | 30 | 5,440 | 56.8 ± 4.7 | 15.6 of 29.3 | 459 | 0.52 | 57.5 |
| orbital lateral | 30 | 15,126 | 40.5 ± 4.7 | 12.0 of 29.5 | 350 | 0.42 | 40.5 |
| orbital dorsolateral | 30 | 16,468 | 34.4 ± 6.7 | 8.9 of 23.7 | 259 | 0.37 | 33.7 |
| frontal association | 24 | 11,954 | 32.1 ± 5.5 | 10.5 of 27.8 | 311 | 0.38 | 31.4 |

† Most neurons fail the thickness filter (9–35 % pass), so those measured may not represent the area. ‡ Wrong pia reference: the angles and lateral measures are not valid (see below).

| Family | Tests | Raw p < 0.05 | Smallest raw p | Smallest adjusted p | Untestable |
|---|---|---|---|---|---|
| Main (lateral share, smaller-arbor angle) | 546 | 17 | 0.016 | 0.79 | 54 |
| Further (lateral branches, lateral length, whole-arbor angle) | 822 | 28 | 0.008 | 0.52 | 78 |

![Case minus control in every cortical area](figures/fig6_cortex_branches.png)

**Figure 6. Case − control in every cortical area**, below L1, both hemispheres: smaller-arbor angle (a–c) and lateral share (d–f), with bootstrap 95 % intervals. Filled, raw p < 0.05; pale, areas marked † or ‡. SSp-hl (§4.13) is on top for reference.

**Findings.**
- **Nothing survives correction.** 45 of 1,368 tests (3.3 %) have raw p < 0.05, fewer than the 5 % expected with no effect, and the smallest adjusted p is 0.52.
- **No common direction.** The median case − control difference in the smaller-arbor angle over the areas is +0.4 to +0.6° in each model.
- **The MIA trend of SSp-hl and PL (§4.4) does not extend over the cortex.** In MIA PL the lateral share is higher in cases (+0.038, p 0.018, adjusted 0.79). PL was already part of that trend, so this is not new evidence.
- **The smallest p values** are SNL, 5 vs 5 animals: fewer and shorter lateral branches in deep Cg2, and a left − right difference in SSp-fl. Both sit at the smallest p this design can give (0.0079), so a single area at 5 vs 5 could not survive this correction whatever its effect.
- **Same anatomy as SSp-hl.** In most areas the smaller arbors point 32–42° from the pia normal, slightly more radial than random. Over animals they follow the stored θ (r = 0.87–0.99), so they add little to it.

**Ventral and ventrolateral orbital cortex: wrong reference** (script 48, post hoc). Their mean angle of 57° looks more tangential than random, but it is an artefact. In 91 % and 87 % of their neurons the pia normal is near horizontal, toward the medial wall, whereas these areas face the ventral surface. Measured from the image vertical, the arbors lie at 31°. No angle or lateral measure should be read in these two areas. Leaving out all areas marked † or ‡ changes nothing: 15 of 462 main and 25 of 696 further tests have raw p < 0.05, and the smallest adjusted p is 0.46. In the other areas that curve at the frontal pole or the midline the reference was not checked in detail.

**All tests with raw p < 0.05** (difference with bootstrap 95 % interval):

| Family | Model (animals) | Area | Layers | Mode | Measure | Case − control | p | Adjusted p |
|---|---|---|---|---|---|---|---|---|
| main | BTZ (5 vs 5) | insular agranular ventral | below L1 | left − right | smaller-arbor angle | -9.6° (-13.5 to -5.5) | 0.016 | 0.97 |
| main | BTZ (5 vs 5) | insular agranular ventral | L5+L6 | left − right | smaller-arbor angle | -10.5° (-14.8 to -5.9) | 0.016 | 0.97 |
| main | MIA (5 vs 7) | PL | below L1 | both hemispheres | lateral share | +0.038 (+0.011 to +0.068) | 0.018 | 0.79 |
| main | BTZ (6 vs 6) | PL | below L1 | both hemispheres | smaller-arbor angle | -3.6° (-5.6 to -1.3) | 0.022 | 0.97 |
| main | BTZ (7 vs 6) | RSC dysgranular | below L1 | left − right | lateral share | -0.081 (-0.152 to -0.022) | 0.026 | 0.97 |
| main | MIA (6 vs 4) | RSC dysgranular | below L1 | left − right | lateral share | -0.102 (-0.175 to -0.027) | 0.029 | 0.79 |
| main | SNL (4 vs 3) | orbital lateral | below L1 | left − right | smaller-arbor angle | +9.4° (+4.8 to +14.4) | 0.029 | 0.97 |
| main | SNL (4 vs 3) | orbital lateral | L5+L6 | left − right | smaller-arbor angle | +9.4° (+4.8 to +14.4) | 0.029 | 0.97 |
| main | SNL (4 vs 4) | frontal association | below L1 | left − right | lateral share | +0.064 (+0.014 to +0.134) | 0.029 | 0.97 |
| main | SNL (5 vs 5) | SSp-dz | below L1 | left − right | smaller-arbor angle | -7.1° (-12.4 to -2.0) | 0.032 | 0.97 |
| main | MIA (5 vs 7) | orbital ventral ‡ | L5+L6 | left − right | smaller-arbor angle | -5.3° (-9.5 to -1.0) | 0.037 | 0.79 |
| main | BTZ (5 vs 6) | insular agranular dorsal | L5+L6 | left − right | smaller-arbor angle | -10.9° (-21.2 to -2.5) | 0.039 | 0.97 |
| main | MIA (6 vs 7) | Cg1 | below L1 | left − right | lateral share | -0.062 (-0.111 to -0.019) | 0.039 | 0.79 |
| main | SNL (5 vs 4) | SSp-bf | below L1 | left − right | smaller-arbor angle | -4.4° (-6.9 to -1.8) | 0.040 | 0.97 |
| main | MIA (5 vs 7) | orbital ventral ‡ | below L1 | left − right | smaller-arbor angle | -5.3° (-9.4 to -1.0) | 0.040 | 0.79 |
| main | BTZ (6 vs 5) | orbital dorsolateral | below L1 | left − right | smaller-arbor angle | -8.9° (-15.2 to -2.1) | 0.041 | 0.97 |
| main | MIA (6 vs 6) | SSp-bf | below L1 | both hemispheres | lateral share | +0.027 (+0.005 to +0.050) | 0.050 | 0.79 |
| further | SNL (5 vs 5) | Cg2 | L5+L6 | both hemispheres | lateral branches | -3.3 (-4.6 to -1.9) | 0.008 | 0.52 |
| further | SNL (5 vs 5) | Cg2 | L5+L6 | both hemispheres | lateral length | -88 µm (-122 to -51) | 0.008 | 0.52 |
| further | SNL (5 vs 5) | SSp-fl | below L1 | left − right | lateral branches | +1.4 (+0.8 to +1.9) | 0.008 | 0.52 |
| further | SNL (5 vs 5) | SSp-fl | below L1 | left − right | lateral length | +34 µm (+20 to +48) | 0.008 | 0.52 |
| further | BTZ (6 vs 5) | orbital dorsolateral | below L1 | both hemispheres | lateral length | +64 µm (+24 to +110) | 0.017 | 1.00 |
| further | BTZ (6 vs 5) | orbital dorsolateral | below L1 | both hemispheres | lateral branches | +2.2 (+0.8 to +3.7) | 0.022 | 1.00 |
| further | BTZ (6 vs 5) | orbital dorsolateral | L5+L6 | both hemispheres | lateral branches | +2.1 (+0.7 to +3.7) | 0.024 | 1.00 |
| further | BTZ (5 vs 5) | insular agranular ventral | below L1 | left − right | whole-arbor angle | -8.2° (-11.8 to -4.0) | 0.024 | 1.00 |
| further | BTZ (5 vs 5) | insular agranular ventral | L5+L6 | left − right | whole-arbor angle | -9.0° (-13.0 to -4.5) | 0.024 | 1.00 |
| further | SNL (5 vs 4) | SSp-bf | below L1 | left − right | whole-arbor angle | -5.2° (-7.7 to -2.4) | 0.024 | 0.75 |
| further | BTZ (7 vs 6) | RSC dysgranular | below L1 | left − right | whole-arbor angle | -13.7° (-24.5 to -4.4) | 0.024 | 1.00 |
| further | BTZ (6 vs 5) | orbital dorsolateral | L5+L6 | both hemispheres | lateral length | +61 µm (+19 to +110) | 0.026 | 1.00 |
| further | SNL (4 vs 3) | orbital lateral | below L1 | left − right | whole-arbor angle | +9.3° (+5.5 to +13.7) | 0.029 | 0.75 |
| further | SNL (4 vs 3) | orbital lateral | L5+L6 | left − right | whole-arbor angle | +9.3° (+5.5 to +13.7) | 0.029 | 0.75 |
| further | SNL (4 vs 4) | frontal association | below L1 | both hemispheres | lateral length | +48 µm (+17 to +101) | 0.029 | 0.75 |
| further | SNL (4 vs 3) | insular agranular dorsal | L5+L6 | left − right | lateral branches | -2.7 (-4.4 to -1.0) | 0.029 | 0.75 |
| further | SNL (4 vs 3) | insular agranular dorsal | L5+L6 | left − right | lateral length | -80 µm (-129 to -34) | 0.029 | 0.75 |
| further | SNL (5 vs 5) | Cg2 | below L1 | both hemispheres | lateral length | -53 µm (-90 to -18) | 0.032 | 0.75 |
| further | MIA (5 vs 7) | orbital ventral ‡ | L5+L6 | left − right | whole-arbor angle | -5.9° (-10.4 to -1.1) | 0.033 | 0.88 |
| further | BTZ (7 vs 6) | RSC dysgranular | below L1 | left − right | lateral branches | -4.8 (-8.6 to -1.2) | 0.033 | 1.00 |
| further | MIA (5 vs 7) | orbital ventral ‡ | below L1 | left − right | whole-arbor angle | -6.1° (-10.6 to -1.2) | 0.035 | 0.88 |
| further | MIA (4 vs 6) | orbital medial † | below L1 | both hemispheres | whole-arbor angle | +10.1° (+3.3 to +16.1) | 0.038 | 0.88 |
| further | BTZ (7 vs 6) | RSC dysgranular | below L1 | left − right | lateral length | -137 µm (-255 to -31) | 0.043 | 1.00 |
| further | MIA (6 vs 7) | M2 | below L1 | both hemispheres | lateral branches | -0.9 (-1.5 to -0.2) | 0.043 | 0.88 |
| further | MIA (5 vs 7) | PL | below L1 | both hemispheres | whole-arbor angle | +5.3° (+0.6 to +10.1) | 0.043 | 0.88 |
| further | BTZ (6 vs 5) | orbital dorsolateral | below L1 | left − right | whole-arbor angle | -8.0° (-14.1 to -1.8) | 0.048 | 1.00 |
| further | BTZ (6 vs 5) | orbital dorsolateral | L5+L6 | left − right | lateral branches | -3.1 (-5.6 to -0.7) | 0.048 | 1.00 |
| further | SNL (5 vs 5) | Cg2 | below L1 | both hemispheres | lateral branches | -2.0 (-3.3 to -0.5) | 0.048 | 1.00 |

## 5. Statistical Validation

**Test families** (exact permutation on animal means; BH within model × family):

| Family | Tests | Raw p < 0.05 | Smallest raw p | Smallest adjusted p |
|---|---|---|---|---|
| Absolute depth bands, SSp/PL/ILA/ACA | 232 | 2 | 0.033 | 0.55 |
| Relative-depth layers and deciles | 354 | 1 | 0.014 | 0.14 |
| Hemisphere contrasts | 73 | 4 | 0.006 | 0.17 (model-wide) |
| Cortical thickness | 6 | 0 | 0.25 | – |
| SSs, M1, M2 and first-pass hippocampus | 219 | 2 | 0.009 | 0.12 |
| Hippocampus, full coverage | 87 | 2 | 0.016 | 0.016 in a one-test family (0.46 model-wide); otherwise ≥ 0.23 |
| Neuron numbers and densities | 236 | 2 | 0.016 | 0.15 |
| Somatosensory subregions by layer, left-right and thickness (§4.12) | 219 | 4 | 0.016 | 0.15 |
| **Total** | **1,426** | **17** | | |
| Branch-level directionality in SSp-hl (§4.13, separate family, not in the total) | 96 | 4 | 0.011 | 0.070 |
| Branch-level directionality in 25 other cortical areas (§4.14, separate families, not in the total) | 1,368 | 45 | 0.008 | 0.52 |

- **Hit rate:** 17 of 1,426 (1.2 %) is below the 5 % expected under no effect. The tests share animals and are strongly correlated, so this is not a formal calibration and BH within families is approximate. Still, there is no excess of hits.
- **Smallest attainable p:** 0.0079 at 5 vs 5 animals and 0.0022 at 6 vs 6.

**Robustness of the results that matter** (effect in degrees, p):

| Result | Permutation | Excluding animals 5, 12 | AP-adjusted | Leave-one-out drops keeping p < 0.05 | Mixed model (p, BH) | Without 11 doubtful-midline sections |
|---|---|---|---|---|---|---|
| Primary, MIA | −1.9, 0.64 | −2.1, 0.65 | −2.2, 0.58 | – | −1.7, 0.67 | −2.1, 0.59 |
| Primary, SNL | −4.2, 0.15 | – | −4.3, 0.14 | – | −4.1, 0.12 | −4.0, 0.17 |
| MIA SSp-hl L5+L6, both sides | +5.2, 0.030 | +5.4, 0.041 | +4.5, 0.044 | 8 of 13 | +5.95, 0.022 (BH ≥ 0.05) | not re-run |
| MIA ACA left − right | −6.0, 0.006 (BH 0.17 model-wide) | −6.8, 0.004 | −6.0, 0.005 | 13 of 13 | −3.9, 0.012 (BH 0.073) | −6.1, 0.005 |

- **Mixed models:** 5 cells reach p < 0.05 in the mixed model and 5 in the permutation tests. Only the two MIA rows above are in both, and no cell survives BH in either. Effects agree in sign in 86 % of cells, with a median difference of 0.7°.
- **Leave-one-out:** no single dropped animal flips the sign of any nominal result.
- **AP:** the arms are balanced (case − control −0.20 to +0.40 mm, smallest p 0.18). Adjusting removes no earlier difference and adds no convincing new one.
- **Where the evidence is weak:**
  - The primary endpoint was not fixed blind.
  - The two tentative patterns were found by exploration.
  - The AP level is a slide prior.
  - The mixed model covers only the first-round layer and hemisphere cells. The midline re-runs cover scripts 7, 15 and 19, not 8, 9, 11 and 21.

## 6. Figure-by-Figure Interpretation

### Figure 1: arbor deviation by relative depth, SSp-hl (`figures/fig1_depth_profile_sspHL.png`)
![Arbor deviation by relative depth in SSp-hl, per arm](figures/fig1_depth_profile_sspHL.png)

- **Why it is shown:** it is the quantity every layer test is built on, with per-animal variation.
- **What to notice:** a shallow U, radial (25–35°) from 0.1 to 0.6 and rising to 50–60° in the deepest decile. Case and control curves overlap within their intervals in all three models. Intervals are wide at the pial end, where L1 has few neurons, and in SNL.
- **Supported:** the depth axis is meaningful and reproduces in three cohorts. MIA cases sit about 5° above controls from 0.6 downward, within overlapping intervals.
- **Implication:** layer-specific tests are worth running only in deep layers.

### Figure 2: primary endpoint per animal (`figures/fig2_primary_endpoint.png`)
![Primary endpoint: SSp-hl L5+L6 left minus right, per animal](figures/fig2_primary_endpoint.png)

- **Why it is shown:** it is the pre-specified test, with every animal visible.
- **What to notice:**
  - MIA arms overlap fully;
  - in SNL four of five cases are below zero (mean −6.1°) against controls near −1.9°;
  - BTZ has one control near −23°.
- **Supported:** no detectable difference in MIA. In SNL the shift is possible but not established at 5 vs 5 (p 0.15).
- **Implication:** keep this endpoint for new SNL and MIA animals; at this power it can be called neither positive nor negative.

### Figure 3: MIA sensitivity to animals 5 and 12 (`figures/fig3_mia_sensitivity.png`)
![MIA sensitivity to the roles of animals 5 and 12](figures/fig3_mia_sensitivity.png)

- **Why it is shown:** two animals' roles were assigned by name majority, and this checks whether that drives any MIA result.
- **What to notice:** the three scenarios track each other in every row. The deep-layer intervals lie mostly above zero, and all hemisphere-contrast intervals straddle zero.
- **Supported:** no MIA conclusion depends on those two animals.
- **Implication:** the role question is not the bottleneck; sample size is.

### Figure 4: somatosensory subregions, case − control (`figures/fig4_ssp_subregion_tests.png`)
![Somatosensory subregions: case minus control in L5+L6, both hemispheres and left minus right](figures/fig4_ssp_subregion_tests.png)

- **Why it is shown:** it places each somatosensory subregion beside SSp-hl and SSs, the two parcels tested before (grey band), for the two readouts of the primary analysis: L5+L6 θ in both hemispheres (top) and the L5+L6 left − right contrast (bottom).
- **What to notice:**
  - only one point is filled (raw p < 0.05): SSp-hl in MIA, the deep-layer trend of §4.4;
  - in MIA all seven top-row points lie right of zero, by smaller amounts outside SSp-hl;
  - SNL SSp-bf has bootstrap intervals that just exclude zero in both rows, while its exact p values are 0.056 and 0.12. With 4–5 animals per arm the percentile bootstrap is too narrow, and the exact test is the one to read.
- **Supported:** no somatosensory subregion shows a case-versus-control difference at 5–7 animals per arm.
- **Implication:** SSp-hl stays the primary region. No other subregion offers a stronger signal to switch to.

### Figure 5: branch-level readouts in SSp-hl (`figures/fig5_lateral_branches.png`)
![Lateral share of length and smaller-arbor angle by model and arm in SSp-hl](figures/fig5_lateral_branches.png)

- **Why it is shown:** it gives the animal-level data behind §4.13 for the two primary readouts, below L1 and in deep L5+L6, with the random-direction reference (0.44 and 45°), and the case − control differences with bootstrap 95 % intervals for both hemispheres and left − right.
- **What to notice:**
  - in MIA the case mean lies above the control mean in both bands and both readouts, with overlapping ranges;
  - every left − right interval includes zero;
  - SNL and BTZ show no separation, and SNL cases lie slightly below controls;
  - 73 of 74 animal means of the smaller-arbor angle lie below 45°; for the lateral share, 9 of 37 animals exceed 0.44 in deep L5+L6, 4 of them MIA cases.
- **Supported:** neither primary readout differs after correction (smallest adjusted p 0.087).
- **Implication:** the branch readouts add no evidence beyond θ; the MIA trend is the same weak signal, and arbor length does not account for it.
- **Companion figure:** Figure M4b (§4.13) explains the method (one neuron, its branches, the 50° rule), as M4 does for θ.

## 7. Failure Cases / Negative Results / Limitations

- **Power.** 5–7 animals per arm.
  - ILA has 3 or fewer animals per arm with enough neurons and is mostly untestable.
  - L1 and L2/3 also lack animals.
  - CCI is 1 vs 1.
- **Measurement noise.**
  - *Size:* the arbor axis is about 10° from an axis drawn by eye (14.6° in SSp-hl), with 15–26 % of cortical neurons rated Wrong.
  - *Rater:* one rater, so inter-rater reliability is unknown.
  - *Measurement limits:* the measurement is 2D, on 100 µm sections; arbors are truncated at the section faces, and glia are not separated from neurons.
- **Layers are proxies.** Fractional depth, with unknown shrinkage. Further stainings (Nissl, NeuN) cannot be made for this archive, so the bands cannot be checked against histological layers, and neuron loss cannot be tested.
- **Hippocampal layer reference.**
  - The traced reference rests on four sections from four animals, chosen because the fissure was visible.
  - Trace reliability was not measured (the user said on 2026-11-11 to assume it).
  - Why the hippocampal arbor axes are near random relative to the layer is unexplained. Fibre-like streaks are only 0.2–1.3 % of hippocampal detections, and removing them leaves the mean at 51°.
- **Midline.**
  - *How it is fitted:* hemisphere side and medial-wall pia rely on the fitted mirror axis, extended straight down.
  - *Known failure:* one section (`6_SNLsham_vetrino7_s005`) has it about 1.5 mm off.
  - *Unchecked:* ten more sections have it more than 1 mm from the tissue centre and have not been inspected.
  - *Effect on the tests:* excluding all eleven changes no conclusion.
  - *Exposure:* medial regions (PL, ILA, ACA) are the most exposed.
- **Slide and batch.** Case and control animals come from different slides. Cutting and staining batch per animal is not known, and vetrino index is only a proxy.
- **Anterior-posterior level.**
  - It is a slide prior plus 0.1 mm per section (±0.3–0.5 mm).
  - It is balanced between arms but not matched.
  - Where the PL and ILA slopes on AP are steep, they are poorly determined.
- **Missing sections.** About 29 % of available sections are not yet in the analysis: held or duplicate slides, plus 78 failures. Coverage is 58–78 % in the MIA, SNL and BTZ folders.
- **Selection and multiplicity.** The primary endpoint was chosen after exploration, and 1,426 correlated tests were run. Any single small p is expected by chance.
- **Branch-level analysis (§4.13, §4.14).**
  - *Other areas:* a sample of at most 600 neurons per animal and area; granular retrosplenial, posterior agranular insular, medial orbital and ventrolateral orbital cortex keep only 9–35 % of their neurons after the thickness filter. Correction over 25 areas leaves little power for any single one.
  - *Pia reference:* wrong in ventral and ventrolateral orbital cortex (§4.14), and not checked in detail in the other areas at the frontal pole.
  - *Scope:* only as far as the segmented label reaches (median about 105 µm from the soma), so distal sprouting cannot be excluded.
  - *Counts and lengths:* not anatomical values. Large labels mix crossing neurites of several cells, about a third of the neurons have under 200 µm of skeleton, and 5 % have none; in 20 % another neuron's label covers the soma centre.
  - *Independence:* the branch readouts follow the whole-neuron θ closely (r = 0.96 across MIA-model animals), so they do not count as separate evidence.
  - *Review:* the branch tracing was checked by eye on 40 pilot neurons, not scored blind.
- **Pseudo-replication:**
  - *Main analysis:* avoided by animal means, which weight animals, not neurons.
  - *Section clustering:* modelled only as a check, and only for the first-round cells.

## 8. What Changed Our Belief

- **Strengthened:**
  - Arbor orientation is structured by depth and the measure reproduces across cohorts.
  - The arbor-axis estimate follows the arbor drawn by eye (median 9.8°).
  - Neuron numbers and region coverage do not differ by arm, so they do not confound the orientation results.
  - The null result does not depend on the test (permutation or mixed model), on AP, on single animals or on doubtful sections.
  - It holds in every somatosensory subregion taken separately (§4.12), and for the branch-level measures across the rest of the cortex (§4.14).
- **Weakened:**
  - the expectation that a modest group effect on arbor orientation would be visible with 5–7 animals per arm;
  - within-animal layer contrasts;
  - per-neuron or per-parcel statistics;
  - the MIA CA3 hippocampal hit (did not replicate);
  - the ACA contrast as an injury signal (it sits in the controls and weakens in the mixed model).
- **Still unresolved:**
  - (a) the MIA deep-layer trend;
  - (b) what the ACA control-arm offset reflects: the control procedure, the cohort, or chance;
  - (c) the cause of the left-right offset in PL;
  - (d) why hippocampal arbors are not layer-perpendicular: the detections or the arbors themselves, now that the estimator is unlikely to be the cause;
  - (e) whether the ten unchecked sections have displaced midlines;
  - (f) whether the less radial L5 in the barrel field and trunk (§4.11) is anatomy or an artefact of the reference or the estimator.

## 9. Next Actions

- **Stop:**
  - per-parcel rank tests as the main inference;
  - case-only left-right tests;
  - reading single-layer p values;
  - further exploratory slicing of the existing animals.
- **Continue:**
  - the primary endpoint on new animals, with α 0.025 each for MIA and SNL. It is SSp-hl L5+L6, left − right, case − control.
  - a larger cohort, SNL first, which has the smaller between-animal SD;
  - staging the held slides, once the user supplies their AP levels and confirms the duplicates (about 500 sections, through the existing registration and neurite scripts).
- **Test next:**
  1. the ACA contrast against cutting batch and the control procedure (needs batch records and, ideally, uninjured animals from the same cohorts);
  2. the ten sections whose midline is more than 1 mm from the tissue centre (`midline_check.txt`);
  3. more hippocampal traces, ideally by someone who can identify the layers, with an independent repeat to measure reliability;
  4. a second rater on the arbor-axis review page, same items, for inter-rater agreement;
  5. a review batch of about 40 neurons each from SSp-bf, SSp-tr and SSs on the same page (`29_`), to measure the axial difference outside SSp-hl and tell whether their less radial L5 is anatomy or measurement (§4.11).
- **Optional:** improve the estimator in SSp-hl, the region with the largest error, where arbors without a dominant axis and labels that miss processes are the main failure causes.
- **Not possible with this archive:** checking layer bands against cytoarchitecture, and counting NeuN- or Nissl-stained neurons.
- **Promote to a durable result:** "No detectable case-versus-control difference in arbor orientation in SSp, PL, ILA, ACA, SSs, M1, M2 or the hippocampus, nor in stained-neuron density, at 5–7 animals per arm. Detectable effects are about 8–11° in the hemisphere contrast and 18–30 % in cortical density." Nothing is ready for manuscript-facing claims of an effect.
- **Decision needed from the user:** keep ACA left − right as a pre-registered injury endpoint or not. The contrast is in the controls. If it is kept, define it as control-arm ACA left − right against an uninjured or bilateral reference.

## 10. Artifact and Reproducibility Index

- **Detailed log of every check:** `2026-11-04--neurite-orientation--r01--region-layer-hemisphere-analysis.md` (and `.html`), §5–§5j. Its §10 lists the commit of each step.
- **Plans:** `plan/2026-10-12-neurite-directionality-design.md` (pipeline design and amendments), `plan/2026-10-17-full-archive-coverage-plan.md`, `plan/2026-11-04-statistical-analysis-overview.md`, `plan/2026-11-05-hippocampus-orientation-plan.md` (hippocampal decision rules, fixed before the results).
- **Configuration:** `config_v4.yaml` (registration and `neurites:` settings, `exclude_slices`, `exclude_groups`), `config/animals.yaml` (model and arm per animal).
- **Data:**
  - *Registration:* `v4/reports/*_report.json` and `v4/parcels/*_labels.tif`.
  - *Neurons:* `v4/neurites/<section>_neurons.csv` and `<section>_parcels.csv`.
  - *QA label images:* `v4/neurites/<section>/qa/*.npz`, about 420 GB, used by the hippocampal re-run.
- **Registration and gate:** `pipeline_v4.py`, `make_overlay.py`, `analysis-output/waves/registration_gate.py` and its wave CSVs.
- **Neuron pipeline:** `neurites/` (Python 3.12, `uv`), run with `uv run python -m neurites.batch`. The tests (`uv run pytest`) gave 157 passed and 1 skipped on 2026-11-17.
- **Analysis scripts** (`analysis-output/regions/`, run from `neurites/` with `uv run python`):

| Purpose | Scripts | Main outputs |
|---|---|---|
| Neuron tables, depth, hemisphere | `1_`, `2_`, `4_`, `6_` | caches in `/tmp` (`target_neurons.pkl`, `rel_depth.pkl`, `rel_depth_hemi.pkl`) |
| Region, layer, hemisphere tests | `3_`, `5_`, `7_` | `region_tests.csv`, `layer_tests.csv`, `thickness_tests.csv`, `hemisphere_tests.csv` |
| PL asymmetry, MIA sensitivity | `8_`, `9_` | `mia_sensitivity.csv` |
| Figures | `10_` | `figures/fig1–3` |
| ACA and CCI checks | `11_`, `13_` | `aca_confound_tests.txt`, `cci_aca_check.txt` |
| SSs, M1, M2, hippocampus | `14_`–`16_` | `extended_regions_tests.csv` |
| Hippocampus with full coverage | `17_`–`19_` | `orientation_qa_validation.txt`, `hippocampus_qa_tests.csv` |
| Neuron numbers | `20_`, `21_` | `neuron_count_tests.csv` |
| Layer tracing, midline, detection shapes | `22_`–`26_` | `layer_trace/`, `layer_trace_evaluation*.txt`, `midline_check.txt`, `detection_shapes.txt` |
| AP, leave-one-out, mixed models | `27_`, `28_`, `30_mixed_model.py` | `ap_adjusted_tests.csv`, `leave_one_out.csv`, `mixed_model.csv` (`uv run --with statsmodels`) |
| Blind axis review | `29_` (page), `30_axis_review_summary.py`, `31_` | `axis_review/`, `axis_review_summary.txt`, `axis_review_by_group.txt` |
| Somatosensory subregions | `39_ssp_subregions.py` | `ssp_subregions.txt`, `ssp_subregions.csv`, `ssp_subregions_within_animal.csv` |
| Somatosensory subregions, case vs control | `40_ssp_subregion_tests.py` | `ssp_subregion_tests.csv`, `ssp_subregion_tests.txt`, `figures/fig4_ssp_subregion_tests` (PNG, PDF, SVG) |
| Methods figures M1–M6 | `32_`–`37_methods_fig_*.py`, `methods_fig_common.py` (33 reads one CZI crop and caches it in `/tmp/methods_fig_cache/` for 34) | `figures/methods/m1–m6` (PNG, PDF, and SVG with editable text); plan `plan/2026-11-17-methods-figures-plan.md` |
| Branch-level directionality | `41_lateral_branches.py`, `42_lateral_branch_tests.py`, `43_methods_fig_lateral_branches.py`, `44_fig5_lateral_branches.py`, `45_lateral_branch_sensitivity.py`, `46_lateral_branch_checks.py`; `neurites/src/neurites/branches.py`, `permtest.py` | `lateral_branches.csv` (46,434 neurons), `lateral_branches_spur4/12.csv` and `lateral_branches_r250_sample.csv` (not in git; rebuilt with `41 --archive --spur 4 --out …` or `--spur 12`, and `45 --extract`), `lateral_branch_tests.csv/.txt`, `lateral_branch_sensitivity.csv/.txt`, `lateral_branch_checks.txt`, `lateral_branches_pilot.*`, `figures/fig5_lateral_branches`, `figures/methods/m4b_lateral_branches` (PNG, PDF, SVG) |
| Branch-level directionality, other cortical areas | `47_lateral_branches_cortex.py`, `48_cortex_branch_checks.py`, `49_fig6_cortex_branches.py`; depth table for the areas script 6 leaves out: `6_` with `HEMI_IDS` (command in script 47) | `lateral_branches_cortex.csv.gz` (373,032 neurons), `lateral_branches_cortex_tests.csv`, `lateral_branches_cortex_animals.csv`, `lateral_branches_cortex.txt`, `lateral_branches_cortex_checks.txt`, `figures/fig6_cortex_branches` (PNG, PDF, SVG) |
| HTML | `12_build_html_report.py [report.md]` | self-contained HTML next to the report |

- **Caches.** The caches in `/tmp` are lost on reboot; scripts 1, 4, 6, 14 and 17 rebuild them (about 25–40 minutes each). Environment hooks for sensitivity re-runs are documented in the log §10.
- **Seeds.**
  - *Bootstrap:* `np.random.default_rng(0)`.
  - *Permutation tests:* exact (no seed), except script 31 above 16 animals (20,000 random permutations, `default_rng(0)`).
  - *Review sample:* drawn with seed 0 (`axisreview-seed0-n240`).

---
type: results-report
date: 2026-11-04
experiment_line: neurite-orientation
round: 1
purpose: region-layer-hemisphere-analysis
status: active
source_artifacts:
  - plan/2026-11-04-statistical-analysis-overview.md
  - analysis-output/regions/region_tests.csv
  - analysis-output/regions/layer_tests.csv
  - analysis-output/regions/thickness_tests.csv
  - analysis-output/regions/hemisphere_tests.csv
  - analysis-output/regions/mia_sensitivity.csv
  - analysis-output/regions/extended_regions_tests.csv
  - analysis-output/regions/hippocampus_qa_tests.csv
  - analysis-output/regions/neuron_count_tests.csv
  - analysis-output/regions/layer_trace_evaluation.txt
  - analysis-output/regions/layer_trace_evaluation_stage2.txt
  - analysis-output/regions/layer_trace_evaluation_all.txt
linked_experiments:
  - plan/2026-10-12-neurite-directionality-design.md
  - plan/2026-10-17-full-archive-coverage-plan.md
linked_results: []
---

# Neurite Orientation / Round 1 / Region-Layer-Hemisphere Analysis / 2026-11-04

Revised 2026-11-05 (§5f extended on 2026-11-11 to three traced sections, with a midline finding in one section): adds M2 to §5c and the new sections §5d (hippocampus, full orientation coverage), §5e (neuron numbers) and §5f (a hand-traced layer check in three sections); the test total is corrected to include the six first-round thickness comparisons (1,207, not 1,201). Not Obsidian-bound (no `.claude/project-memory/registry.yaml`): written as a local artifact next to the analysis bundle; no write-back attempted. The round number is a placeholder I chose (first statistical round on the full archive); normalise it if the project uses another convention. There is no separate `analysis-report.md`, `stats-appendix.md` or `figure-catalog.md`; the bundle is the CSV tables, the scripts (`1_`–`24_`), `plan/2026-11-04-statistical-analysis-overview.md`, `plan/2026-11-05-hippocampus-orientation-plan.md` and the three figures below.

## 1. Executive Summary

- **Tested:** whether Golgi-Cox arbors in the primary somatosensory cortex (SSp, hindlimb SSp-hl in particular, by cortical layer), prelimbic (PL), infralimbic (ILA) and anterior cingulate (ACA, Cg1+Cg2) differ in direction relative to the pia between case and control animals in three models: MIA, SNL (right-side injury; affected hemisphere = left) and BTZ (bilateral). CCI and SNI were dropped. An addendum (§5c) extends this to the secondary somatosensory cortex (SSs), primary and secondary motor cortex (M1, M2) and the hippocampal subfields; §5d redoes the hippocampus with orientations for every neuron and a registration-free reference; §5e compares neuron numbers and densities; §5f checks the hippocampal layer references against a hand-traced fissure in three sections.
- **Highest-confidence conclusion:** with 5–7 animals per arm, no case-vs-control difference survives multiple-comparison correction in any model, region, layer or hemisphere contrast. Of 1,207 exploratory tests (665 in SSp, PL, ILA and ACA, 6 of them thickness comparisons; 219 in SSs, M1, M2 and the hippocampus; 87 in the hippocampus with full orientation coverage; 236 on neuron numbers), 13 have raw p < 0.05, all with BH-adjusted p ≥ 0.12 within their family except one hippocampal left-right test whose family holds a single test per model (adjusted 0.46 over all tests of the model). Neuron density does not differ by arm either (§5e). This is absence of detectable effect at this power, not evidence of no effect: only differences of about 8° (SNL) to 11° (MIA) in a hemisphere contrast are detectable with 80 % power.
- **Pre-specified primary endpoint** (SSp-hl L5+L6, left minus right, case vs control): MIA −1.9° (p 0.64), SNL −4.2° (p 0.15). Not significant.
- **Two patterns worth testing in new animals, both tentative:** (a) MIA cases about 5° less radial in SSp-hl L5+L6 and PL, not lateralised; (b) in the two right-injury models, ACA left-minus-right differs by about −6° between case and control (MIA p 0.006, SNL p 0.21), absent in bilateral BTZ. Checks against slide, tilt, single-animal and midline artefacts (§5b) leave it standing, but it is carried by the control arms, not the cases, so it cannot be read as an injury effect. A descriptive check in CCI (1 vs 1 animals) shows the opposite sign (+11.3° case − sham), so the ACA contrast is not a consistent feature of right-injury models.
- **Decision this changes:** do not claim a group effect from these data; keep the primary endpoint for new animals and prioritise more animals and checks on the ACA contrast over further exploratory slicing.

## 2. Experiment Identity and Decision Context

Line: neurite directionality on the full Golgi-Cox archive (1,160 of 1,238 sections complete, registered to the WHS rat atlas; neuron arbors segmented per section). Earlier per-parcel rank tests could not reach significance with 5–7 animals per arm (smallest exact two-sided p: 5v5 0.0079, 6v6 0.0022, but 60+ parcels). This round asked a narrower question, set by the user: SSp (hindlimb and its layers), PL, ILA and ACA, with CCI discarded. Resolved uncertainty: whether focusing regions, using relative cortical depth and exploiting within-animal hemispheres makes group differences detectable. Answer so far: it does not at the current number of animals.

## 3. Setup and Evaluation Protocol

- **Controls:** MIA controls vehicle-treated ("veh" in slide names), SNL controls sham-operated ("sham"); what the BTZ controls received was not stated.
- **Subjects:** animal = replication unit. Animals per arm (case/control): MIA 6/7, BTZ 7/7, SNL 5/5 (animals 5 and 12 are controls by name majority, user accepted; sensitivity in §5). Sections of one animal and the ~1,200 neurons per animal are pooled to an animal mean.
- **Regions (WHS ids):** PL 405, ILA 413, Cg1 411, Cg2 10, SSp-hl 423 and the other SSp subregions (fl 417, face 420, bf 425, tr 429, dz 418), SSs 422, M1 408, M2 406, hippocampal CA1 98, CA2 97, CA3 95, DG 96. ACA = Cg1 + Cg2 (my definition).
- **Metrics:** `orient_dev_deg` = angle between the neuron's local skeleton axis and the pia normal, 0–90° (0 = radial, 90 = tangential); `frac_orthogonal` = share of neurons with deviation < 30°. Orientation is NaN beyond 2,000 µm from the pia.
- **Neuron filters:** thickness QC (pia-to-non-cortex distance 1,200–2,600 µm; keeps 62.3 % of neurons), not near a parcel boundary, orientation defined, at least 20 neurons per animal and cell.
- **Depth:** absolute distance from the pia (250 µm bands) and relative depth = d_pia / (d_pia + distance to the nearest non-cortical tissue). Layer bands are fractional-depth proxies fixed before looking at results: L1 0–0.10, L2/3 0.10–0.35, L4 0.35–0.50, L5 0.50–0.75, L6 0.75–1.0; plus ten equal deciles. They are not histological layers.
- **Hemisphere:** left/right of the fitted interhemispheric mirror axis (neurons within 50 µm excluded; 49 sections without a fitted axis drop out). Image-left = animal-left on every slide (user, 2026-11-04). Left = affected side for MIA and SNL.
- **Tests:** exact two-sided permutation test on animal means (case vs control), bootstrap 95 % CI (3,000 resamples), standardised difference g with pooled SD, Benjamini-Hochberg (BH) within model and family. Within-group left-vs-right: exact sign-flip test. Hemisphere effects are tested as the case-vs-control difference of (left − right), never case-only.
- **Deviations from the earlier protocol:** CCI/SNI dropped; no mixed models (statsmodels not installed; animal-mean permutation tests are used instead).

## 4. Main Findings

1. **Arbors are radial in the middle of the cortex and tangential deep.** Animal-mean deviation is about 25–35° at relative depth 0.1–0.6 and rises to about 50–60° in the deepest decile, in all three models and both arms (Figure 1). Case and control curves overlap.
2. **No difference by arm after correction** in the absolute-depth, relative-depth or hemisphere analyses (§5 table). Cortical thickness does not differ by arm (SSp-hl and PL, six comparisons, p 0.25–0.91).
3. **MIA deep-layer trend:** cases are less radial than controls in SSp-hl L5+L6 by +5.2° (95 % t-interval about 0.6 to 9.6, 6 vs 7 animals, g 1.40, exact p 0.030) and in PL by +5.6° (5 vs 7, g 1.29, p 0.053), both hemispheres pooled. Same sign and size when animals 5 and 12 are excluded (+5.4°, p 0.041) or relabelled as cases (+4.2°, p 0.085). BH-adjusted p 0.16 within the 11 tests of the sensitivity table alone, so well above that over all explored tests. Not seen in BTZ (−0.45°, 7 vs 7, p 0.86) and opposite in SNL (−2.0°, 5 vs 5, p 0.52), same measure.
4. **Primary endpoint** (SSp-hl L5+L6, left − right, case − control): MIA −1.9° (6 vs 7, g −0.27, p 0.64); SNL −4.2° (5 vs 5, g −1.05, p 0.15). BTZ (bilateral, a noise calibration) +1.4° (7 vs 7, p 0.79).
5. **ACA hemisphere pattern (exploratory):** case − control difference of (left − right) below L1 is −6.0° in MIA (g −1.66, p 0.006), −5.8° in SNL (g −0.95, p 0.21) and +0.9° in BTZ (p 0.70). In MIA it survives excluding animals 5 and 12 (−6.8°, p 0.004) and relabelling them (−5.8°, p 0.015). Case left−right is about −2.5° in MIA, SNL and BTZ alike; the difference comes from control animals, +3.2° (MIA) and +3.3° (SNL) versus −2.6° (BTZ).
6. **A left-right offset exists in both arms:** PL left − right pooled over 32 animals +1.4° (22 positive), MIA +3.0° (9 of 12), SNL +0.8°, BTZ +0.3°; SSp-hl −1.6° (11 of 37 positive) shrinking to −0.65° after matching depth. Not explained by distance from the midline, pia distance or depth sampling.
7. **Animal-level variance dominates:** intraclass correlation 0.01–0.06 with about 1,200 neurons per animal gives a design effect of 6–28 (15–75 effective neurons per animal). Layer means correlate only 0.17–0.42 across animals, so within-animal contrasts across layers add little.

## 5. Statistical Validation

| Family (table) | Tests | Raw p < 0.05 | Smallest raw p | Smallest adjusted p |
|---|---|---|---|---|
| Absolute depth bands (`region_tests.csv`) | 232 | 2 (one finding, two metrics: MIA PL 750–1000 µm) | 0.033 | 0.55 |
| Relative-depth layers and deciles (`layer_tests.csv`) | 354 | 1 (MIA SSp (all), deepest decile, diff +3.3°, g 1.68) | 0.014 | 0.14 |
| Hemisphere contrasts (`hemisphere_tests.csv`) | 73 | 4 (MIA ACA all layers 0.006; BTZ ACA L6 0.030; BTZ SSp-hl L4 0.044; SNL SSp-hl L6 0.048) | 0.006 | 0.17 (BH over the model's tests) |
| Thickness by arm (`thickness_tests.csv`) | 6 | 0 | 0.25 | – |

- **Expectation under no effect:** 665 tests at α 0.05 would give about 33 raw hits if independent; 7 observed. The tests are strongly correlated (nested depth bands, shared animals), so this is not a formal calibration, but there is no excess of hits. Two of the four raw hits in the hemisphere family come from BTZ, where no hemisphere effect is expected.
- **Adjustment rule:** BH within model × family for the region and layer tables. In `hemisphere_tests.csv` the column `bh_interaction` corrects only across the six bands within one region (smallest 0.038, MIA ACA); the model-wide BH over all hemisphere tests of the model is 0.17, which is the number quoted here.
- **Effect sizes and intervals:** differences are in degrees of deviation; g uses the pooled SD of animal means; CIs are bootstrap over animals (tables) or t-intervals (Figure 3). Minimum possible exact p is 0.0079 at 5 vs 5 and 0.0022 at 6 vs 6.
- **Power:** between-animal SD of the left − right measure is about 7° (MIA) and 4° (SNL). For 80 % power a 4° difference needs about 16 animals per arm in SNL and about 48 in MIA (normal approximation, two-sided 0.05).
- **Evidence boundary:** the primary endpoint was chosen after the exploratory looks (not blind); it is confirmatory only for new animals. The MIA deep-layer trend and the ACA pattern were found by exploration and are hypotheses.

MIA sensitivity to the roles of animals 5 and 12 (`mia_sensitivity.csv`; case − control, degrees, exact p):

| Test | As assigned (6 v 7) | Excluding 5, 12 (6 v 5) | 5, 12 as cases (8 v 5) |
|---|---|---|---|
| Primary: SSp-hl L5+L6 left − right | −1.9, 0.64 | −2.1, 0.65 | −1.8, 0.65 |
| SSp-hl L5+L6, both hemispheres | +5.2, 0.030 | +5.4, 0.041 | +4.2, 0.085 |
| PL below L1 | +5.6, 0.053 | +6.2, 0.063 | +5.0, 0.087 |
| ACA below L1, left − right (exploratory) | −6.0, 0.006 | −6.8, 0.004 | −5.8, 0.015 |
| SSp (all), ACA below L1, both hemispheres | 0.39, 0.97 | 0.70, 0.79 | 0.94, 0.58 |

The roles of animals 5 and 12 do not change any conclusion.

### 5b. ACA left − right: slide, batch and sham checks (`11_aca_confound_tests.py`, `aca_confound_tests.txt`)

Left − right deviation of ACA (Cg1+Cg2, below L1), degrees, animal means (n animals):

| Region | BTZ case | BTZ ctrl | MIA case | MIA ctrl | SNL case | SNL ctrl |
|---|---|---|---|---|---|---|
| ACA | −1.7 (7) | −2.6 (7) | −2.8 (6) | **+3.2 (7)** | −2.5 (5) | **+3.3 (5)** |
| Cg1 | −1.5 | −3.7 | −2.5 | +2.8 | +0.7 | +2.6 |
| Cg2 | −2.4 | −1.8 | −3.4 | +1.8 | −3.7 | +4.5 |
| PL | +2.3 | +0.3 | +4.8 | +3.5 | +1.8 | +0.5 |
| Lateral SSp and SSs (reference) | −0.6 | −0.5 | −1.9 | −1.6 | −2.3 | −1.7 |

- **Where the contrast comes from:** four of six groups sit at −1.7 to −2.8° (all three case arms and BTZ controls). Only the MIA and SNL control arms are offset, by +5.3° (p 0.005) and +5.5° (p 0.026) relative to all 14 BTZ animals (mean −2.2°, exact permutation); the MIA and SNL case arms do not differ from BTZ (−0.7°, p 0.71; −0.4°, p 0.88). The offset is present in both Cg1 and Cg2 and not in lateral cortex.
- **Reference-region tilt:** lateral SSp and SSs left − right shows no arm pattern, and ACA left − right is uncorrelated with it across animals (r 0.13 in MIA, −0.19 in SNL). Adjusting the ACA contrast for it leaves it unchanged: MIA −5.9° (p 0.017), SNL −6.3° (p 0.23), against −6.0° and −5.8° unadjusted.
- **Slide composition:** cases and controls have similar numbers of slides at each vetrino index (MIA 4/6, 3/4, 3/3, 6/7, 6/7, 6/6, 5/5 for vetrino 1–7; SNL 4/2, 3/3, 3/2, 5/5, 5/5, 4/4, 4/4). Within vetrino strata with enough neurons the sign is negative in 3 of 4 MIA strata (+3.7, −1.8, −5.3, −5.3 for vetrino 2–5, 3 to 7 animals per arm) and in all 4 SNL strata (−2.8, −3.2, −2.8, −9.8). Slide-to-slide SD of the contrast is 3.8° (MIA) and 4.8° (SNL), as large as the arm difference, so animal means rest on about 3 noisy slides each. Vetrino index may not correspond to cutting batch or anterior-posterior level; I could not test those.
- **Single animals:** dropping each MIA animal in turn keeps the contrast at −4.6 to −6.6° with p ≤ 0.016. Dropping each SNL animal gives −3.2 to −7.3° with p 0.15–0.44.
- **Midline fit:** in MIA the contrast grows with distance from the midline (−0.7°, −2.1°, −5.5° at 150–300, 300–600, >600 µm), not concentrated next to it; in SNL it is largest in the nearest bin (−11° at 150–300 µm, 4 vs 4 animals).
- **What the controls received (user, 2026-11-04):** MIA controls are vehicle-treated ("veh" in the slide names), SNL controls are sham-operated ("sham"). The same offset in two different right-sided control procedures, in two cohorts, is what a lateralised effect of the right-sided procedure would look like. A cohort or batch effect would shift both arms of a model, not one, unless case and control slides were processed in different batches (not known).
- **CCI as a third right-injury model (descriptive, 1 case vs 1 sham, `13_cci_aca_check.py`, `cci_aca_check.txt`):** the pattern reverses. ACA left − right is +2.8° in the CCI case (animal 50; slides +3.1°, bootstrap interval +0.9 to +4.5, 4 slides) and −8.5° in the CCI sham (animal 51; slides −6.7°, −9.0 to −4.5, 4 slides), a case − sham difference of +11.3° against −6.0° (MIA) and −5.8° (SNL). The CCI case sits at the 58th percentile of the MIA and SNL controls, the CCI sham below all 12 of them but within the range of other animals (BTZ controls down to −11.9°, SNL cases to −10.9°). PL shows the same split in CCI (+6.3° case, −4.3° sham), lateral SSp and SSs do not (−1.4°, −1.7°). Across 34 animals, ACA and PL left − right are barely correlated (r 0.16), so there is no shared medial-wall offset. With one animal per arm this is anecdotal, but it does not support either a consistent injury effect or a consistent control-procedure effect, and individual animals vary by ±10° in ACA left − right.
- **Still not separable with these data:** a control-procedure effect (the controls shifted) versus an injury effect (the cases shifted, with the naive baseline near +3°). The BTZ animals, whose manipulation is bilateral and so should not change left − right, sit at −2.2° in both arms, which favours the first reading, but BTZ is a different cohort and not uninjured. Chance also remains possible (the BTZ reference was chosen after seeing the data). Uninjured animals from the same cohorts would settle it.

### 5c. Addendum: SSs, M1 and the hippocampal subfields (`14_`–`16_*.py`, `extended_regions_tests.csv`, `extended_regions_tests.txt`)

Same animals, filters, exact permutation tests and BH rule as above (animal means, at least 20 neurons per cell, CCI and SNI excluded). M2 was added in a second pass (45 more tests). 219 tests (108 cortical both-hemisphere, 18 cortical left − right, 9 thickness, 84 hippocampal).

**SSs, M1 and M2 (cortex, valid with the pia reference).**
- Both hemispheres, whole region below L1 and relative-depth bands, two metrics: 108 tests, none with raw p < 0.05 (smallest raw p 0.19, adjusted 0.85). Left − right case − control: 18 tests, smallest p 0.091 (BTZ M1, where no effect is expected).
- Deep layers (L5+L6) case − control, degrees (p): MIA M1 +2.8 (0.34), M2 +3.0 (0.29), SSs +1.2 (0.61); SNL M1 +3.6 (0.39), M2 −0.7 (0.88), SSs +1.2 (0.29); BTZ M1 −0.2, M2 −1.1 and SSs −0.1 (0.94, 0.63, 0.96). Same sign as the MIA deep-layer trend in SSp-hl (+5°) in M1 and M2 but smaller and nowhere near significance; left − right in M2 is flat (MIA +0.4°, SNL −0.1°, BTZ 0.0°; p 0.92, 0.98, 0.99).
- Thickness by arm: no difference (p 0.12–0.94; SSs in MIA 1,793 vs 1,681 µm, p 0.117).
- Frame check of the new geometry code: the pia deviation recomputed from the work-grid distance map agrees with the stored value for 990,075 cortical neurons in SSs, M1 and M2 (median difference 0.35°, correlation 0.993).

**Hippocampus (CA1, CA2, CA3, DG), first pass: the pia-relative arbor orientation is not interpretable here (superseded by §5d for orientation).**
- **Coverage and selection:** an arbor orientation exists only for neurons within 2 mm of the pia: 34–50 % of hippocampal neurons, 49 % in sections where an interhemispheric axis was found and 17 % where not (the nearest pia is then the medial wall or the dorsal surface). Coverage differs by arm (BTZ 0.34 case vs 0.42 control; MIA 0.46 vs 0.50; SNL 0.47 vs 0.43), so any orientation comparison is open to selection bias.
- **The reference is not anatomical:** CA1 and CA3 pyramidal arbors are expected perpendicular to their cell layer, not to the pia. Mean deviation from the pia is 39–43° (random = 45°).
- **Two layer-based references did not recover a perpendicular preference:** the structure tensor of the atlas parcel mask (CA1 48.0°, CA2 49.4°, CA3 50.8°, DG 42.7°, 84 % of neurons with a reference) and the major axis of the soma cloud of the same subfield within 150 µm (CA1 48.8°, CA2 48.5°, CA3 47.9°, DG 46.9°; 25 % of neurons with a reference; 49–53° with coherence ≥ 0.5). Both are near the random 45° and slightly towards the layer, not the 20–30° expected for pyramidal neurons. Either the references are too coarse (atlas parcels, sparse Golgi somata), the hippocampal registration is not accurate enough, or arbors within 100 µm in a two-dimensional section are not perpendicular to the layer. I cannot tell which (§5f, a hand-traced check in three sections added later, points to the arbors), so no group comparison on layer-relative orientation is claimed; the soma-based reference was not used in any group test.
- **Reference-free metrics** (soma radius, arbor coherence; subfields with boundary neurons excluded and the pooled formation): 30 tests, none with raw p < 0.05, smallest p 0.058 (MIA DG soma radius +1.1 µm, g 1.28; adjusted 0.56).
- **Reference-dependent metrics, exploratory only:** pia, lamination-normal and midline-axis deviation, 42 tests, 2 with raw p < 0.05: MIA CA3 pia deviation −4.9° (6 vs 6 animals, g −1.87, p 0.009, adjusted 0.12) and BTZ DG lamination deviation −10.7° (6 vs 7, g −1.28, p 0.047, adjusted 0.40). Given the invalid reference and the selection problem I do not interpret them. Hemisphere contrasts (12 tests): smallest p 0.45 (reference-dependent) and 0.56 (reference-free).

**Decision implications.** Nothing in SSs, M1 or M2 changes the conclusion. The selection problem of the hippocampal first pass (orientation only within 2 mm of the pia) is removed in §5d, and the exploratory MIA CA3 hit above does not replicate there.

### 5d. Hippocampus with orientation for every neuron and a registration-free reference (`17_`–`19_*.py`, `orientation_qa_validation.txt`, `hippocampus_qa_tests.csv`, `hippocampus_qa_tests.txt`)

Plan and decision rules, written before the results: `plan/2026-11-05-hippocampus-orientation-plan.md`.

- **Orientation beyond 2 mm.** The pipeline computes each neuron's arbor orientation and only afterwards sets it to NaN beyond 2,000 µm from the pia. The composite neuron-label image saved in each tile's `qa/tile_*.npz` lets the same estimator (`neurites.orientation.local_axis`, skeleton within 100 µm of the soma) run again without reading the CZI or re-segmenting. Neurons that overlapped another neuron in xy can lose pixels there.
- **Reference from the images: the local neuropil grain.** Sparse Golgi-Cox staining hides the pyramidal layer and the earlier layer references were unusable, so the reference is the doubled-angle mean ridge direction of all other neurons' skeleton within 300 µm (Gaussian weights); its coherence is the resultant length. `dev_grain` is the axial deviation of a neuron's own axis from this grain (0 = aligned with its neighbourhood). It needs no atlas and no registration.
- **A join error caught on the way:** `soma_id` is unique only within a tile; my first join of two tables on `(section, soma_id)` multiplied the rows four-fold and attached pia and lamination normals to wrong neurons. Everything here uses `(section, tile, soma_id)` with a one-to-one check. The committed results of §5c never joined on `soma_id`.

**Validation (rules fixed beforehand).**
- *Composite versus stored axis* (44,682 hippocampal neurons that have both): median difference 0.39°, 90th percentile 12°, 88 % within 10° (small arbors 76 %, large arbors 98 %). Rule 1 (median below 5°) passed.
- *Coverage:* an arbor axis exists for 82 % of the 103,424 hippocampal neurons (CA1 79 %, CA2 80 %, CA3 82 %, DG 85 %), against 34–50 % before. By arm (case / control): BTZ 0.78 / 0.79, MIA 0.84 / 0.83, SNL 0.82 / 0.85. The depth-driven, arm-dependent selection is gone; what remains is the arbor-size criterion (at least 20 skeleton pixels), which is the same in both arms.
- *Grain in SSp-hl* (positive control: 36,200 neurons from every fourth section, 20,628 with a pia normal and thickness QC; the pia normal is the known layer normal there): mean deviation of the grain from the pia normal 31.2° (median 19°; random 45°), 25.8° at coherence 0.15–0.25, then back towards tangential (37° at 0.25–0.4, 61° above 0.4, the tangential fibre systems). Rule 2 gives a gate of grain coherence ≥ 0.10 (mean 29.5°, 15,576 neurons); it passes only narrowly (0.15 gives 30.0°).
- *Grain in the hippocampus:* deviation from the atlas-shape normal 49° (CA1), 53° (CA2), 53° (CA3), 41° (DG); from the pia normal 37–42°. Where the grain is coherent (≥ 0.4) it lies along the atlas layer direction (67° from the normal), as tangential fibre systems do. So the grain is not shown to track the cell-layer normal in the hippocampus: `dev_grain` is a neighbour-alignment measure (own arbor against local grain, mean 25–29° by subfield without the gate), not a "perpendicular to the layer" measure.

**Group tests** (87; animal means, at least 20 neurons per animal and cell, same permutation and BH rules, MIA and SNL cases against controls, BTZ as a bilateral calibration):

| Family | Tests | Raw p < 0.05 | Smallest raw p | Smallest BH-adjusted p |
|---|---|---|---|---|
| Grain-referenced (`dev_grain`, gate 0.10) | 15 | 1 | 0.045 | 0.23 |
| Reference-free (own arbor coherence, grain coherence, share with an arbor axis) | 45 | 0 | 0.104 | 0.82 |
| Pia-referenced, all depths (replication of the §5c hit) | 15 | 0 | 0.073 | 0.37 |
| Left − right, case − control (all three metric types) | 12 | 1 | 0.016 | 0.016 (0.46 over all 29 tests of the model) |

- **MIA DG alignment:** 29.2° in cases against 22.3° in controls (+6.9°, 6 vs 6 animals, g 1.43, p 0.045, adjusted 0.23, 0.88 over all 29 MIA tests). SNL DG +2.4° (p 0.50) and BTZ DG −2.7° (p 0.34) do not reproduce it. The pooled formation is flat: MIA −0.4° (p 0.76), SNL −0.7° (p 0.56), BTZ +0.5° (p 0.78), all about 22°.
- **The first-pass MIA CA3 hit does not replicate.** With orientations for all neurons the MIA CA3 pia-deviation difference is −2.5° (p 0.25, adjusted 0.61), against −4.9° (p 0.009) when only neurons within 2 mm of the pia were used, so that hit came from the selection or from chance.
- **Left − right:** SNL grain alignment −3.6° (g −1.90, 5 vs 5, p 0.016). That family holds one test per model, so the within-family adjustment is vacuous; over all 29 SNL tests it is 0.46. MIA goes the other way (+2.8°, p 0.15) and BTZ is flat (−0.5°, p 0.64); both injury models are right-sided, so I do not read the SNL value as an effect.

**Decision implications.** With full orientation coverage and a reference that needs no registration, the hippocampus shows no detectable group difference. A cell-layer-perpendicular endpoint still lacks a layer reference: the atlas shape, the soma cloud and the neuropil grain each fail to show a perpendicular preference. A hand-traced check on three sections (§5f) points the other way: the atlas shape tracks the layers in CA1 and DG (7–20° from the traced normal) and the arbors themselves are not layer-perpendicular (49–57°). It rests on three animals, on sections in which the fissure is visible, and on traces whose reliability was not measured; confirming it needs traces by someone who can identify the layers on more sections, or a stain that shows the cell layer.

### 5e. Neuron numbers and densities (`20_neuron_density.py`, `21_neuron_count_tests.py`, `neuron_count_tests.csv`, `neuron_count_tests.txt`)

Counts are detected somata (dark blobs of 8–20 µm, with or without a usable arbor), compared as density per mm² of parcel area. Area and counts use the same classes (hemisphere, relative-depth band, thickness QC 1,200–2,600 µm) on the registration work grid; the per-animal density is the sum of neurons over the sum of area across the animal's sections. Same animals, permutation tests and BH rule; left − right is the case − control difference of ln(density left / density right); BTZ is the bilateral calibration. 236 tests in five families: whole-region density, density by layer band (SSp-hl, PL, ILA, ACA), left-right ratio, share of neurons with an arbor, and parcel area per section as a coverage check.

**How many neurons.** About 1.9 million in the thickness-QC cortical bands of the target regions (1,074 sections) and 103,424 in the hippocampus. Per animal, median (range): SSp-hl about 2,300 (850–4,400) from 8–12 sections; PL 2,500–4,700 (500–9,700); ACA 3,500–5,000 (300–8,500); SSs 4,500–7,000 (2,300–12,100); M1 6,200–8,600 (2,800–12,800); M2 5,300–10,000 (1,300–15,900); hippocampus 2,200–3,900 (0–6,800; one animal has none and a few have almost no CA1 or DG); ILA 80–280 (1–314), only 3–5 animals per arm. Roughly 50–70 % of the cortical neurons carry a pipeline orientation. Every animal reaches 20 oriented neurons per hemisphere in SSp-hl, PL, ACA, SSs, M1 and M2; ILA reaches it in 0–3 animals per arm, and CA2 is marginal (3–6 of 5–7 animals per arm). Cortical density is about 80 neurons/mm² (pooled: MIA 82, SNL 76, BTZ 81); hippocampal 54–69/mm² (DG 31–53).

**Case versus control.**
- No test survives correction (smallest adjusted p 0.15). Two of 236 have raw p < 0.05, both BTZ hippocampal left − right (CA1 p 0.016, pooled formation p 0.018, adjusted 0.15), where no effect is expected.
- Whole-region density: smallest raw p 0.21. Pooled cortex (added after seeing consistent signs, so post hoc): case/control ratio MIA 0.98 (p 0.87), SNL 0.89 (p 0.31), BTZ 1.00 (p 1.00). SNL cases are 6–14 % lower in every cortical region except ILA (3–4 animals) and MIA cases 18–23 % lower in every hippocampal subfield (p 0.25–0.40); regions share the same animals, so these are not independent, and BTZ goes the other way in the hippocampus (+8 %).
- Layer bands: smallest raw p 0.057 (MIA PL L6, 3 vs 4 animals). In 5 of 12 MIA animals the deep PL bands have no area that passes the thickness QC, so PL deep-layer results rest on a subset that may differ in anterior-posterior level.
- Left − right: no case-vs-control difference in MIA or SNL (smallest raw p 0.06, MIA SSp-hl L5+L6, ratio +15 %). Share of neurons with an arbor: smallest p 0.23. Area per section does not differ by arm (smallest p 0.078), so region coverage is balanced.
- **What the design can see:** at 80 % power the detectable density difference is about 18–20 % in SSp-hl, 26–29 % for pooled cortex in MIA and SNL, 33–48 % in the hippocampus (MIA, SNL) and 40–49 % in PL and ACA (between-animal coefficient of variation 0.09–0.38).
- **Not a neuron count in the stereological sense:** Golgi-Cox stains a small random fraction of neurons, so density reflects impregnation as well as cell number, and these data cannot show neuron loss; that needs NeuN or Nissl counts.

### 5f. Hippocampal layer tracing: three sections (`22_`–`24_*.py`, `layer_trace/`, `layer_trace_evaluation.txt`, `layer_trace_evaluation_stage2.txt`, `layer_trace_evaluation_all.txt`)

Protocol and decision rules, written before any trace: `plan/2026-11-05-hippocampus-orientation-plan.md`, section "Layer tracing".

- **What can be traced.** Stitched minimum-projection mosaics of the QA tiles (about 2.8 µm per pixel, one image per hemisphere) show far more anatomy than a single tile. The unstained pyramidal and granule cell layers are still not visible, but the hippocampal fissure is where it is open (a bright arc, CA1 on one side and the dentate on the other), and the layers run parallel to it. I traced it by eye in both hemispheres of three sections (a model's reading of the image; waypoints in `layer_trace/traces.json`, overlays `*_trace.png`): `6_SNLsham_vetrino7_s004`, the section used to build the code (development section, traced first), and then `9_MIAveh_vetrino7_s002` (MIA control) and `35_BTZ_vetrino7_s004` (BTZ case), the two of the six drawn evaluation sections in which I could place a line with confidence. In both I followed the thin pale line between the inner dark band (CA1 side) and the dentate, which is where CA1 somata lie on one side and dentate somata on the other. The layer normal at a neuron is the normal of the traced line at the nearest point (tangent over ±150 µm); neurons farther than 1,500 µm or nearest to a line end are dropped.
- **What was not done.** Twenty sections were drawn for evaluation (one per animal, 3–4 per arm); the first six, one per arm, were rendered. Four of the six are not evaluated. `36_BTZveh_vetrino7_s002`, `46_MIA_vetrino7_s001` and `7_SNL_vetrino7_s002` were not traced: contrast is low or there is a large ventricle and dense dark bands, and I could see pale stippled bands (probably the granule layer), dark neuropil bands and fibre tracts but not which line was the fissure; a trace I cannot defend would look firmer than it is. `6_SNLsham_vetrino7_s005` was set aside because its midline and atlas registration are displaced (next bullet). So the SNL case, MIA case and BTZ control arms are not represented, the SNL control arm only by the development section, and the sections that were traced are those with a visible fissure, a selection I cannot show to be unrelated to arbor orientation. The plan's reliability check (a second independent trace) was not done: I have seen every trace I made, so a retrace by me would not be independent. The plan's fixed object was the fissure line; the 36/46/7 sections might still be usable if any layer-parallel band (granule layer, alveus edge) were accepted, since only the direction of the normal is used, but that would change the protocol and I did not do it.
- **A midline and registration problem in one drawn section (`6_SNLsham_vetrino7_s005`).** In its stitched mosaics the two hippocampi are mirror images about the dorsal midline structures at about x = 21,100–22,000 scene px (my reading of the image), but the table's `dx_um = 0` line (the interhemispheric midline of the tissue mask, a 138-pixel segment at the dorsal edge extended straight down) is at x = 17,540, about 1.5 mm to the left, and the registered atlas, which looks symmetric about that line in the overlay (a visual check), leaves 10 % of the tissue on the right without a label (0.5 % on the left). So the atlas is displaced about 1.5 mm in this section: 23–39 % of its 366 "right" hippocampal somata lie left of the visible midline, and the parcel labels on the right are shifted. In the six drawn sections the other five have the table midline at 0.50–0.51 of the scene width and no such asymmetry; of the 459 sections with a midline, this is the only one whose midline is more than 0.05 of the scene width left of the tissue centroid (26 sections are more than 0.07 to the right, not examined: asymmetric tissue gives that too). I have not looked at other sections' midlines beyond these summary numbers.
- **Result in the development section** (2 hemispheres, 1,350 neurons within range, 1,152 with an arbor axis; descriptive only). Deviation from the traced layer normal, mean degrees (n); 0 = perpendicular to the layer, random = 45:

| | arbor axis | atlas-shape normal | neuropil grain (coherence ≥ 0.10) | soma-cloud normal | pia normal |
|---|---|---|---|---|---|
| CA1 | 56.8 (325) | **20.2** (375) | 73.1 (180) | 38.9 (210) | 64.5 (375) |
| CA2 | 53.6 (92) | 46.7 (108) | 72.9 (51) | 46.1 (61) | 76.1 (108) |
| CA3 | 51.0 (340) | 33.4 (401) | 63.4 (210) | 53.7 (140) | 65.1 (401) |
| DG | 48.9 (395) | **18.7** (466) | 58.6 (173) | 36.2 (356) | 29.9 (466) |
| all | 52.1 (1,152) | 25.7 (1,350) | 65.7 (614) | 40.9 (767) | 53.6 (1,350) |

- **Two further sections** (`9_MIAveh_vetrino7_s002` and `35_BTZ_vetrino7_s004`, 4 hemispheres, 340 neurons within range, 292 with an arbor axis; `layer_trace_evaluation_stage2.txt`). Same columns:

| | arbor axis | atlas-shape normal | neuropil grain (coherence ≥ 0.10) | soma-cloud normal | pia normal |
|---|---|---|---|---|---|
| CA1 | 49.4 (159) | **10.8** (199) | 45.0 (132) | 44.8 (42) | 39.3 (199) |
| CA2 | 14.8 (4) | 22.6 (4) | 11.8 (4) | – | 18.2 (4) |
| CA3 | 48.6 (65) | **12.1** (70) | 29.7 (29) | 13.7 (13) | 28.8 (70) |
| DG | 52.1 (64) | **7.0** (67) | 52.4 (30) | – | 23.3 (67) |
| all | 49.4 (292) | 10.5 (340) | 43.2 (195) | 37.5 (55) | 33.7 (340) |

Mean over the four traces with a bootstrap interval: arbor 49.6° [43.6, 53.8], atlas shape 10.2° [8.8, 12.6]; per trace the arbor deviation is 53.9° and 40.2° in `35_BTZ` left and right and 50.6° and 53.6° in `9_MIAveh` left and right. With the development section added (3 sections, 6 traces, 1,444 neurons with an arbor axis; `layer_trace_evaluation_all.txt`): arbor 50.4° [46.1, 53.2], atlas shape 15.6° [9.8, 22.2]. The intervals are over traces from three animals and say how far these traces agree, not how far other animals would.

- **Reading.** (1) The atlas-shape normal tracks the traced layer direction in CA1 and DG in all three sections (about 20° in the development section, 7–11° in the two others) and in CA3 in the two others (12°; 33° in the first); CA2 has too few neurons (4 and 108) to say. By the plan's threshold (usable at or below 25°) it is a usable layer reference in CA1 and DG here, so the verdict of §5c and §5d that the atlas reference fails needs revising: the failure sits on the arbor side. (2) Arbor axes are not perpendicular to the layer in any section: 49–57° in CA1, CA3 and DG (CA1 57° in the development section), at the random 45° or beyond, and in the development section the more coherent the arbor the more tangential it is (50° at coherence ≤ 0.3, 62° above 0.7; 48–53° at every coherence class in the other two). If every trace error (up to 20°) had favoured the arbors, CA1 would still be 31° and DG 35° in the two new sections (38° and 31° in the first), against the 20–30° expected for pyramidal and granule cells; a trace error of up to 20° does not explain the result. (3) The soma-cloud normal is near random (45° in CA1, 42 neurons) and the grain is tangential or random, as in §5d; neither is a layer normal. Relative to a layer reference that is right, the arbors are as random as they were relative to the atlas normal in §5d (48° in CA1), which is what one would expect if the arbor measure does not capture layer-perpendicularity in the hippocampus.
- **Result against the plan's rules.** Rule 3 applies: the arbors are not clearly perpendicular to the fissure normal in any subfield in three sections, so the problem is the arbor estimator or what is detected as a neuron in the hippocampus, not the reference, and no layer-relative hippocampal group test is planned. The condition for treating the fissure normal as a reference (median tangent difference between two independent traces below 10°) is not met because the reliability check was not done, so this stays a descriptive result on three sections from three animals.
- **Cause not found.** A guess to check, not a result: dark blobs in the tangential fibre tracts along the alveus and fissure segmented as neurons, or dendritic fields of neighbouring cells merged into one arbor. Nothing in this section tests it.

## 6. Figure-by-Figure Interpretation

### Figure 1: arbor deviation by relative depth, SSp-hl (`figures/fig1_depth_profile_sspHL.png`)
![Arbor deviation by relative depth in SSp-hl, per arm](figures/fig1_depth_profile_sspHL.png)
- **Why it exists:** shows the quantity every layer test is built on, with per-animal curves, and checks that relative depth tracks cortical structure.
- **What to notice:** a shallow U: radial (25–35°) from 0.1 to 0.6, rising steadily to 50–60° in the deepest decile. Case and control curves overlap within the 95 % intervals in all three models. Intervals are wide at the pial end (few neurons in L1) and in SNL (5 animals).
- **Supported interpretation:** the depth axis is meaningful (the profile is reproduced in three independent cohorts). MIA cases sit above controls from 0.6 downward, by roughly 5° at the deepest deciles, within overlapping intervals.
- **Decision implication:** layer-specific testing is worthwhile only for deep layers; superficial layers lack animals with enough neurons.

### Figure 2: primary endpoint (`figures/fig2_primary_endpoint.png`)
![Primary endpoint: SSp-hl L5+L6 left minus right, per animal](figures/fig2_primary_endpoint.png)
- **Why it exists:** the pre-specified test, shown per animal so that outliers and spread are visible.
- **What to notice:** large overlap in MIA; in SNL four of five cases are below zero (−10° to +1°, mean −6.1°) with controls around −1.9°; BTZ has one control at about −23°. Bars are group means; p values are exact permutation tests.
- **Supported interpretation:** no detectable difference in MIA; a possible but unsupported shift in SNL (5 vs 5, p 0.15).
- **Decision implication:** keep this endpoint for additional SNL and MIA animals; it cannot be called positive or negative at the current power.

### Figure 3: MIA sensitivity (`figures/fig3_mia_sensitivity.png`)
![MIA sensitivity to the roles of animals 5 and 12](figures/fig3_mia_sensitivity.png)
- **Why it exists:** tests whether the unresolved roles of animals 5 and 12 drive any MIA result.
- **What to notice:** points and intervals for the three scenarios track each other in every row; the both-hemisphere L5+L6 and PL intervals lie mostly above zero, all hemisphere-contrast intervals straddle zero.
- **Supported interpretation:** the trend does not depend on those two animals (the interval grows, the estimate does not move).
- **Decision implication:** the role question for animals 5 and 12 is not the bottleneck; sample size is.

## 7. Failure Cases / Negative Results / Limitations

- **Power:** 5–7 animals per arm; ILA has 3 animals per arm or fewer with enough neurons, so it is mostly untestable. L1 and L2/3 also lack animals.
- **Layer boundaries are proxies,** not measured; Golgi-Cox shrinkage is unknown. Relative depth uses straight-line distance to the nearest non-cortical tissue, noisy in curved cortex or oblique cuts; the thickness QC removes 38 % of neurons and could bias the result.
- **Midline dependence:** hemisphere assignment and medial-wall pia rely on the fitted mirror axis; 49 sections have none and are excluded from hemisphere tests; medial regions (PL, ILA, ACA) are the least trustworthy for hemisphere contrasts. The PL left-right offset was checked against midline distance, pia distance and depth sampling and was not explained, so its cause is unknown (a batch or section-tilt effect specific to MIA is my guess, not shown).
- **A displaced midline and atlas in at least one section:** in `6_SNLsham_vetrino7_s005` (found while preparing the hippocampal trace, §5f) the table midline is about 1.5 mm left of the visible one, the atlas is displaced with it, and 23–39 % of its "right" hippocampal somata lie in the left hemisphere. It was the only one of 459 sections with a midline that far left of the tissue centroid; whether sections with other midline errors exist was not checked beyond summary numbers. Any hemisphere or parcel result that includes it is affected by that section, in proportion to its share of its animal's neurons; I did not re-run the group tests without it.
- **Case and control animals come from different slides,** so slide or cutting batch could create a case-vs-control difference in left − right. For the ACA contrast I checked vetrino-index composition and strata, a lateral reference region, single animals and distance from the midline (§5b); none explains it. Actual cutting date, batch and anterior-posterior level were not available.
- **The ACA pattern is carried by the control arms** (+3.2° and +3.3° in the right-injury models) while case values match bilateral BTZ (about −2.5°). The controls are vehicle-treated (MIA) or sham-operated (SNL). A lateralised effect of the right-sided control procedure fits as well as an injury effect, and chance cannot be excluded; these data cannot separate them (§5b).
- **Missing data:** 77 held or gate-failed sections and one failed section (`6_SNLsham_vetrino6_s001`, no pial surface) are excluded; anterior-posterior level was not matched between arms.
- **Selection:** the primary endpoint was chosen after exploration; 1,207 tests were run in total (665 in the first round, 542 in §5c–§5e), so any single small p is expected by chance. Fewer than 1.1 % reached raw p < 0.05, below the 5 % expected for independent null tests, because tests on the same animals are strongly correlated; the correlation also means the BH adjustment within families is only approximate.
- **Hippocampus:** orientation now exists for 82 % of neurons with no arm-dependent selection, but no validated layer reference exists. The atlas shape, the soma cloud and the neuropil grain each fail to show a perpendicular preference, and the grain turns tangential where it is coherent; in the three sections traced by hand (§5f) the atlas shape agrees with the traced layer direction in CA1 and DG and the arbors are not perpendicular to it, which puts the limit on the arbor measure. `dev_grain` measures alignment with the neighbourhood, not with the cell layer; the composite label image loses pixels of overlapping neurons (88 % of axes within 10° of the stored one).
- **Neuron numbers are densities of Golgi-stained neurons** (impregnation as much as cell number); PL deep-layer densities rest on a subset of animals; ILA is too small to test.
- **Pseudo-replication avoided but not modelled:** animal means ignore section-level clustering and unequal neuron counts (weighting is by animal, not by neuron); no mixed model.
- **Not analysed:** CCI beyond the descriptive ACA check (1 vs 1 animals), and SNI (discarded by the user).

## 8. What Changed Our Belief

- **Strengthened:** arbor orientation is structured by depth (radial mid-cortex, tangential deep) and the measure reproduces across models; between-animal variance, not neuron count, limits inference.
- **Weakened:** the expectation that a modest group effect on arbor orientation in SSp-hl would be visible with 5–7 animals per arm; the usefulness of within-animal layer contrasts (low correlation across layers); naive per-neuron or per-parcel statistics.
- **Weakened further:** the hippocampal MIA CA3 pia-deviation hit (p 0.009) does not replicate once neurons beyond 2 mm are included (p 0.25).
- **Strengthened:** stained-neuron density and region coverage do not differ by arm (detectable differences about 20–30 % in cortex), so orientation results are not confounded by neuron numbers.
- **Still unresolved:** (a) MIA cases less radial in deep SSp-hl and PL; (b) ACA left − right differing between arms in right-injury models, now known to come from the control arms and to survive slide and tilt checks, so what it reflects (sham or vehicle effect, cohort, chance) is open; (c) whether the left-right offset in MIA PL is anatomical or technical; (d) whether hippocampal arbors are perpendicular to their cell layer: the three sections traced by hand say no (§5f), which would make the arbor estimator or the hippocampal detections, not the reference, the limit; it needs traces on more sections and a reliability check. (e) Whether other sections have a displaced midline and atlas like `6_SNLsham_vetrino7_s005` (§5f); only summary measures were checked.

## 9. Next Actions

- **Stop:** parcel-wise rank tests as the main inference; case-only left-vs-right tests; reading single-layer p values; further exploratory slicing of the existing animals.
- **Continue:** the pre-specified primary endpoint (SSp-hl L5+L6, left − right, case − control, MIA and SNL separately, α 0.025 each) on new animals; stage the held and gate-failed slides (user to supply AP levels) to add sections, and a larger animal cohort, SNL first.
- **Test next, in this order:** (1) the ACA contrast against cutting batch and a control-procedure effect: needs the cutting and staining batch per animal and, ideally, uninjured animals from the same cohorts, neither of which is in the data (control procedures are known: vehicle in MIA, sham surgery in SNL); the descriptive CCI look (1 case, 1 sham) has been done and goes the other way (§5b); (2) match arms by anterior-posterior level; (3) check proxy layer boundaries on a few cytoarchitecture-stained sections; (4) quality-control the midline fit for medial regions (`6_SNLsham_vetrino7_s005` has the table midline about 1.5 mm from the visible one, §5f; the 26 sections whose midline lies more than 0.07 of the scene width right of the tissue centroid are the first to look at); (5) extend the layer tracing beyond the three sections done (§5f), ideally by someone who can identify the hippocampal layers, on the mosaics already rendered in `layer_trace/` (`36_BTZveh_vetrino7_s002`, `46_MIA_vetrino7_s001`, `7_SNL_vetrino7_s002`, and `6_SNLsham_vetrino7_s005` once its midline is corrected), repeat a subset independently to measure trace reliability, and look by eye at what the CA1 detections with tangential axes are; (6) if neuron loss is a hypothesis, count NeuN- or Nissl-stained neurons, since Golgi-Cox density cannot answer it.
- **Promote to a durable result:** "no detectable group difference in SSp, PL, ILA, ACA at 5–7 animals per arm; detectable effects about 8–11° in the hemisphere contrast". Add: "no detectable difference in stained-neuron density or coverage (detectable about 20–30 % in cortex) and none in hippocampal arbor alignment or coherence at 5–7 animals per arm". Nothing is ready for manuscript-facing writing.
- **Decision needed from the user:** do not pre-register ACA left − right case-vs-control as an injury endpoint: the contrast is in the controls, not the cases. If it is kept, define it as "control-arm ACA left − right versus an uninjured or bilateral reference" (controls: vehicle in MIA, sham surgery in SNL). The MIA deep-layer trend remains a candidate second endpoint.

## 10. Artifact and Reproducibility Index

- **Commits:** `e2a1d483` (scripts 1–9, the five CSV tables, the overview), `7ec6c41b` (this report, script 10, the figures, ACA rows in script 9, archive inventory), `ee912f23` (script 11), `9456d49e` (HTML report), `ce2e28be` (scripts 13–16, §5c, CCI check), `773500a6` (M2, §5d, §5e, scripts 17–21, the plan `plan/2026-11-05-hippocampus-orientation-plan.md`), `feb8a77f` (hash record) and `46812874` (§5f first version, scripts 22–24, development-section trace files) on `main`; the later extension of §5f (traces for `9_MIAveh_vetrino7_s002` and `35_BTZ_vetrino7_s004`, the midline finding, `layer_trace_evaluation_stage2.txt` and `_all.txt`) is not committed yet. Nothing is pushed.
- **Scripts (`analysis-output/regions/`):** `1_load_target_neurons.py`, `2_summarize.py`, `3_region_tests.py` (absolute depth), `4_relative_depth.py` (relative depth, writes `/tmp/rel_depth.pkl`), `5_layer_tests.py`, `6_hemisphere.py` (adds hemisphere, writes `/tmp/rel_depth_hemi.pkl`), `7_hemisphere_tests.py`, `8_pl_asymmetry.py`, `9_mia_sensitivity.py`, `10_report_figures.py`, `11_aca_confound_tests.py` (output `aca_confound_tests.txt`), `13_cci_aca_check.py` (output `cci_aca_check.txt`; needs `HEMI_MODELS=CCI HEMI_OUT=/tmp/rel_depth_hemi_cci.pkl` when running `6_hemisphere.py`), `14_extended_regions.py`, `15_extended_tests.py` (outputs `extended_regions_tests.csv`, `.txt`), `16_hippocampus_soma_layer.py`, `17_orientation_from_qa.py` (orientation and grain from the QA label images; env `GRAIN_IDS`, `GRAIN_EVERY`, `GRAIN_OUT`), `18_orientation_qa_validation.py` (output `orientation_qa_validation.txt`), `19_hippocampus_qa_tests.py` (outputs `hippocampus_qa_tests.csv`, `.txt`), `20_neuron_density.py`, `21_neuron_count_tests.py` (outputs `neuron_count_tests.csv`, `.txt`), `22_layer_trace_mosaics.py` (section draw and stitched mosaics into `layer_trace/`; arrays cached in `/tmp/layer_trace_cache`), `23_layer_trace_lines.py` (waypoints in `layer_trace/traces.json` to `lines.json` and `*_trace.png` overlays), `24_layer_trace_evaluate.py` (outputs: `layer_trace_evaluation.txt` = first run, development section only; `layer_trace_evaluation_stage2.txt` = default run, the two further sections; `layer_trace_evaluation_all.txt` = `--exclude none`, all three), `12_build_html_report.py` (HTML). M2 needs `14_extended_regions.py` with `EXT_IDS=406 EXT_OUT=/tmp/ext_m2.pkl`; scripts 18 and 19 need `EXT_IDS=98,97,95,96,423 EXT_OUT=/tmp/ext_hip423.pkl` and two runs of script 17 (hippocampus, and `GRAIN_IDS=423 GRAIN_EVERY=4 GRAIN_OUT=/tmp/qa_orient_ctl.pkl`). Run from `neurites/` with `uv run python`. Seeds: bootstrap `np.random.default_rng(0)`; permutation tests are exact (no seed).
- **Inputs:** `v4/neurites/*_neurons.csv`, `config/animals.yaml` (roles), `v4/parcels`, `masks_v2`, `scene_map.json`; the saved composite label images `v4/neurites/<section>/qa/tile_*.npz` (scripts 17 and 18); per-neuron tables only in `/tmp` and lost on reboot (scripts 4 and 6 rebuild them, about 25–30 minutes each with six workers; script 17 about 40 minutes with 14 workers, script 20 about 15).
- **Figures:** `figures/fig1_depth_profile_sspHL.png`, `figures/fig2_primary_endpoint.png`, `figures/fig3_mia_sensitivity.png`.
- **Environment:** the `neurites` uv environment; ruff correctness rules (`--select E9,F,B`, through `uvx`) pass on the scripts of this round (14–15, 17–21; one B007 remains in the committed `16_hippocampus_soma_layer.py`), while the style rules of the default rule set (import order, `dict()` calls, `os.getenv` defaults) flag 28 lines in them and 41 in the committed scripts 1–13 and 16, which are not held to them; the `neurites` test suite passes (157 passed, 1 skipped).
- **Linked notes:** none (not Obsidian-bound).

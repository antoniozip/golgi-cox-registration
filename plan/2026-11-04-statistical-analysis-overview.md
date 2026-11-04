# First overview: doable statistical analyses across experimental groups (2026-11-04)

Data: 1,160 complete sections (BTZ, CCI, MIA, SNL; each with its control arm), animal as replication unit.
Source: `v4/neurites/*_parcels.csv`, roles from `config/animals.yaml` (animals 5 and 12 set to control by majority).

## Animals available per model and arm

| model | case animals | control animals | case sections | control sections | status |
|---|---|---|---|---|---|
| MIA | 6 | 7 | 184 | 203 | inferential |
| BTZ | 7 | 7 | 182 | 218 | inferential |
| SNL | 5 | 5 | 149 | 138 | inferential, limited |
| CCI | 1 | 1 | 43 | 43 | descriptive only |

Parcels with >= 3 animals per arm (>= 10 oriented neurons per animal-parcel): MIA 64 of 94, BTZ 61 of 89, SNL 56 of 93, CCI 0 of 77.

## What the current per-parcel test gives

Mann-Whitney on animal means, BH across parcels within model, four metrics (frac_orthogonal, frac_parallel, mean_cos, mean_orient_dev_deg):
raw p < 0.05 in only 1-3 parcels per model and metric; nothing survives BH (smallest adjusted p 0.58-1.0).

Structural limit of a rank test on animal means: with n vs n animals the smallest possible two-sided exact p is
3v3 = 0.100, 4v4 = 0.029, 5v5 = 0.0079, 6v6 = 0.0022, 8v8 = 0.0002.
Surviving BH over ~60 parcels needs a smallest p near 0.001, so parcel-wise rank tests cannot be significant with 5-7 animals per arm, whatever the true effect.

## Doable analyses, in order of value

1. Descriptive atlas per model and arm: per parcel animal means with CI, n animals, n neurons; effect sizes (difference, Hedges g) with bootstrap CI over animals. Works for all four models, CCI as descriptive.
2. Pre-specified regions instead of 60+ parcels: cortex as a whole, motor/somatosensory/cingulate/prefrontal groups, cortical layers. Few tests, so BH is mild and power is real.
3. Mixed models: metric ~ role + (1 | animal) (+ (1 | animal:slide) for section clustering), per pre-specified region; neuron- or section-level data enter without treating them as independent. For fractions use a binomial GLMM (n_orient as trials) or a beta model.
4. Circular statistics on pia-relative angle: per-animal mean direction and resultant length, then Watson-Williams / Harrison-Kanji across animals; tests direction shift as opposed to spread.
5. Depth profile: metric versus distance from pia (layer bins) x role, animal random effect; layer-specific effects are the biological hypothesis for arbor orientation.
6. Cross-model: controls of MIA, BTZ, SNL and CCI compared with each other (batch/cohort effect check) before any case-vs-case contrast; a model x role interaction only after that.
7. Permutation tests at animal level (exact, 5v5 = 252 label swaps) with max-statistic or cluster-based correction over neighbouring parcels, as the multiple-comparison fix that suits few animals.

## Caveats to fix or state before inference

- Animal roles 5 and 12 are by name majority (user accepted 2026-11-04); a sensitivity run excluding them should accompany any MIA result.
- Held slides and gate failures are missing (63 of 221 slides incomplete), so AP coverage differs between animals; check per animal AP range per parcel and restrict comparisons to parcels covered in both arms (already enforced through n_orient >= 10, not through AP).
- CCI has one animal per arm: no inference, descriptive only.
- Section-level pseudo-replication in the old analysis; always aggregate to animal or model it as a random effect.
- Gate Dice and the 9 sections below match_min are not yet reviewed visually (overlay review is open).

## Focused analysis (2026-11-04): SSp (hindlimb), PL, ILA, ACA; CCI and SNI dropped

Scripts and tables: `analysis-output/regions/` (scripts 1-9; `region_tests.csv`, `layer_tests.csv`, `thickness_tests.csv`, `hemisphere_tests.csv`, `mia_sensitivity.csv`). All uncommitted. Animal is the unit; exact permutation tests on animal means; BH within model and family.

Facts that shape every test:
- Injury is on the right hindlimb in SNL, CCI, SNI and MIA, so the affected hemisphere is the left (image-left = animal-left on every slide, user 2026-11-04). BTZ is bilateral.
- Relative cortical depth = d_pia / (d_pia + distance to the nearest non-cortical tissue); thickness QC 1200-2600 um keeps 62 % of neurons. Layer bands are fractional-depth proxies (L1 0-0.10, L2/3 0.10-0.35, L4 0.35-0.50, L5 0.50-0.75, L6 0.75-1.0), not histological layers.
- Neurons within an animal are not independent: ICC 0.01-0.06 with about 1,200 neurons per animal gives a design effect of 6-28 (effective 15-75 neurons per animal). Neuron-level tests would overstate evidence 3-5 fold.
- A left-right asymmetry in arbor deviation exists in animals of both arms (MIA PL left-right +3 deg, 10 of 12 animals positive, cases and controls alike; not explained by midline distance, pia distance or depth sampling). It cancels in a case-vs-control comparison of left-right but not in a case-only paired test.

Result so far: no case-vs-control difference survives correction in any model or region, with absolute depth bands, relative-depth layers or hemisphere contrasts. Cortical thickness does not differ by arm (p 0.25-0.91).

### Primary endpoint (one test per model; chosen after the exploratory looks, so it is confirmatory only for new animals)

- **Measure:** per animal, mean `orient_dev_deg` (0 = radial) of SSp-hl neurons with relative depth 0.50-1.0 (L5+L6 proxy) in the left hemisphere minus the same in the right hemisphere (D = L - R). Neurons: thickness QC, not near a parcel boundary, orientation defined, more than 50 um from the midline; at least 20 neurons per side per animal.
- **Test:** case vs control difference in D, exact two-sided permutation test on animals, MIA and SNL separately, alpha 0.025 each (Bonferroni over the two models).
- **Not applicable:** BTZ (bilateral; used as a noise calibration only), CCI and SNI (out of scope).
- **Never** use the case-only left-right as the test: the shared left-right offset above makes it biased.
- **Current data:** MIA D difference -1.9 deg (6 vs 7 animals, g -0.27, p 0.64); SNL -4.2 deg (5 vs 5, g -1.05, p 0.15). Neither is significant.
- **Power:** the between-animal SD of D is about 7 deg in MIA and 4 deg in SNL. With 6 vs 7 and 5 vs 5 animals, only effects of roughly 11 and 8 deg are detectable with 80 % power; a 4 deg effect would need about 16 animals per arm in SNL and about 48 in MIA (normal approximation, two-sided 0.05, 80 % power).

### MIA sensitivity to animals 5 and 12 (`mia_sensitivity.csv`)

Three scenarios: roles as assigned, animals 5 and 12 excluded, and animals 5 and 12 as cases.

| test | as assigned | exclude 5, 12 | 5, 12 as cases |
|---|---|---|---|
| Primary: SSp-hl L5+L6 left-right, case - control | -1.9 deg, p 0.64 | -2.1 deg, p 0.65 | -1.8 deg, p 0.65 |
| SSp-hl L5+L6, both hemispheres | +5.2 deg, p 0.030 | +5.4 deg, p 0.041 | +4.2 deg, p 0.085 |
| SSp-hl L5 / L6 | +4.8 / +4.9 deg, p 0.11 / 0.18 | +4.7 / +6.6 deg, p 0.20 / 0.12 | +3.4 / +6.3 deg, p 0.26 / 0.08 |
| PL below L1 | +5.6 deg, p 0.053 | +6.2 deg, p 0.063 | +5.0 deg, p 0.087 |
| SSp (all), ACA below L1 | p 0.39 / 0.97 | p 0.70 / 0.79 | p 0.94 / 0.58 |

The roles of animals 5 and 12 do not change any conclusion: the primary endpoint is flat in all three scenarios, and the MIA deep-layer trend (cases less radial by about 5 deg in SSp-hl L5+L6 and PL, both hemispheres, not lateralised) keeps its size and direction when they are excluded. The L5+L6 p of 0.030 is one of 11 tests in this table (BH-adjusted 0.16 within the table; an exploratory ACA left-right test added later gives case - control -6.0 deg, p 0.006, adjusted 0.07, and is robust to the same role changes) and one of about 660 explored overall (232 absolute-depth, 354 relative-depth and 73 hemisphere tests), so it is a hypothesis for new animals, not a finding.

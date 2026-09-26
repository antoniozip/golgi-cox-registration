# Section spacing of 3_MIA_vetrino3 s000–s005

**Question.** What is the AP distance *s* between consecutive sections s000…s005,
modelled as AP_i = AP0 − s·i (s000 most anterior)? The pipeline assumes
`slice_spacing_mm: 0.1`; an earlier image scan suggested ~0.35–0.40 mm.

**Answer.** **s ≈ 0.10 mm** — consecutive 100 µm sections. `slice_spacing_mm: 0.1`
is correct. What was wrong is the batch AP level: s000 sits near **WHS AP +2.8 mm**,
~0.45 mm posterior to the current prior (+3.25), which is why every slice was
pulled posterior against its refinement bound.

## Evidence

| Line of evidence | s (mm) | 95% interval | Status |
|---|---|---|---|
| Tissue area, s001–s005 (s000 outlier excluded) | **0.103** | 0.028 – 0.179 (t, n=5) | strongest; R² 0.86 |
| Tissue area, all six | 0.031 | −0.093 – 0.155 (t, n=6) | valid, noisy (s000 outlier) |
| Image fit, one shared pixel size | **0.10** | −0.05 – 0.40 (bootstrap) | valid, weak signal |
| Image fit, per-section pixel size | 0.40 | 0.20 – 0.46 (bootstrap) | **invalid model** |
| Documented section thickness (PLAN_v3.md) | 0.100 | — | provenance unverified |

- Area: all sections share one scanner pixel size, so relative tissue areas must
  follow the atlas brain cross-section, which grows ~16.5 %/mm posteriorly here.
  s001→s005 rise 1.6 %/section; 0.1 mm predicts 1.75 %/section, 0.35 mm ~6 %/section.
- Image, shared pixel size: the joint gradient-NMI optimum is s = 0.10 mm at
  AP0 = +2.8, p = 6.6 µm/px, and that optimum predicts the measured tissue areas
  within 1–11 %.
- The 0.40 mm result came from a scan that re-derived the pixel size per section
  and AP; at its optimum s000 and s005 would have 6.22 vs 7.32 µm/px — physically
  impossible for one slide and scanner. It traded AP against scale.

## What changed in our understanding

1. The spacing question is closed at 0.1 mm; the "~0.35 mm" signal was a model artifact.
2. The remaining AP error is a batch-level offset: set `first_slice_ap_mm` ≈ 2.8
   (currently 3.25) so the ±0.45 mm windows are centred on the data.
3. s000's tissue mask is ~7 % larger than the series trend and more elongated
   (H/W 0.68 vs 0.60–0.62) — worth a look in its detection QA; it also dominates the
   image-fit jackknife.

## Caveats

- n = 6 sections, no replicates; intervals come from model fits across sections.
- Excluding s000 is a post-hoc outlier decision, justified by its independent
  shape anomaly; the all-six interval (upper bound 0.155) still excludes 0.2 mm.
- Section order is assumed monotonic in AP; the thickness value's source is unknown.
- Statistics and assumptions: `stats-appendix.md`; figures: `figure-catalog.md`.

## Addendum (2026-09-25): ventral truncation confounds the area evidence

A follow-up check (height/width vs the atlas at each section's AP, width
assumed intact) shows s001–s005 are missing ~10–16 % of their dorsal-ventral
extent (s001 15.5, s002 9.5, s003 15.3, s004 11.1, s005 11.8 %); only s000 is
complete (2 %). The "s000 outlier" was therefore the one intact section, and
the s001→s005 area rise can reflect differing truncation rather than AP.
The tissue-area estimate (0.103 mm) is **not reliable**. s ≈ 0.1 mm remains
the best estimate, now resting on the shared-pixel-size image fit (0.10 mm,
weak), the documented 100 µm thickness, and the batch's refined APs
(slope −0.107 mm/section) — with lower confidence than stated above.
No evidence of a yaw (left/right) tilt: hemisphere AP difference −0.15 mm
(SD 0.23, p = 0.17). An apparent pitch (dorsal half +0.62 mm anterior,
p = 0.06) is confounded by the truncation and absent in s000.

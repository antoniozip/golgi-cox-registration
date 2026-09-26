# Statistics appendix — section spacing

## Data and unit of analysis

- Unit: one coronal section. n = 6 (s000–s005), single slide, single animal; no
  technical or biological replicates. All intervals are model-based across sections.
- Tissue areas: `v4/pixel_calibration.json` (per_slice.area_used, px). s005 is
  clipped (left side); its area is ellipse-completed (+1.6 % over measured).
- Atlas: WHS SD v4 brainmask cross-section area and extents vs AP, 0.05 mm steps.
- Image metric: pipeline gradient NMI (`weighted_nmi(hgrad, ff["grad"], mask)`),
  coverage ≥ 80 %, crop centred on the brainmask centroid at each AP.

## 1. Tissue-area model

ln A_i = c + ln A_atlas(AP0 − s·i); linearised around the batch centre:
ln A_i = c' + b·i with b = −s·(d ln A_atlas/dAP). OLS slope, t-interval
(df = n − 2), delta method to s.

| AP0 assumed | d lnA/dAP (/mm) | s, all six (95% CI) | R² | LOO range | s, s001–s005 (95% CI) | R² |
|---|---|---|---|---|---|---|
| +2.5 | −0.166 | 0.031 (−0.093, 0.154) | 0.11 | 0.002–0.103 | 0.103 (0.028, 0.178) | 0.86 |
| +3.0 | −0.165 | 0.031 (−0.093, 0.155) | 0.11 | 0.002–0.104 | 0.104 (0.028, 0.179) | 0.86 |

- Assumptions: common pixel size (same scanner/slide — physical); equal shrinkage
  across sections; complete sections (s005 completed by ellipse fit); linearity of
  ln A_atlas over the ~0.5–2 mm span (checked: slope varies < 12 % over +2.0…+3.5).
- Residual normality is not testable meaningfully at n = 5–6; intervals are
  indicative. s000 excluded in the second fit as an outlier: residual −7 % vs trend
  AND independent shape anomaly (H/W 0.684 vs 0.604–0.618 for the others).
- Aspect ratio (scale-free) was tested and is uninformative here: |d(H/W)/dAP|
  ≤ 0.014/mm gives CIs spanning ±several mm.

## 2. Image model, one shared pixel size (valid)

J(AP0, s, p) = Σ_i NMI_i(AP0 − s·i; p), grid p ∈ 5.8…7.6 µm (0.2), AP ∈ 0.8…4.4
(0.2, linear interpolation), s ∈ −0.1…0.5 (0.01), AP0 ∈ 1.0…4.4 (0.02); s
profiled over (AP0, p).

- Optimum: s = 0.10 mm, AP0 = +2.8 mm, p = 6.6 µm/px.
- Profile J(s)/J_max: 0.96 (0.00), 1.00 (0.10), 0.99 (0.15), 0.96 (0.20),
  0.94 (0.30), 0.91 (0.40) — shallow: the cross-modal signal is weak.
- Section bootstrap (B = 1000, resample sections keeping their index): median 0.12,
  95% percentile interval (−0.05, 0.40); bimodal (mass near 0–0.2 and a spike at 0.4).
- Jackknife: 0.40, 0.10, 0.20, 0.10, 0.00, 0.10 (drop s000 … s005) — the 0.4 mode
  depends on s000.
- Consistency check: at the optimum, predicted/measured tissue area =
  1.01, 1.11, 1.10, 1.08, 1.10, 1.10 (p grid step 0.2 µm ≈ 6 % in area).

## 3. Image model, per-section pixel size (invalid, reported for transparency)

Same score, but each section's pixel size re-derived at every AP from its own area.
s = 0.40 mm, bootstrap (B = 2000) 95% (0.20, 0.46), jackknife 0.40–0.42, z-scored
variant 0.40. At the optimum the implied pixel sizes differ by 18 % between s000
(6.22 µm) and s005 (7.32 µm), violating the one-scanner constraint; rejected.

## Blockers and limitations

- No sectioning log (thickness, slides per series); `PLAN_v3.md`'s 100 µm has no
  cited source, and other values in that table (1.61 µm/px, ROI crops) were wrong.
- No per-section landmarks (e.g. anterior-commissure limb separation) were measured;
  these would give an independent, atlas-anchored AP per section.
- Reproduce: `scripts/` (run from the repo root; `ap_p_grid.py <sNNN> <outdir>`,
  then `spacing_geometry.py <outdir>`, `spacing_common_p_fit.py <datadir> <outdir>`);
  raw scores in `data/`.

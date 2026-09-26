# Figure catalog — section spacing

## figure-03-common-pixel-fit.png (main)
- **Purpose:** decide s under the physical constraint of one pixel size.
- **Data:** `data/ap_p_grid_s00*.json`, `spacing_geometry.json`, `spacing_joint_fit.json`.
- **Plotted:** profile J(s)/max (blue line); section-bootstrap ŝ histogram (scaled);
  tissue-area 95% CI, all six sections (green band); invalid per-section-scale
  optimum (red dashed); 0.1 mm reference (dotted).
- **Caption must state:** n = 6 sections, no replicates; bootstrap B = 1000;
  the area band is the all-six t-interval (the s001–s005 interval is 0.028–0.179).
- **Observation:** the image profile peaks at 0.10 mm inside the area interval;
  the 0.40 mm answer only wins when each section gets its own pixel size.
- **Checklist:** does the image optimum sit inside the area CI? (yes) Is the profile
  shallow? (yes, 0.91–1.0 from 0 to 0.4 mm — image evidence alone is weak.)
- **Caveat:** bootstrap is bimodal; the 0.4 mode depends on s000.

## figure-02-spacing-evidence.png (supporting)
- **Purpose:** show why the per-section-scale image fit and the tissue areas disagreed.
- **Left:** per-section-scale joint profile and its bootstrap (peak 0.40) against the
  area CI (green). **Right:** tissue area / s000 per section vs atlas-predicted curves
  for s = 0.1, 0.2, 0.35 mm (s000 at AP +3.0).
- **Observation:** measured areas are flat-to-slightly-rising; s001→s005 follows
  the 0.1 mm slope; s000 sits ~7 % above the trend.
- **Checklist:** any curve for s ≥ 0.2 mm near the points? (no)
- **Caveat:** the left panel's model is physically invalid (see stats appendix §3).

## figure-01-nmi-curves.png (supporting)
- **Purpose:** show the per-section NMI curves behind the invalid 0.40 mm estimate.
- **Plotted:** scale-consistent gradient NMI vs WHS AP per section; per-section peaks
  (triangles); joint-fit line (solid) and the 0.1 mm model (dashed).
- **Observation:** broad plateaus (~1–1.5 mm wide); peaks drift monotonically from
  +3.5 (s000) to +1.4 (s005) only because each section's scale is free.
- **Caveat:** interpret with §3 of the stats appendix — not evidence for 0.4 mm.

# Pipeline speed-up plan (2026-09-25)

## Measured profile (last full batch, 6 slices, sequential)
| Stage | Time | Share |
|---|---|---|
| Stage 3 elastic (B-spline) | 4777 s (554–942 s/slice) | **85 %** |
| Stage 1 rigid (AP + grid; 108 s when the scale anchor re-searches) | 465 s | 8 % |
| Stage 2 grid fallback (sitk affine rejected on 5/6 slices) | 261 s | 5 % |
| Stage 2 sitk + Stage 4 + I/O | ~120 s | 2 % |
| **Batch total** | **5620 s ≈ 94 min** | |
Plus make_overlay + extract_s1 (~15 min); extract_s1 re-runs make_overlay.process_slice.

## Strategies, in recommended order
1. **Parallel slices (no result change, ~5× wall clock).** After the shared
   steps (calibration, ROI centre, orientation), register slices in a process
   pool (6 workers × ~5 ITK threads; 32 cores, 503 GB RAM). Seeded stages keep
   results identical up to ~1e-12 (stage 3 threading). Fold make_overlay and
   extract_s1 per slice into the same workers.
2. **Stage 3 elastic (5–10× on 85 % of runtime; validate quality).**
   a. LBFGSB optimizer instead of plain gradient descent (200 it/level).
   b. Fixed sample count (~50k, seeded) instead of 25 % (~150k).
   c. Drop the finest pyramid level or run at ~30 µm px: the 300 µm
      control grid does not need 15 µm pixels.
   d. Profile the post-Execute clamp loop and invert_point_map_numeric (n_iter 16).
   Gate: s000 vs reference/s000_excellent, tissue Dice and final NMI per slice.
3. **I/O and duplication.** Load atlas volumes once as float32 or a
   memory-mapped slab around the AP range (now float64 full volumes, loaded
   by batch, make_overlay and extract_s1); extract_s1 should reuse labels.tif
   and atlas_on_hist.tif instead of re-running process_slice.
4. **Stage 1.** Cache fixed_frame_features per AP (AP refinement rebuilds the
   atlas crop + gradient per candidate; neighbouring slices share candidates).
5. **Stage 2.** Skip or cheapen the sitk affine when it is routinely rejected;
   vectorise the grid fallback.

## Expected
Batch ≈ 94 min → ~20 min after (1) → ~5–8 min after (1)+(2).

## Verification for every step
selftest; s000 vs the reference snapshot; per-slice AP, tissue Dice and final
NMI vs the previous run; transforms unchanged for pure-engineering steps (1, 3).

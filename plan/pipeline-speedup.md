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

## Step 2 status (2026-09-26, branch feature/stage3-speedup)
Stage 3 inputs of s000-s005 were dumped once and each variant rerun on
them (6 workers x 2 ITK threads; the dumped baseline reproduced the
committed v4 transforms to 1e-17 mm).

| Variant | Stage-3 CPU/slice | Final NMI / tissue Dice | vs baseline displacement |
|---|---|---|---|
| baseline (GD, [4,2,1], 25 % samples) | 2571-3865 s | reference | - |
| (b) 50k samples | 1152-1543 s | same | max 0.8 um |
| (c) drop finest level | 464-898 s | same (NMI -3e-4) | max 2.1 um |
| **(b)+(c), adopted** | **158-287 s** | **same (NMI -3e-4)** | **max 2.1 um** |
| (a) LBFGSB, 50k samples | 905-1236 s | NMI 0.22-0.29 | mean 230-340 um, min J -4..-11 (folds; Jacobian gate rejects) |

- Why samples and levels matter: ITK's Mattes-MI derivative is dense over
  all ~3.5k B-spline coefficients, so an iteration costs samples x params
  (16 CPU-s at 150k samples, 1.4 s at 10k; histogram bins do not matter).
- The B-spline stage moves tissue by at most ~3 um (0.2 px) in the
  baseline and in the adopted variant: plain gradient descent at
  learning rate 0.1 barely changes the coefficients. It is effectively
  affine-only; a real elastic stage would need regularisation (LBFGSB
  alone folds).
- (d) invert_point_map_numeric: the Newton step used b(p) instead of the
  residual p + b(p) - y, so each iteration drifted by ~|b| (round-trip
  error up to 45 um; make_overlay's 50 um tolerance hid it). Fixed, with
  an explicit 2x2 inverse and per-pixel convergence: 22 s -> 1 s per call,
  round trip < 1 um (tolerance now 2 um, new selftest). Stage-4 labels
  moved on 0.4-1.1 % of tissue pixels (parcel boundaries).
- make_overlay's tissue Dice used 10 um spacing instead of the working px;
  corrected Dice 0.973/0.938/0.943/0.917/0.940/0.895 (mean 0.934; the
  committed 0.918 mean was mis-scaled). Unchanged by the Stage-3 change.
- The clamp loop is inactive on this data (0 clamped points), cost < 1 s.

End to end (6 workers x 5 threads, lightly loaded machine): batch
7 min 13 s, Stage 3 46-81 s/slice (was 554-942 s), make_overlay 69 s,
extract_s1 80 s. Stage 1 (~3-4 min/slice in parallel) is now the largest
cost -> steps 3 and 4.

## Step 3 status (2026-09-26, branch feature/io-dedup)
- Atlas volumes: `pipeline_v4.load_atlas_volume` / `load_brainmask` now
  memory-map an uncompressed cache (`atlas/.cache/*.npy`, 2.6 GB, keyed by
  source size + mtime, written once atomically) in the files' native dtype
  (T2* float32, labels uint16; mask float32 0/1 as before) instead of
  decoding gzip into float64 in every script. Values are identical to
  get_fdata(); every consumer casts its slices, and pixel calibration, ROI
  centre, Stage 0, fixed-frame features and label slices were checked to
  be identical on all 6 slices. One load: 29 s CPU (326 + 79 + 105 s wall
  on the loaded machine) -> 0.01 s; forked workers share the pages.
- extract_s1 no longer re-runs make_overlay.process_slice: labels come from
  the pipeline's labels.tif; only the atlas warp for the blend panels is
  rebuilt, through helpers shared with make_overlay (slice_geometry,
  atlas_on_display_grid). It stopped rewriting make_overlay's overlays and
  atlas_on_hist.tif. Reading atlas_on_hist.tif instead was rejected: it
  sits on the unshifted grid, so shifting it back left a |d|-px strip
  without atlas in the blend panels. CPU 133 s -> 67 s.
- make_overlay and extract_s1 on the new code reproduce HEAD's v4 outputs
  exactly (109/109 tracked files, TIFs compared as arrays).
- Not rerun: the full batch (the machine was 16x oversubscribed); its
  atlas-derived inputs were verified identical instead (above).

## Step 4 status (2026-09-26, branch feature/stage1-speedup)
- Profile (one slice): fixed_frame_features costs 0.64 s per slice
  (8 calls), so caching it per AP would save < 1 s. Stage 1 time is the
  rigid grid searches: ~4200 image warps (affine_transform, 20-34 ms at
  900 x 688) plus weighted NMI, single-threaded in each worker while ITK
  sat idle (load ~8 on 32 cores during Stages 1-2).
- rigid_grid_search now scores its candidates in a thread pool sized to
  the worker's ITK thread share (affine_transform and histogramming
  release the GIL) and picks the best in loop order, so results do not
  depend on the thread count (selftest 14b). This also covers the
  Stage-2 grid fallback.
- Full batch, idle machine: 272 s -> 161 s. Stage 1 55 -> 25 s (scale
  anchor slices 130 -> 48 s), Stage-2 grid 61-68 -> 18-21 s. All v4
  outputs identical to the committed ones (transforms within 4e-19,
  Stage-3 thread noise also seen in the unchanged baseline run, which
  confirms step 3's transforms too).
- Not changed: exact nmi_score rewrite (histogram via bincount, 560/560
  bit-identical) saved only ~12 % per call; ROI-centre calibration is
  2.2 s per slice (13 s per batch). Stage 3 (51-80 s/slice) is again the
  longest stage.
- Fixed: main's batch-summary merge (dict.get with an eager default)
  raised KeyError when a slice was missing from the previous summary
  (fresh checkout, or --slice into a new output root).

## Step 5 status (2026-09-27, branch feature/stage2-speedup)
- Stage 2 per slice (idle machine, after step 4): sitk affine 4-46 s
  (single-threaded for reproducibility), rejected as implausible on 5/6
  slices (rotation 17-32 deg, scale up to 4.9), then the grid fallback
  18-21 s. The grid was already threaded in step 4.
- The sitk affine and the grid fallback now run concurrently (sitk
  releases the GIL; the grid gets the worker's thread budget explicitly,
  since stage2_affine pins ITK's global thread count to 1 while it
  runs); the fallback's result is used only when the affine is rejected,
  as before. All v4 outputs identical (transforms within 7e-19). Expected
  saving: min(affine, grid) per rejected slice (4-19 s); on the loaded
  machine the grid (43-63 s) was fully hidden behind the affine
  (58-77 s). The batch wall on an idle machine was not re-measured (FSL
  jobs running again); it is bounded by the slowest slice, likely s005,
  whose accepted affine gains nothing.
- Why the affine is rejected: not (only) optimizer conditioning. With
  SetOptimizerScalesFromPhysicalShift it is still rejected on 4/6, and
  the 2 accepted results are an anisotropic 17 %/9 % stretch with lower
  NMI than the grid (s000) and a 38 %/27 % magnification (s003); s005's
  as-is affine (the only accepted one) is a 14.5 %/2.7 % anisotropic
  stretch. MI on the gradient features drifts toward magnification, as
  Stage 1d documents for scale. Dropping the sitk affine (grid only)
  would save its 4-46 s per slice but change s005 (needs a Dice check).

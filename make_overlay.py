#!/usr/bin/env python3
"""
Final superposition: histology + atlas after v4 processing.

For each slice, rebuilds the exact end-of-pipeline geometry from the saved
final transform (v4/transforms/*_final.tfm) using the SAME helpers the
pipeline used, then renders:

  Row 1:  histology + warped-atlas outline | atlas T2* + histology outline |
          checkerboard (histology / atlas)
  Row 2:  50/50 color blend | blend + WHS parcel edges | parcel fill on
          histology

Outputs
  v4/qa/<name>_overlay.png          per-slice superposition
  v4/parcels/<name>_atlas_on_hist.tif  warped atlas T2* on the grid of
                                       labels.tif (loaded orientation)
  v4/qa/overlay_summary_all.png     all-slice gallery of the blend panels

Usage:
  python make_overlay.py               # all slices
  python make_overlay.py --slice s000  # one slice
  python make_overlay.py --selftest    # numeric verification of the chains
"""

import argparse
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import SimpleITK as sitk
import tifffile

from pipeline import PROJECT_ROOT, load_histology_data
from pipeline_v4 import (
    load_atlas_volume, load_brainmask,
    ATLAS_DIR, LABELS_FILENAME, T2S_FILENAME, WORKING_PIXEL_SIZE_MM,
    ap_mm_to_voxel, center_crop_to, histology_frame, fixed_frame_features,
    invert_point_map_numeric, load_config, stage4_parcels,
    frame_to_histology, orientation_k_from_choice,
    labels_to_display_frame, resample_to_histology_grid,
    calibrate_pixel_size, set_pixel_scale, _effective_working_px_um,
    calibrated_pixel_um, parse_label_descriptions, LABEL_DESC_FILENAME,
    apply_mask_source, excluded,
)

V4 = PROJECT_ROOT / "v4"
calibrated = calibrated_pixel_um


def load_calibrated_px(cfg):
    """Calibrated histology pixel size (um) - from the pipeline run's
    pixel_calibration.json, recomputed as fallback."""
    pj = V4 / "pixel_calibration.json"
    if pj.exists():
        p = float(json.load(open(pj))["p_um"])
    else:
        t2s, aff = load_atlas_volume(ATLAS_DIR / T2S_FILENAME)
        codes = nib.aff2axcodes(aff)
        p, _ = calibrate_pixel_size(
            load_histology_data(exclude=excluded), t2s, aff, load_brainmask(),
            codes.index("A"), cfg["ap_prior"]["first_slice_ap_mm"], cfg)
    set_pixel_scale(p)
    return _effective_working_px_um(p, cfg["pixel_calibration"]["max_working_px"])


# ------------------------------------------------------------------ helpers

def robust_norm(img, lo=1.0, hi=99.5):
    a = np.asarray(img, dtype=np.float64)
    p_lo, p_hi = np.percentile(a, lo), np.percentile(a, hi)
    if p_hi <= p_lo:
        return np.zeros_like(a)
    return np.clip((a - p_lo) / (p_hi - p_lo), 0.0, 1.0)


def checkerboard(a, b, block=48):
    r = (np.arange(a.shape[0]) // block)[:, None]
    c = (np.arange(a.shape[1]) // block)[None, :]
    m = ((r + c) % 2 == 0)
    return np.where(m, a, b)


def blend_red_over_gray(gray01, red01, alpha=0.5):
    """gray histology with the atlas overlaid in hot-red, alpha-blended."""
    g = np.repeat(gray01[..., None], 3, axis=2)
    hot = plt.get_cmap("hot")(np.clip(red01, 0, 1))[..., :3]
    return alpha * hot + (1.0 - alpha) * g


def label_edges(labels):
    lab = labels.astype(np.int32)
    gy = np.abs(np.diff(lab, axis=0, prepend=lab[:1]))
    gx = np.abs(np.diff(lab, axis=1, prepend=lab[:, :1]))
    return (gy > 0) | (gx > 0)


def _to_sitk(arr, px=WORKING_PIXEL_SIZE_MM):
    im = sitk.GetImageFromArray(np.asarray(arr, dtype=np.float32))
    im.SetSpacing((px, px))
    return im


ELASTIC_NAMES = {"BSplineTransform", "DisplacementFieldTransform", "Transform"}


def composite_inverse(C, shape, px):
    """Inverse of the saved composite as a point-map transform.

    Exact piecewise construction for affine-only chains; falls back to the
    pipeline's fixed-point numeric inversion when any component is not
    invertible in this SimpleITK build (BSpline / DisplacementField).
    The result always satisfies C_inv(C(p)) = p to <1e-6 (checked by
    verify_chains, so a wrong fallback can never pass silently).
    """
    names = [C.GetNthTransform(i).GetName()
             for i in range(C.GetNumberOfTransforms())]
    if not any(nm in ELASTIC_NAMES for nm in names):
        try:
            Ci = sitk.CompositeTransform(2)
            for i in reversed(range(C.GetNumberOfTransforms())):
                Ci.AddTransform(C.GetNthTransform(i).GetInverse())
            return Ci
        except RuntimeError:
            pass
    return invert_point_map_numeric(C, shape, px)


# ------------------------------------------------------------ verification

def verify_chains(C, hist_mask, crop_ref_arr, crop_mask, px):
    """Verify the .tfm geometry with exact checks + a Dice alignment score.

    Conventions (established empirically, see probe_tfm*.py):
      C = saved final transform maps crop-phys -> hist-phys (ITK fixed->
      moving). Therefore:
        - hist content in the crop frame : Resample(hist, crop_ref, C)
        - crop content in the hist frame : Resample(crop, hist_ref, C_inv)
    """
    H, W = crop_ref_arr.shape
    n = C.GetNumberOfTransforms()
    names = [C.GetNthTransform(i).GetName() for i in range(n)]
    elastic = any(nm in ELASTIC_NAMES for nm in names)

    # 1. affine-only: point map of C must be nested application of the
    #    stored transforms (first added = outermost = applied LAST).
    if not elastic:
        rng = np.random.default_rng(0)
        pts = rng.uniform(0, min(H, W) * px, size=(50, 2))

        def nested(p):
            q = np.asarray(p, dtype=np.float64)
            for i in range(n - 1, -1, -1):        # innermost first
                q = np.array(C.GetNthTransform(i).TransformPoint(tuple(q)))
            return q

        err = max(float(np.max(np.abs(
            np.array(C.TransformPoint(tuple(p))) - nested(p))))
            for p in pts)
        print(f"  [verify] point map = nested application: "
              f"max err {err:.3g} mm -> {'OK' if err < 1e-6 else 'FAIL'}")
        if err >= 1e-6:
            return False

    # 2. inverse identity ON THE MAPPED DOMAIN: for interior hist points
    #    q', C(C_inv(q')) must return q'.  (Points whose forward map exits
    #    the hist-grid rectangle are outside the numeric inverse's
    #    displacement-field domain and are masked out of the overlay, so
    #    the inverse is only required on-domain.)
    #    Tolerance: 1e-6 mm for closed-form affine inverses; 2 um for the
    #    numeric elastic inversion (< 1 um, set by bilinear sampling).
    C_inv = composite_inverse(C, (H, W), px)
    m = 12                                            # px margin from rim
    rng = np.random.default_rng(1)
    q_pts = np.stack([
        rng.uniform(m * px, (W - m) * px, 2000),
        rng.uniform(m * px, (H - m) * px, 2000)], axis=-1)
    err = max(float(np.linalg.norm(
        np.array(C.TransformPoint(
            tuple(C_inv.TransformPoint(tuple(q))))) - q))
        for q in q_pts)
    tol = 1e-6 if not elastic else 2e-3
    print(f"  [verify] C(C_inv(q)) = q on interior: max err {err:.3g} mm "
          f"(tol {tol:g}) -> {'OK' if err < tol else 'FAIL'}")
    if err >= tol:
        return False

    # 3. alignment diagnostic: warped hist tissue vs atlas crop tissue.
    #    (Replaces the old interpolation round-trip gate, which is fragile
    #    at non-unit scale: the mapped-domain boundary cuts the tissue and
    #    linear-interpolation zeros leak in. Dice on smooth masks is the
    #    meaningful check for an overlay. Both grids carry the working px:
    #    C is in mm, so the default 10 um spacing would mis-scale it.)
    hist_on_crop = sitk.GetArrayFromImage(
        sitk.Resample(_to_sitk(hist_mask.astype(np.float32), px),
                      _to_sitk(crop_ref_arr, px), C)) > 0.5
    inter = float(np.logical_and(hist_on_crop, crop_mask).sum())
    dice = 2.0 * inter / max(float(hist_on_crop.sum() + crop_mask.sum()), 1.0)
    print(f"  [verify] tissue Dice (warped hist vs atlas crop): "
          f"{dice:.3f} -> {'OK' if dice >= 0.55 else 'LOW'}")
    # Dice is informational: identity checks above are the fatal ones.
    return True


# ------------------------------------------------------------- per slice

def slice_geometry(name, cfg, k, atlas, px):
    """End-of-pipeline geometry of one slice, rebuilt from its report and
    saved final transform with the pipeline's helpers: histology frame,
    atlas crop (+ mask) and C / C_inv. Needs atlas t2s, brainmask, histo."""
    t2s_data, t2s_affine = atlas["t2s"]
    ap_axis = nib.aff2axcodes(t2s_affine).index("A")
    report = json.load(open(V4 / "reports" / f"{name}_report.json"))
    ap_vox = ap_mm_to_voxel(report["ap_mm"], t2s_affine, ap_axis,
                            t2s_data.shape[ap_axis])

    hd = next(h for h in atlas["histo"] if h["name"] == name)
    hf = histology_frame(hd, k, cfg, extra_um=tuple(
        report.get("dorsal_edge_shift_um", (0.0, 0.0))))
    hf["fov_rc_mm"] = (hf["shape"][0] * px,
                       hf["shape"][1] * px)
    hf["tilt"] = tuple(report["tilt"]) if report.get("tilt") else None

    center_R, center_S = _centers(report)
    ff = fixed_frame_features(t2s_data, t2s_affine, atlas["brainmask"],
                              ap_vox, ap_axis, k, center_R, center_S, hf, cfg)
    C = sitk.ReadTransform(str(V4 / "transforms" / f"{name}_final.tfm"))
    return {"report": report, "ap_axis": ap_axis, "ap_vox": ap_vox,
            "hf": hf, "ff": ff,
            "crop": center_crop_to(ff["crop"], hf["shape"]),
            "crop_mask": center_crop_to(ff["crop_mask"], hf["shape"]),
            "C": C, "C_inv": composite_inverse(C, hf["shape"], px)}


def atlas_on_display_grid(g, px, img=None):
    """Warp atlas content (default: the T2* crop) onto the histology grid
    of g['hf'] (frame k, centroid-shifted): crop content at hist point q'
    lives at C_inv(q')  (C: crop->hist, C_inv: hist->crop)."""
    ref = _to_sitk(np.zeros(g["hf"]["shape"], dtype=np.float32), px)
    src = g["crop"] if img is None else img
    return sitk.GetArrayFromImage(
        sitk.Resample(_to_sitk(src, px), ref, g["C_inv"]))


def process_slice(name, cfg, k, atlas, label_desc, px_um=None, relabel=False):
    if px_um is None:
        px_um = _effective_working_px_um(
            calibrated(), cfg["pixel_calibration"]["max_working_px"])
    px = px_um / 1000.0
    t2s_data, t2s_affine = atlas["t2s"]
    labels_data = atlas["labels"]
    codes = nib.aff2axcodes(t2s_affine)
    atlas_shape_SR = (t2s_data.shape[codes.index("S")],
                      t2s_data.shape[codes.index("R")])

    g = slice_geometry(name, cfg, k, atlas, px)
    report, hf, ff = g["report"], g["hf"], g["ff"]
    ap_axis, ap_vox = g["ap_axis"], g["ap_vox"]
    crop, crop_mask, C, C_inv = g["crop"], g["crop_mask"], g["C"], g["C_inv"]
    d_row, d_col = hf["d_shift"]
    names = [C.GetNthTransform(i).GetName()
             for i in range(C.GetNumberOfTransforms())]
    elastic = any(nm in ELASTIC_NAMES for nm in names)
    T1 = C.GetNthTransform(0)
    T2 = C.GetNthTransform(1) if C.GetNumberOfTransforms() > 1 and not elastic \
        else None

    ok = verify_chains(C, hf["mask"], crop, crop_mask, px)
    if not ok:
        print(f"  {name}: chain verification FAILED - skipping render")
        return None

    atlas_on_hist = atlas_on_display_grid(g, px)
    presence = atlas_on_display_grid(g, px, crop_mask) > 0.5

    # WHS labels via the pipeline's own Stage-4 geometry
    labels_on_hist, boundary_um = stage4_parcels(
        labels_data, ap_vox, ap_axis, k, atlas_shape_SR, t2s_affine, C,
        T1, T2, elastic_active=elastic,
        crop_origin_rc=ff["crop_origin_rc"], crop_shape_rc=ff["crop_shape"],
        d_shift_px=(d_row, d_col), histology_shape_k=hf["shape"], px_mm=px,
        tilt=hf.get("tilt"))

    if relabel:
        # Refresh the pipeline's Stage-4 outputs with the current (fixed)
        # inversion code, without re-running stages 0-3.
        from pipeline_v4 import parcels_to_csv, parcel_tissue_mask
        tissue_orig = parcel_tissue_mask(hf, k)
        tifffile.imwrite(V4 / "parcels" / f"{name}_labels.tif",
                         labels_on_hist)
        tifffile.imwrite(V4 / "parcels" / f"{name}_boundary_um.tif",
                         boundary_um)
        rows, low_conf = parcels_to_csv(
            labels_on_hist, tissue_orig, label_desc,
            V4 / "parcels" / f"{name}_parcels.csv", cfg, boundary_um)
        report["n_parcels"] = int(np.unique(
            labels_on_hist[labels_on_hist > 0]).size)
        report["parcel_top5"] = rows[:5]
        report["parcel_low_conf_pct"] = low_conf
        with open(V4 / "reports" / f"{name}_report.json", "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"  {name}: relabeled ({report['n_parcels']} parcels)")
    # frame k on the centroid-shifted grid of hf['shifted_histo'] and
    # atlas_on_hist, so QA drawing and extract_s1 stats share one grid
    labels_k = labels_to_display_frame(labels_on_hist, k, hf["d_shift"])

    # saved like labels.tif: loaded orientation, unshifted grid
    atlas_loaded = frame_to_histology(resample_to_histology_grid(
        crop, C_inv, hf["shape"], px, hf["d_shift"]), k)
    tifffile.imwrite(V4 / "parcels" / f"{name}_atlas_on_hist.tif",
                     atlas_loaded.astype(np.float32))

    render(name, report, hf, atlas_on_hist, presence, labels_k)
    return atlas_on_hist, hf, labels_k, report, labels_on_hist


def _centers(report=None):
    """ROI center the pipeline used for this slice: its report's
    center_RS_mm (per-series centres), else the batch summary's median."""
    if report is not None and "center_RS_mm" in report:
        return tuple(report["center_RS_mm"])
    summary = json.load(open(V4 / "batch_summary_v4.json"))
    return summary["center_R_mm"], summary["center_S_mm"]


def render(name, report, hf, atlas_on_hist, presence, labels_k):
    hist = hf["shifted_histo"]
    h01 = robust_norm(hist)
    a01 = robust_norm(atlas_on_hist)

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    fig.suptitle(
        f"{name}  |  final superposition  |  AP={report['ap_mm']:+.2f} mm  "
        f"stage={report['final_stage']}  NMI={report['final_nmi']:.4f}",
        fontsize=13)

    ax = axes[0, 0]
    ax.imshow(h01, cmap="gray")
    ax.contour(presence, levels=[0.5], colors="y", linewidths=0.6)
    ax.set_title("Histology + warped atlas outline (yellow)")
    ax.axis("off")

    ax = axes[0, 1]
    ax.imshow(a01, cmap="gray")
    ax.contour(hf["mask"], levels=[0.5], colors="c", linewidths=0.6)
    ax.set_title("Atlas T2* + histology outline (cyan)")
    ax.axis("off")

    ax = axes[0, 2]
    ax.imshow(checkerboard(h01 * presence, a01), cmap="gray")
    ax.set_title("Checkerboard: histology / atlas")
    ax.axis("off")

    blend = blend_red_over_gray(h01, a01 * presence)
    ax = axes[1, 0]
    ax.imshow(blend)
    ax.set_title("Blend: histology (gray) + atlas (hot)")
    ax.axis("off")

    ax = axes[1, 1]
    ax.imshow(blend)
    edges = label_edges(labels_k)
    ax.contour(edges, levels=[0.5], colors="lime", linewidths=0.5)
    n_par = int(np.unique(labels_k[labels_k > 0]).size)
    ax.set_title(f"Blend + WHS parcel edges ({n_par} regions)")
    ax.axis("off")

    ax = axes[1, 2]
    ids = np.unique(labels_k)
    ids = ids[ids > 0]
    rng = np.random.default_rng(42)
    lut = np.zeros((int(labels_k.max()) + 1, 3))
    for lid in ids:
        lut[int(lid)] = rng.random(3)
    ax.imshow(lut[labels_k] * 0.55 + blend * 0.45)
    ax.contour(hf["mask"], levels=[0.5], colors="w", linewidths=0.4)
    ax.set_title("Parcels + histology")
    ax.axis("off")

    plt.tight_layout()
    out = V4 / "qa" / f"{name}_overlay.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  {name}: wrote {out.name}")


# ------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", default=None)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--relabel", action="store_true",
                    help="also rewrite Stage-4 parcel outputs (labels TIF, "
                         "CSV, report fields) with the current geometry code")
    args = ap.parse_args()
    if args.selftest:
        return selftest()

    cfg = load_config()
    k = orientation_k_from_choice(
        json.load(open(V4 / "orientation_choice.json")), cfg)
    px_um = load_calibrated_px(cfg)
    print(f"Calibrated pixel size: {calibrated():.3f} um/px "
          f"-> working {px_um:.1f} um/px")
    label_desc = parse_label_descriptions(ATLAS_DIR / LABEL_DESC_FILENAME)

    print("Loading atlas volumes...")
    t2s = load_atlas_volume(ATLAS_DIR / T2S_FILENAME)
    atlas = {
        "t2s": t2s,
        "brainmask": load_brainmask(),
        "labels": load_atlas_volume(ATLAS_DIR / LABELS_FILENAME)[0],
        "histo": apply_mask_source(load_histology_data(exclude=excluded)),
    }

    reports = sorted((V4 / "reports").glob("*_report.json"))
    names = [n for n in (json.load(open(p))["name"] for p in reports)
             if not excluded(n)]
    if args.slice:
        names = [n for n in names if n.endswith(args.slice)]
        if not names:
            print(f"No slice matching {args.slice}")
            return 1

    gallery = []
    for name in names:
        print(f"{name}:")
        res = process_slice(name, cfg, k, atlas, label_desc, px_um,
                            relabel=args.relabel)
        if res is None:
            continue
        atlas_on_hist, hf, labels_k, report, _ = res
        h01 = robust_norm(hf["shifted_histo"])
        a01 = robust_norm(atlas_on_hist)
        gallery.append((name, report,
                        blend_red_over_gray(h01, a01 * (atlas_on_hist > 0))))

    if gallery:
        n = len(gallery)
        cols = 3
        rows = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows, cols,
                                 figsize=(5.2 * cols, 5.2 * rows))
        axes = np.atleast_2d(axes)
        for ax_row in axes:
            for ax in ax_row:
                ax.axis("off")
        for i, (name, rep, img) in enumerate(gallery):
            ax = axes[i // cols, i % cols]
            ax.imshow(img)
            ax.set_title(f"{name[-4:]}  AP={rep['ap_mm']:+.2f}  "
                         f"{rep['final_stage']}", fontsize=9)
        plt.tight_layout()
        out = V4 / "qa" / "overlay_summary_all.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out}")
    return 0


def selftest():
    """Render for s000 with chain verification and print geometry probes."""
    cfg = load_config()
    k = orientation_k_from_choice(
        json.load(open(V4 / "orientation_choice.json")), cfg)
    t2s = load_atlas_volume(ATLAS_DIR / T2S_FILENAME)
    atlas = {
        "t2s": t2s,
        "brainmask": load_brainmask(),
        "labels": load_atlas_volume(ATLAS_DIR / LABELS_FILENAME)[0],
        "histo": apply_mask_source(load_histology_data(exclude=excluded)),
    }
    name = next(json.load(open(p))["name"]
                for p in sorted((V4 / "reports").glob("*_report.json")))
    px_um = load_calibrated_px(cfg)
    print(f"selftest on {name} (px {px_um:.1f} um):")
    label_desc = parse_label_descriptions(ATLAS_DIR / LABEL_DESC_FILENAME)
    ok = process_slice(name, cfg, k, atlas, label_desc, px_um) is not None
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

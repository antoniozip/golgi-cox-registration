#!/usr/bin/env python3
"""
Extract the primary somatosensory cortex (S1) from the registered slices.

Purpose
-------
Use the S1 parcels as a focused registration check: S1 is a large, highly
structured cortical region whose location on the histology is easy to judge
by eye. For every slice this tool

  1. reads the pipeline's WHS labels (v4/parcels/<name>_labels.tif) and
     rebuilds only the atlas warp for the blend panels, with
     make_overlay.py's helpers and chain verification (no relabelling,
     no overlay re-render),
  2. extracts the WHS S1 subregions present at that AP level
     (417 forelimb, 418 dysgranular, 420 face, 423 hindlimb,
      425 barrel field, 429 trunk),
  3. writes per-slice S1 masks (v4/s1/<name>_s1_mask.tif) and a combined
     CSV (v4/s1/s1_extraction.csv),
  4. renders per-slice QA figures (full view + zoom on S1) and a
     cross-slice summary strip (v4/qa/s1_check/).

Usage:
  python extract_s1.py               # all slices
  python extract_s1.py --slice s000  # one slice
"""

import argparse
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile

from pipeline import PROJECT_ROOT, load_histology_data
from pipeline_v4 import (
    ATLAS_DIR, T2S_FILENAME, load_atlas_volume, load_brainmask,
    load_config, calibrated_pixel_um, apply_mask_source, excluded,
    orientation_k_from_choice, labels_to_display_frame,
)
import make_overlay as mo

V4 = PROJECT_ROOT / "v4"
OUT = V4 / "s1"
QA = V4 / "qa" / "s1_check"

# WHS v4 S1 subregion ids (from atlas/WHS_SD_rat_atlas_v4.label)
S1_IDS = {
    417: "S1 forelimb",
    418: "S1 dysgranular",
    420: "S1 face",
    423: "S1 hindlimb",
    425: "S1 barrel field",
    429: "S1 trunk",
}
# user-requested star of the show: hindlimb (more familiar); everything else
# is muted context.  Atlas AP extent of hindlimb: +0.86 .. -1.52 mm.
S1_STAR = 423
S1_COLORS = {
    417: "#37b6ff",   # muted blue
    418: "#c98a3a",   # muted ochre
    420: "#c94f9e",   # muted magenta
    423: "#ff2400",   # BOLD red-orange: the highlighted subregion
    425: "#d9b200",   # muted gold
    429: "#8a5fd0",   # muted violet
}
S1_STAR_RANGE_MM = (0.86, -1.52)   # atlas AP extent of hindlimb


def s1_union(labels):
    m = np.zeros(labels.shape, dtype=bool)
    for lid in S1_IDS:
        m |= labels == lid
    return m


def bbox_of(mask, pad, shape):
    rs, cs = np.where(mask)
    if rs.size == 0:
        return None
    r0 = max(int(rs.min()) - pad, 0)
    r1 = min(int(rs.max()) + pad, shape[0])
    c0 = max(int(cs.min()) - pad, 0)
    c1 = min(int(cs.max()) + pad, shape[1])
    return r0, r1, c0, c1


def tissue_midline_row(tissue):
    """Independent midline estimate: the row that splits tissue area 50/50
    (the midline runs horizontally; hemispheres are stacked vertically)."""
    areas = tissue.sum(axis=1)
    cum = np.cumsum(areas)
    return int(np.searchsorted(cum, cum[-1] / 2.0))


def hemi_symmetry(labels_k, lid, tissue, mid_row, px_mm):
    """Bilateral-symmetry metrics for one S1 subregion.

    Returns (top_px, bot_px, area_ratio, top_dist_mm, bot_dist_mm,
    dist_asym_mm) or None when the label does not form exactly the two
    hemispheric components expected for a bilateral structure.
    """
    from scipy import ndimage
    m = labels_k == lid
    cc, n = ndimage.label(m)
    if n < 2:
        return None
    sizes = np.array(ndimage.sum(m, cc, range(1, n + 1)))
    order = np.argsort(sizes)[::-1]
    if sizes[order[0]] < 0.05 * sizes.sum():
        return None                     # fragmented, not two hemispheres
    comps = []
    for idx in order[:2]:
        rs = np.where(cc == idx + 1)[0]
        comps.append((sizes[idx], float(rs.mean())))
    comps.sort(key=lambda t: t[1])      # top first (smaller row)
    (a, ra), (b, rb) = comps
    d_top = abs(ra - mid_row) * px_mm
    d_bot = abs(rb - mid_row) * px_mm
    return (int(a), int(b), a / max(b, 1), d_top, d_bot, abs(d_top - d_bot))


def load_slice_outputs(name, cfg, k, atlas, px_mm):
    """Warped atlas, histology frame, labels (display grid and saved) and
    report of one slice, or None when the chain verification fails.

    Labels come from the pipeline's labels.tif (loaded orientation,
    unshifted grid) mapped onto the display grid of hf['shifted_histo'];
    the atlas is warped directly onto that shifted grid, which reaches
    atlas content beyond the unshifted atlas_on_hist.tif.
    """
    g = mo.slice_geometry(name, cfg, k, atlas, px_mm)
    hf = g["hf"]
    if not mo.verify_chains(g["C"], hf["mask"], g["crop"], g["crop_mask"],
                            px_mm):
        return None
    labels_on_hist = tifffile.imread(V4 / "parcels" / f"{name}_labels.tif")
    labels_k = labels_to_display_frame(labels_on_hist, k, hf["d_shift"])
    return (mo.atlas_on_display_grid(g, px_mm), hf, labels_k, g["report"],
            labels_on_hist)


def process(name, cfg, k, atlas, px_um, rows):
    px_mm = px_um / 1000.0
    print(f"{name}:")
    res = load_slice_outputs(name, cfg, k, atlas, px_mm)
    if res is None:
        print(f"  {name}: chain verification failed - skipped")
        return None
    atlas_on_hist, hf, labels_k, report, labels_on_hist = res

    hist = hf["shifted_histo"]
    h01 = mo.robust_norm(hist)
    tissue = hf["mask"] > 0.5
    n_tissue = int(tissue.sum())

    blend = mo.blend_red_over_gray(
        h01, mo.robust_norm(atlas_on_hist) * (atlas_on_hist > 0))

    s1 = s1_union(labels_k)
    present = [lid for lid in S1_IDS if (labels_k == lid).any()]
    bb = bbox_of(s1, pad=70, shape=hist.shape)
    if bb is None:            # no S1 at this AP (frontal pole): full view
        bb = (0, hist.shape[0], 0, hist.shape[1])

    # ---- stats ----
    mid_row = tissue_midline_row(tissue)
    sym = {}
    for lid in present:
        m = labels_k == lid
        n = int(m.sum())
        h = hemi_symmetry(labels_k, lid, tissue, mid_row, px_mm)
        sym[lid] = h
        rows.append({
            "slice": name,
            "ap_mm": report["ap_mm"],
            "label_id": lid,
            "subregion": S1_IDS[lid],
            "pixels": n,
            "area_mm2": round(n * px_mm * px_mm, 3),
            "pct_of_tissue": round(100.0 * n / max(n_tissue, 1), 2),
            "mean_hist_intensity": round(float(hist[m].mean()), 1),
            "tissue_mean_intensity": round(float(hist[tissue].mean()), 1),
            "hemi_top_px": h[0] if h else "",
            "hemi_bot_px": h[1] if h else "",
            "hemi_area_ratio": round(h[2], 3) if h else "",
            "hemi_dist_top_mm": round(h[3], 3) if h else "",
            "hemi_dist_bot_mm": round(h[4], 3) if h else "",
            "hemi_dist_asym_mm": round(h[5], 3) if h else "",
        })
    s1_pct = 100.0 * int(s1.sum()) / max(n_tissue, 1)
    print(f"  S1 subregions present: {[S1_IDS[l] for l in present]}")
    print(f"  S1 total: {int(s1.sum())} px = {s1_pct:.1f}% of tissue "
          f"({int(s1.sum()) * px_mm * px_mm:.2f} mm2)")
    for lid in present:
        h = sym[lid]
        if h:
            print(f"    {S1_IDS[lid]:14s} hemi px {h[0]}/{h[1]} "
                  f"(ratio {h[2]:.2f}), midline dist "
                  f"{h[3]:.2f}/{h[4]:.2f} mm (asym {h[5]:.2f} mm)")
        else:
            print(f"    {S1_IDS[lid]:14s} not two clean hemispheric comps")

    # ---- save mask ----
    OUT.mkdir(parents=True, exist_ok=True)
    # like labels.tif: loaded orientation, unshifted grid (labels_k is the
    # centroid-shifted display frame)
    tifffile.imwrite(OUT / f"{name}_s1_mask.tif",
                     s1_union(labels_on_hist).astype(np.uint8))

    # ---- figure ----
    fig, axes = plt.subplots(1, 4, figsize=(21, 6.2))
    fig.suptitle(
        f"{name}  |  S1 registration check  |  AP={report['ap_mm']:+.2f} mm  "
        f"stage={report['final_stage']}  Dice={report.get('dice', float('nan')):.2f}",
        fontsize=13)

    def draw_contours(ax, zoom=False):
        for lid in present:
            m = labels_k == lid
            star = lid == S1_STAR
            lw = 2.4 if star else 0.9
            ax.contour(m.astype(float), levels=[0.5],
                       colors=S1_COLORS[lid], linewidths=lw)
            if not zoom:
                ax.contourf(m.astype(float), levels=[0.5, 1.0],
                            colors=S1_COLORS[lid],
                            alpha=0.30 if star else 0.10)

    # 1. full histology + S1
    ax = axes[0]
    ax.imshow(h01, cmap="gray")
    draw_contours(ax)
    ax.contour(tissue.astype(float), levels=[0.5], colors="w", linewidths=0.4)
    star_note = ("S1 HINDLIMB absent here - atlas range "
                 f"{S1_STAR_RANGE_MM[1]:+.2f}..{S1_STAR_RANGE_MM[0]:+.2f} mm"
                 if S1_STAR not in present else "")
    ax.set_title("Histology + S1 subregions (BOLD = hindlimb) " + star_note,
                 fontsize=11)
    ax.axis("off")

    # 2. zoom: histology + S1
    ax = axes[1]
    ax.imshow(h01[bb[0]:bb[1], bb[2]:bb[3]], cmap="gray")
    for lid in present:
        m = labels_k == lid
        ax.contour(m[bb[0]:bb[1], bb[2]:bb[3]].astype(float), levels=[0.5],
                   colors=S1_COLORS[lid], linewidths=1.4)
    ax.set_title("Zoom: S1 on histology (BOLD = hindlimb)", fontsize=11)
    ax.axis("off")

    # 3. full blend + all parcel edges + S1 contours
    ax = axes[2]
    ax.imshow(blend)
    ax.contour(mo.label_edges(labels_k).astype(float), levels=[0.5],
               colors="lime", linewidths=0.4)
    draw_contours(ax)
    ax.set_title("yellow/hot = ATLAS, gray = histology (S1 colored, "
                 "BOLD = hindlimb)", fontsize=11)
    ax.axis("off")

    # 4. zoom: blend + S1 (neuron texture inside S1)
    ax = axes[3]
    ax.imshow(blend[bb[0]:bb[1], bb[2]:bb[3]])
    for lid in present:
        m = labels_k == lid
        ax.contour(m[bb[0]:bb[1], bb[2]:bb[3]].astype(float), levels=[0.5],
                   colors=S1_COLORS[lid], linewidths=1.4)
    ax.set_title("Zoom: S1 on blend (yellow = ATLAS)", fontsize=11)
    ax.axis("off")

    plt.tight_layout()
    out = QA / f"{name}_s1_check.png"
    plt.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}")

    return {"name": name, "report": report, "h01": h01, "blend": blend,
            "labels_k": labels_k, "present": present, "bb": bb, "s1": s1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", default=None)
    args = ap.parse_args()

    cfg = load_config()
    k = orientation_k_from_choice(
        json.load(open(V4 / "orientation_choice.json")), cfg)
    px_um = mo.load_calibrated_px(cfg)
    print(f"Calibrated pixel size: {calibrated_pixel_um():.3f} um/px "
          f"-> working {px_um:.1f} um/px")

    print("Loading atlas volumes...")
    atlas = {
        "t2s": load_atlas_volume(ATLAS_DIR / T2S_FILENAME),
        "brainmask": load_brainmask(),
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

    QA.mkdir(parents=True, exist_ok=True)
    rows = []
    done = []
    for name in names:
        r = process(name, cfg, k, atlas, px_um, rows)
        if r is not None:
            done.append(r)

    # ---- CSV ----
    if rows:
        with open(OUT / "s1_extraction.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {OUT / 's1_extraction.csv'} ({len(rows)} rows)")

    # ---- summary strip: zoom panels across slices ----
    done = [r for r in done if r["present"]]   # strip: slices with S1
    if done:
        n = len(done)
        fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 7.4),
                                 squeeze=False)
        axes = np.asarray(axes).reshape(2, n)
        for j, r in enumerate(done):
            bb = r["bb"]
            ax = axes[0, j]
            ax.imshow(r["h01"][bb[0]:bb[1], bb[2]:bb[3]], cmap="gray")
            for lid in r["present"]:
                m = r["labels_k"] == lid
                ax.contour(m[bb[0]:bb[1], bb[2]:bb[3]].astype(float),
                           levels=[0.5], colors=S1_COLORS[lid], linewidths=1.1)
            ax.set_title(f"{r['name'][-4:]} AP={r['report']['ap_mm']:+.2f}",
                         fontsize=9)
            ax.axis("off")
            ax = axes[1, j]
            ax.imshow(r["blend"][bb[0]:bb[1], bb[2]:bb[3]])
            for lid in r["present"]:
                m = r["labels_k"] == lid
                ax.contour(m[bb[0]:bb[1], bb[2]:bb[3]].astype(float),
                           levels=[0.5], colors=S1_COLORS[lid], linewidths=1.1)
            ax.axis("off")
        fig.suptitle("S1 (primary somatosensory cortex) across the series - "
                     "top: histology + S1 contours, bottom: blend", fontsize=11)
        plt.tight_layout()
        out = QA / "s1_summary_strip.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

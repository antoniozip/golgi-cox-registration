#!/usr/bin/env python3
"""
Estimate the anterior-posterior (AP) position of every slide (series).

A series is the sections of one slide, named <series>_sNNN: consecutive
sections `spacing` mm apart with s000 the most anterior (the vetrino3
finding, analysis-output/section_spacing/). For every section, the
pipeline metric (gradient NMI, histology_frame vs fixed_frame_features,
both centroid-aligned) is scored on an AP x pixel-size grid; then

  - one pixel size p is shared by all sections (same scanner), and
  - each series gets the first-section AP a maximising
        J_series(a; p) = sum_i NMI_i(a - spacing * i; p)
    (every section must overlap the atlas brain by >= 80 % there).

Outputs (analysis-output/series_ap/):
  nmi_grid.npz          per-section NMI / coverage on the grid
  series_ap.json        p, per-series AP of s000, confidence, per-section fit
  series_ap_qa.png      J curves + first/last section beside the atlas
  config_snippet.yaml   ap_prior.series_first_ap_mm block for config_v4.yaml

Usage:
  python estimate_series_ap.py          # score all slices, fit, plot
  python estimate_series_ap.py --fit    # re-fit / re-plot from nmi_grid.npz
"""

import argparse
import json
import multiprocessing as mp
import re
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from pipeline import load_histology_data
from pipeline_v4 import (
    ATLAS_DIR, PROJECT_ROOT, T2S_FILENAME, apply_mask_source, ap_mm_to_voxel,
    center_crop_to, fixed_frame_features, histology_frame, load_atlas_volume,
    excluded, load_brainmask, load_config, orientation_k_from_choice, series_of,
    set_pixel_scale, weighted_nmi,
)

OUT = PROJECT_ROOT / "analysis-output" / "series_ap"
AP_GRID = np.round(np.arange(6.0, -7.001, -0.1), 2)       # mm, WHS
P_GRID = np.round(np.arange(6.0, 7.201, 0.2), 2)          # um / px
A_FINE = np.round(np.arange(6.0, -7.001, -0.02), 3)       # s000 AP search
MIN_COVERAGE = 0.8

_W = {}                                  # worker globals (fork-inherited)


def _atlas_centroids(t2s, aff, bm, ap_axis):
    codes = nib.aff2axcodes(aff)
    R, S = codes.index("R"), codes.index("S")
    out = {}
    for ap in AP_GRID:
        v = ap_mm_to_voxel(float(ap), aff, ap_axis, t2s.shape[ap_axis])
        # basic indexing: np.take would copy the whole read-only memmap
        sl = bm[(slice(None),) * ap_axis + (v,)] > 0.5
        axes = [a for a in range(3) if a != ap_axis]
        c = np.argwhere(sl).mean(axis=0)
        pos = dict(zip(axes, c))
        out[float(ap)] = (v, aff[R, 3] + pos[R] * aff[R, R],
                          aff[S, 3] + pos[S] * aff[S, S])
    return out


def _score_slice(i):
    """NMI and coverage of one section on the P_GRID x AP_GRID grid."""
    hd, cfg, k = _W["histo"][i], _W["cfg"], _W["k"]
    t2s, aff, bm, ap_axis, cent = (_W["t2s"], _W["aff"], _W["bm"],
                                   _W["ap_axis"], _W["cent"])
    nmi = np.full((len(P_GRID), len(AP_GRID)), np.nan)
    cov = np.zeros_like(nmi)
    for jp, p in enumerate(P_GRID):
        set_pixel_scale(float(p))
        hf = histology_frame(hd, k, cfg)
        px = hf["px_um"] / 1000.0
        hf["fov_rc_mm"] = (hf["shape"][0] * px, hf["shape"][1] * px)
        for ja, ap in enumerate(AP_GRID):
            v, cR, cS = cent[float(ap)]
            ff = fixed_frame_features(t2s, aff, bm, v, ap_axis, k, cR, cS,
                                      hf, cfg)
            ov = hf["mask"] & ff["mask"]
            cov[jp, ja] = ov.sum() / max(hf["mask"].sum(), 1)
            nmi[jp, ja] = weighted_nmi(hf["hgrad"], ff["grad"], ov)
    return nmi, cov


def score_all(only=None):
    """Score every section, or only those whose name matches the regex ``only``
    and merge them into the saved grid (rows of the same name are replaced)."""
    cfg = load_config()
    k = orientation_k_from_choice(
        json.load(open(PROJECT_ROOT / "v4" / "orientation_choice.json")), cfg)
    t2s, aff = load_atlas_volume(ATLAS_DIR / T2S_FILENAME)
    bm = load_brainmask()
    ap_axis = nib.aff2axcodes(aff).index("A")
    histo = apply_mask_source(load_histology_data(exclude=excluded), cfg)
    if only:
        histo = [h for h in histo if re.search(only, h["name"])]
    _W.update(histo=histo, cfg=cfg, k=k, t2s=t2s, aff=aff, bm=bm,
              ap_axis=ap_axis, cent=_atlas_centroids(t2s, aff, bm, ap_axis))
    with ProcessPoolExecutor(min(len(histo), mp.cpu_count()),
                             mp_context=mp.get_context("fork")) as ex:
        res = []
        for i, r in enumerate(ex.map(_score_slice, range(len(histo)))):
            res.append(r)
            print(f"  scored {histo[i]['name']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    names = [h["name"] for h in histo]
    groups = [h["group"] for h in histo]
    nmi = [r[0] for r in res]
    cov = [r[1] for r in res]
    if only and (OUT / "nmi_grid.npz").exists():
        old = np.load(OUT / "nmi_grid.npz")
        keep = [i for i, n in enumerate(old["names"]) if n not in set(names)]
        names = [str(old["names"][i]) for i in keep] + names
        groups = [str(old["groups"][i]) for i in keep] + groups
        nmi = [old["nmi"][i] for i in keep] + nmi
        cov = [old["cov"][i] for i in keep] + cov
    np.savez_compressed(
        OUT / "nmi_grid.npz", names=np.array(names), groups=np.array(groups),
        ap_grid=AP_GRID, p_grid=P_GRID, nmi=np.array(nmi), cov=np.array(cov))


def _series_curve(N, idx, spacing):
    """J(a) over A_FINE for one series at one pixel size; NaN where any
    section lacks coverage. N: (n_sections, n_ap) with NaN = no coverage."""
    tot = np.zeros(len(A_FINE))
    x = AP_GRID[::-1]                                  # np.interp: ascending
    for row, i in zip(N, idx):
        # NaN (no coverage) propagates to every a whose section falls next
        # to an uncovered grid AP
        tot += np.interp(A_FINE - spacing * i, x, row[::-1],
                         left=np.nan, right=np.nan)
    return tot


def fit(spacing):
    z = np.load(OUT / "nmi_grid.npz")
    names, groups = list(z["names"]), list(z["groups"])
    N = np.where(z["cov"] >= MIN_COVERAGE, z["nmi"], np.nan)  # (s, p, ap)
    series = OrderedDict()
    cfg = load_config()
    for j, n in enumerate(names):
        if excluded(str(n), cfg):         # rows scored before the slide was
            continue                      # excluded stay in the grid
        s, i = series_of(n)
        series.setdefault(s, []).append((i, j))

    # shared pixel size: maximise the summed per-series optimum
    J = {s: np.array([_series_curve(N[[j for _, j in m], jp],
                                    [i for i, _ in m], spacing)
                      for jp in range(len(P_GRID))])
         for s, m in series.items()}
    total = np.array([sum(np.nanmax(J[s][jp]) if np.isfinite(J[s][jp]).any()
                          else 0.0 for s in series)
                      for jp in range(len(P_GRID))])
    jp = int(np.argmax(total))
    res = {"pixel_um": float(P_GRID[jp]), "spacing_mm": spacing,
           "total_by_pixel_um": dict(zip(P_GRID.tolist(), total.tolist())),
           "series": OrderedDict()}
    res["unfit"] = {}
    for s, m in series.items():
        curve = J[s][jp]
        if not np.isfinite(curve).any():
            # one odd slide (cut, torn or off-axis) must not stop the other
            # series: record it for review instead of aborting the fit
            res["unfit"][s] = (f"no AP where every section overlaps the atlas "
                               f"brain by {MIN_COVERAGE:.0%}")
            print(f"  UNFIT {s}: {res['unfit'][s]}", flush=True)
            continue
        ka = int(np.nanargmax(curve))
        a_hat = float(A_FINE[ka])
        far = np.abs(A_FINE - a_hat) > 0.5
        second = np.nanmax(np.where(far, curve, np.nan)) \
            if np.isfinite(curve[far]).any() else np.nan
        own_p = [float(np.nanmax(J[s][q])) if np.isfinite(J[s][q]).any()
                 else -np.inf for q in range(len(P_GRID))]
        secs = []
        for i, j in sorted(m):
            row = N[j, jp]
            kb = int(np.nanargmax(row)) if np.isfinite(row).any() else None
            secs.append({"name": names[j], "index": i,
                         "ap_fit_mm": round(a_hat - spacing * i, 3),
                         "ap_best_single_mm": (float(AP_GRID[kb])
                                               if kb is not None else None)})
        res["series"][s] = {
            "group": groups[m[0][1]], "n_sections": len(m),
            "ap_s000_mm": a_hat,
            "confidence_ratio": (float(curve[ka] / second)
                                 if np.isfinite(second) else None),
            "best_own_pixel_um": float(P_GRID[int(np.argmax(own_p))]),
            "sections": secs}
    with open(OUT / "series_ap.json", "w") as f:
        json.dump(res, f, indent=1)
    with open(OUT / "config_snippet.yaml", "w") as f:
        f.write(f"# estimate_series_ap.py: shared pixel {res['pixel_um']} "
                f"um/px, spacing {spacing} mm\n  series_first_ap_mm:\n")
        for s, r in res["series"].items():
            f.write(f"    {s}: {r['ap_s000_mm']:.2f}\n")
    return res, J, jp


def plot(res, J, jp):
    cfg = load_config()
    k = orientation_k_from_choice(
        json.load(open(PROJECT_ROOT / "v4" / "orientation_choice.json")), cfg)
    t2s, aff = load_atlas_volume(ATLAS_DIR / T2S_FILENAME)
    bm = load_brainmask()
    ap_axis = nib.aff2axcodes(aff).index("A")
    histo = {h["name"]: h for h in
             apply_mask_source(load_histology_data(exclude=excluded), cfg)}
    set_pixel_scale(res["pixel_um"])
    cent = _atlas_centroids(t2s, aff, bm, ap_axis)
    ser = list(res["series"].items())
    fig, axes = plt.subplots(len(ser), 5, figsize=(17, 2.6 * len(ser)),
                             squeeze=False)

    def pair(name, ap):
        hf = histology_frame(histo[name], k, cfg)
        px = hf["px_um"] / 1000.0
        hf["fov_rc_mm"] = (hf["shape"][0] * px, hf["shape"][1] * px)
        near = float(AP_GRID[np.argmin(np.abs(AP_GRID - ap))])
        v, cR, cS = cent[near]
        v = ap_mm_to_voxel(float(ap), aff, ap_axis, t2s.shape[ap_axis])
        ff = fixed_frame_features(t2s, aff, bm, v, ap_axis, k, cR, cS, hf, cfg)
        return hf["shifted_histo"], center_crop_to(ff["crop"], hf["shape"])

    def show(ax, a, title):
        nz = a[a > 0]
        lo, hi = np.percentile(nz, [1, 99.5]) if nz.size else (0, 1)
        ax.imshow(np.clip((a - lo) / (hi - lo + 1e-9), 0, 1), cmap="gray")
        ax.set_title(title, fontsize=7)
        ax.axis("off")

    for r, (s, info) in enumerate(ser):
        ax = axes[r, 0]
        ax.plot(A_FINE, J[s][jp] / info["n_sections"], lw=1)
        ax.axvline(info["ap_s000_mm"], color="C3", lw=0.8)
        ax.invert_xaxis()
        ax.set_title(f"{s}: s000 at {info['ap_s000_mm']:+.2f} mm "
                     f"(conf {info['confidence_ratio'] or float('nan'):.2f})",
                     fontsize=7)
        ax.tick_params(labelsize=6)
        first, last = info["sections"][0], info["sections"][-1]
        for c, sec in ((1, first), (3, last)):
            h, a = pair(sec["name"], sec["ap_fit_mm"])
            show(axes[r, c], h, f"{sec['name'][-4:]} histology")
            show(axes[r, c + 1], a, f"atlas {sec['ap_fit_mm']:+.2f} mm")
    fig.suptitle(f"Per-slide AP fit (shared pixel {res['pixel_um']} um/px, "
                 f"{res['spacing_mm']} mm spacing): mean section NMI vs "
                 f"s000 AP; first and last section beside the atlas",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "series_ap_qa.png", dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true",
                    help="re-fit and re-plot from the saved grid")
    ap.add_argument("--only", default=None,
                    help="regex: score only matching sections and merge them "
                         "into the saved grid")
    args = ap.parse_args()
    if not args.fit:
        score_all(args.only)
    spacing = load_config()["ap_prior"]["slice_spacing_mm"]
    res, J, jp = fit(spacing)
    print(f"shared pixel size {res['pixel_um']} um/px")
    for s, r in res["series"].items():
        print(f"  {s:24s} {r['group']:8s} n={r['n_sections']} "
              f"s000 AP {r['ap_s000_mm']:+.2f} mm  conf "
              f"{r['confidence_ratio'] or float('nan'):.2f}  own-best p "
              f"{r['best_own_pixel_um']}")
    plot(res, J, jp)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()

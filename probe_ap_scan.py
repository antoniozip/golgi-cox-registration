#!/usr/bin/env python3
"""Unrestricted AP scan: where does NMI actually peak for each slice?

The pipeline refines AP only +/-0.2 mm around the section-order prior
(s000=+2.5 mm). If the prior level is wrong, every slice inherits the bias
and S1-hindlimb (atlas AP +0.86..-1.52) can never match. This probe scores
the registered in-plane pose across the WHOLE anterior forebrain range.
"""
import json
import sys

import nibabel as nib
import numpy as np

import make_overlay as mo
from pipeline import load_atlas_volume, load_brainmask, load_histology_data
from pipeline_v4 import (
    ATLAS_DIR, T2S_FILENAME, LABELS_FILENAME, load_config,
    histology_frame, fixed_frame_features, center_crop_to, ap_mm_to_voxel,
    weighted_nmi, apply_mask_source, orientation_k_from_choice,
)

V4 = mo.V4


def scan(name, cfg, k, t2s, t2s_affine, brainmask, hd, px_um, ap_lo=-2.0,
         ap_hi=4.6, step=0.1):
    px = px_um / 1000.0
    hf = histology_frame(hd, k, cfg)
    hf["fov_rc_mm"] = (hf["shape"][0] * px, hf["shape"][1] * px)
    codes = nib.aff2axcodes(t2s_affine)
    ap_axis = codes.index("A")
    center_R, center_S = mo._centers()

    rows = []
    for ap in np.arange(ap_lo, ap_hi + 1e-9, step):
        ap_vox = ap_mm_to_voxel(float(ap), t2s_affine, ap_axis,
                                t2s.shape[ap_axis])
        ff = fixed_frame_features(t2s, t2s_affine, brainmask, ap_vox,
                                  ap_axis, k, center_R, center_S, hf, cfg)
        crop = center_crop_to(ff["crop"], hf["shape"])
        crop_mask = center_crop_to(ff["crop_mask"], hf["shape"])
        m = hf["mask"] > 0.5
        overlap = m & (crop_mask > 0.5)
        n_overlap = int(overlap.sum())
        n_h = int(m.sum())
        # NMI plus overlap accounting - a shrinking atlas section inflates
        # NMI by cutting the joint histogram, so weight the verdict by how
        # much of the histology the atlas crop still covers.
        score = weighted_nmi(hf["hgrad"], crop, overlap)
        cov = n_overlap / max(n_h, 1)
        rows.append({"ap": float(ap), "nmi": float(score),
                     "overlap_frac": float(cov),
                     "weighted": float(score) * float(cov)})
    return rows


def main():
    cfg = load_config()
    k = orientation_k_from_choice(
        json.load(open(V4 / "orientation_choice.json")), cfg)
    t2s, t2s_affine = load_atlas_volume(ATLAS_DIR / T2S_FILENAME)
    brainmask = load_brainmask()
    histo = apply_mask_source(load_histology_data())

    # fresh calibration from the CURRENT masks (ignore any stale json)
    import nibabel as nib
    codes = nib.aff2axcodes(t2s_affine)
    from pipeline_v4 import calibrate_pixel_size, calibrated_pixel_um, \
        _effective_working_px_um
    p_um, cal = calibrate_pixel_size(
        histo, t2s, t2s_affine, brainmask, codes.index("A"),
        cfg["ap_prior"]["first_slice_ap_mm"], cfg)
    px_um = _effective_working_px_um(
        p_um, cfg["pixel_calibration"]["max_working_px"])
    print(f"fresh calibration: {p_um:.3f} um/px ({cal['method']}, "
          f"{cal['n_used']}/{len(histo)} valid) -> working {px_um:.2f}")
    set_scale = calibrated_pixel_um

    targets = sys.argv[1:] or ["s000", "s001", "s004"]
    for tgt in targets:
        hd = next(h for h in histo if h["name"].endswith(tgt))
        print(f"\n=== {hd['name']} ===")
        rows = scan(hd["name"], cfg, k, t2s, t2s_affine, brainmask, hd, px_um)
        nmi = np.array([r["nmi"] for r in rows])
        aps = np.array([r["ap"] for r in rows])
        cov = np.array([r["overlap_frac"] for r in rows])
        order = np.argsort(nmi)[::-1][:8]
        print("top AP levels by raw NMI (with atlas-coverage check):")
        for i in order:
            flag = "  <-- coverage collapsed" if cov[i] < 0.5 else ""
            print(f"  AP {aps[i]:+5.2f}  NMI {nmi[i]:.4f}  "
                  f"atlas covers {cov[i]*100:4.0f}% of tissue{flag}")
        print("curve (0.4 mm bins: NMI / coverage%):")
        for ap in np.arange(-2.0, 4.6, 0.4):
            sel = np.abs(aps - ap) < 0.05
            if sel.any():
                i = np.where(sel)[0][0]
                print(f"  {ap:+5.2f}: {nmi[i]:.4f}  {cov[i]*100:3.0f}%")


if __name__ == "__main__":
    main()

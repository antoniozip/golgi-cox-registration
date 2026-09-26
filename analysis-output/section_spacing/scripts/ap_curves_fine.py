"""Scale-consistent AP scan (read-only, prints only).

probe_ap_scan.py calibrates the pixel size ONCE at the configured prior AP,
then scores every AP at that scale. The atlas brain cross-section changes
by ~2x over the scanned range, so that scale is only right near the prior.
Here, at EVERY candidate AP:
  - the pixel size is re-derived by area conservation at that AP
    (pipeline_v4.calibrate_pixel_size on this slice alone),
  - the atlas crop is centred on the brainmask centroid at that AP
    (the histology is centroid-aligned by histology_frame()),
then the same weighted gradient NMI + coverage as the probe is computed.
"""
import json
import sys

import nibabel as nib
import numpy as np

sys.path.insert(0, "/media/antonio/data/golgi-cox-registration")
from pipeline import load_atlas_volume, load_brainmask, load_histology_data  # noqa: E402
from pipeline_v4 import (  # noqa: E402
    ATLAS_DIR, T2S_FILENAME, PROJECT_ROOT, load_config, apply_mask_source,
    calibrate_pixel_size, histology_frame, fixed_frame_features,
    center_crop_to, ap_mm_to_voxel, weighted_nmi,
)

AP_GRID = np.round(np.arange(0.0, 5.001, 0.1), 3)
cfg = load_config()
k = json.load(open(PROJECT_ROOT / "v4/orientation_choice.json"))["k"]
t2s, aff = load_atlas_volume(ATLAS_DIR / T2S_FILENAME)
bm = load_brainmask()
histo = apply_mask_source(load_histology_data(), cfg)
ap_axis = nib.aff2axcodes(aff).index("A")
R_ax, S_ax = nib.aff2axcodes(aff).index("R"), nib.aff2axcodes(aff).index("S")


def centroid_RS(ap_vox):
    sl = bm[:, ap_vox, :] > 0.5                      # (R, S) voxel plane
    r, s = np.argwhere(sl).mean(axis=0)
    return (aff[R_ax, 3] + r * aff[R_ax, R_ax], aff[S_ax, 3] + s * aff[S_ax, S_ax])


names = [hd["name"][-4:] for hd in histo]
CURVES = {}
for hd in histo:
    if hd["name"][-4:] not in names:
        continue
    rows = []
    for ap in AP_GRID:
        p_um, _ = calibrate_pixel_size([hd], t2s, aff, bm, ap_axis, float(ap), cfg)
        hf = histology_frame(hd, k, cfg)
        px = hf["px_um"] / 1000.0
        hf["fov_rc_mm"] = (hf["shape"][0] * px, hf["shape"][1] * px)
        ap_vox = ap_mm_to_voxel(float(ap), aff, ap_axis, t2s.shape[ap_axis])
        cR, cS = centroid_RS(ap_vox)
        ff = fixed_frame_features(t2s, aff, bm, ap_vox, ap_axis, k, cR, cS, hf, cfg)
        crop = ff["grad"]               # pipeline metric: gradient vs gradient
        cmask = center_crop_to(ff["crop_mask"], hf["shape"]) > 0.5
        m = hf["mask"]
        ov = m & ff["mask"]
        rows.append((float(ap), float(weighted_nmi(hf["hgrad"], crop, ov)),
                     ov.sum() / max(m.sum(), 1), p_um))
    CURVES[hd['name'][-4:]] = [{'ap': a, 'nmi': n, 'cov': float(c), 'p_um': p} for a, n, c, p in rows]
    json.dump(CURVES, open(__file__.replace('.py', '.json'), 'w'), indent=1)
    ok = [r for r in rows if r[2] >= 0.8]
    top = sorted(ok, key=lambda r: -r[1])[:5]
    print(f"{hd['name'][-4:]} top AP (coverage>=80%, per-AP scale): " +
          "  ".join(f"{a:+.2f}({n:.4f},cov{c:.0%},{p:.2f}um)" for a, n, c, p in top),
          flush=True)
    print(f"{hd['name'][-4:]} curve: " +
          " ".join(f"{a:+.1f}:{n:.4f}" for a, n, c, p in rows if abs(a * 2 - round(a * 2)) < 1e-6),
          flush=True)

"""Section spacing from tissue GEOMETRY (modality-independent).

Model: section i sits at AP_i = AP0 - s*i (s000 most anterior). All six share
one scanner pixel size, so
  (1) area:   ln A_hist_i = ln A_atlas(AP_i) + const       (const = 2 ln p)
  (2) aspect: H/W_hist_i  = H/W_atlas(AP_i)                 (scale-free)
For each AP0 on a grid, s and const are fitted by least squares; the spacing
estimate is reported with a t-based 95% CI (n = 6 sections, not replicates)
and a leave-one-out sensitivity check.
"""
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import tifffile
from scipy import stats
from skimage.measure import label, regionprops

ROOT = Path("/media/antonio/data/golgi-cox-registration")
OUT = Path(sys.argv[1])
bm = nib.load(str(ROOT / "atlas/WHS_SD_rat_brainmask_v1.01.nii.gz"))
aff = bm.affine
AP = np.round(np.arange(-1.0, 5.001, 0.05), 3)


def atlas_slice(ap):
    v = int(round((ap - aff[1, 3]) / aff[1, 1]))
    s = np.asarray(bm.dataobj[:, v, :])
    return (s[..., 0] if s.ndim == 3 else s).T > 0.5       # (S rows, R cols)


def extents(mask):
    """(height along D-V, width along L-R) of the largest component, from
    second moments (robust to small tilt): rows = D-V, cols = L-R."""
    rp = max(regionprops(label(mask)), key=lambda r: r.area)
    ev, evec = np.linalg.eigh(np.cov(np.argwhere(mask).T))
    # axis closest to rows = D-V
    i_dv = int(np.argmax(np.abs(evec[0])))
    h, w = 4 * np.sqrt(ev[i_dv]), 4 * np.sqrt(ev[1 - i_dv])
    return h, w, rp.area


atl = np.array([extents(atlas_slice(a)) for a in AP])         # h, w, area
atl_lnA, atl_asp = np.log(atl[:, 2]), atl[:, 0] / atl[:, 1]

cal = json.load(open(ROOT / "v4/pixel_calibration.json"))
names = [e["name"] for e in cal["per_slice"]]
hist = []
for e in cal["per_slice"]:
    m = tifffile.imread(str(ROOT / f"masks_v2/{e['name']}_mask.tif")) > 0
    h, w, _ = extents(m)
    hist.append((h, w, e["area_used"], e["area_source"] != "measured"))
hist = np.array(hist, dtype=float)
h_lnA, h_asp, clipped = np.log(hist[:, 2]), hist[:, 0] / hist[:, 1], hist[:, 3] > 0
idx = np.arange(len(names), dtype=float)

# slope-based spacing with a delta-method CI: y_i = c + b*i, b = -s * dy/dAP
def spacing_from_slope(y, ok, dydap):
    res = stats.linregress(idx[ok], y[ok])
    tcrit = stats.t.ppf(0.975, ok.sum() - 2)
    s = -res.slope / dydap
    ci = sorted(((-res.slope - tcrit * res.stderr) / dydap,
                 (-res.slope + tcrit * res.stderr) / dydap))
    return s, ci, res

out = {"names": names, "hist_area_px": hist[:, 2].tolist(),
       "hist_aspect": h_asp.tolist(), "clipped": clipped.tolist(),
       "atlas_ap": AP.tolist(), "atlas_lnA": atl_lnA.tolist(),
       "atlas_aspect": atl_asp.tolist(), "fits": {}}
print(f"sections: {len(names)} (s005 clipped: area ellipse-completed, aspect excluded)")
for ap0 in (2.0, 2.5, 3.0, 3.5):
    centre = ap0 - 0.25                                         # batch centre for s~0.1
    j = np.searchsorted(AP, centre)
    dlnA = np.gradient(atl_lnA, AP)[j]
    dasp = np.gradient(atl_asp, AP)[j]
    all6 = np.ones(len(names), bool)
    s_a, ci_a, ra = spacing_from_slope(h_lnA, all6, dlnA)
    s_r, ci_r, rr = spacing_from_slope(h_asp, ~clipped, dasp)
    loo = [spacing_from_slope(h_lnA, all6 & (idx != k), dlnA)[0] for k in range(6)]
    out["fits"][str(ap0)] = {"dlnA_dAP": dlnA, "dasp_dAP": dasp,
                             "area_s": s_a, "area_ci": ci_a, "area_r2": ra.rvalue ** 2,
                             "aspect_s": s_r, "aspect_ci": ci_r, "loo_area_s": loo}
    print(f"AP0 {ap0:+.1f}: dlnA/dAP {dlnA:+.3f}/mm  area-based s = {s_a:+.3f} mm "
          f"[95% CI {ci_a[0]:+.3f}, {ci_a[1]:+.3f}]  R2 {ra.rvalue**2:.2f} | "
          f"aspect-based s = {s_r:+.3f} [{ci_r[0]:+.3f}, {ci_r[1]:+.3f}] "
          f"(dasp/dAP {dasp:+.3f}) | LOO area s range [{min(loo):+.3f}, {max(loo):+.3f}]")
json.dump(out, open(OUT / "spacing_geometry.json", "w"), indent=1)
print("per-section aspect H/W:", np.round(h_asp, 3).tolist())

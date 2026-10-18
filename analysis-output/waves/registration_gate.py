"""Registration gate: tissue Dice (registered atlas coverage vs tissue mask),
scale-anchor failures, AP shift, per section. Usage: python registration_gate.py OUT.csv"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, tifffile
from skimage.transform import resize

root = Path(__file__).resolve().parents[2]
rows = []
for rp in sorted((root / "v4/reports").glob("*_report.json")):
    r = json.load(open(rp)); n = r["name"]
    L = tifffile.imread(root / f"v4/parcels/{n}_labels.tif") > 0
    M = tifffile.imread(root / f"masks_v2/{n}_mask.tif") > 0
    Mr = resize(M.astype(np.float32), L.shape, order=1, anti_aliasing=True) > 0.5
    dice = 2 * (L & Mr).sum() / max(L.sum() + Mr.sum(), 1)
    rows.append(dict(
        name=n, dice=round(float(dice), 4), final_nmi=r["final_nmi"],
        final_stage=r["final_stage"], n_parcels=r["n_parcels"],
        ap_prior_mm=r["ap_prior_mm"], ap_mm=r["ap_mm"],
        ap_delta_mm=round(r["ap_mm"] - r["ap_prior_mm"], 3),
        scale=r["stage1"].get("scale"),
        scale_anchor_failed=bool(r["stage1"].get("scale_anchor_failed", False)),
        scale_anchored=bool(r["stage1"].get("scale_anchored", False)),
        area_scale=r["stage1"].get("area_scale_candidate"),
        low_conf_pct=r.get("parcel_low_conf_pct")))
pd.DataFrame(rows).to_csv(sys.argv[1], index=False)
print(len(rows), "sections")

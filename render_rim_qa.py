#!/usr/bin/env python3
"""Visual QA: where is the true contour at the scan frame? Full views + rim crops."""
import numpy as np
import tifffile
import cv2
from pathlib import Path

OUT = Path("v4/qa/rim_qa")
OUT.mkdir(parents=True, exist_ok=True)
names = [f"3_MIA_vetrino3_s{i:03d}" for i in range(6)]

def contour_overlay(img8, mask):
    vis = cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cs, -1, (0, 0, 255), 2)
    return vis

for nm in names:
    img = tifffile.imread(f"slices/{nm}.tif").astype(np.float32)
    m = (tifffile.imread(f"masks_v2/{nm}_mask.tif") > 0).astype(np.uint8)
    m1 = (tifffile.imread(f"masks/{nm}_mask.tif") > 0).astype(np.uint8)
    H, W = img.shape
    # normalize display: clip at 99.5th percentile of nonzero
    nz = img[img > 0]
    hi = np.percentile(nz, 99.5)
    img8 = (np.clip(img / max(hi, 1), 0, 1) * 255).astype(np.uint8)

    # full view at ~0.4x
    f = 0.4
    full = contour_overlay(img8, m)
    v1c = contour_overlay(img8, m1)
    side_by_side = np.hstack([v1c, full])
    cv2.imwrite(str(OUT / f"{nm}_full_v1_vs_v2.png"),
                cv2.resize(side_by_side, None, fx=f, fy=f, interpolation=cv2.INTER_AREA))

    # rim crops (top / left / right), depth 260 px, at 0.55x, v2 contour + v1 contour
    depth = 260
    crops = {"top": img8[:depth, :], "left": img8[:, :depth], "right": img8[:, -depth:]}
    for side, crop in crops.items():
        if side == "top":
            mv, m1c = m[:depth, :], m1[:depth, :]
        elif side == "left":
            mv, m1c = m[:, :depth], m1[:, :depth]
        else:
            mv, m1c = m[:, -depth:], m1[:, -depth:]
        vis_v2 = contour_overlay(crop, mv)
        vis_v1 = contour_overlay(crop, m1c)
        pair = np.hstack([vis_v1, vis_v2])
        cv2.imwrite(str(OUT / f"{nm}_{side}.png"),
                    cv2.resize(pair, None, fx=0.55, fy=0.55, interpolation=cv2.INTER_AREA))

# HTML gallery
html = ["<html><body style='background:#222;color:#eee;font-family:sans-serif'>",
        "<h2>Rim QA — left panel: v1 mask, right panel: v2 mask (red contour)</h2>"]
for nm in names:
    html.append(f"<h3>{nm}</h3><img src='{nm}_full_v1_vs_v2.png' width='1200'>")
    for side in ("top", "left", "right"):
        html.append(f"<img src='{nm}_{side}.png' width='1400'>")
html.append("</body></html>")
(OUT / "rim_qa.html").write_text("\n".join(html))
print("wrote", OUT / "rim_qa.html")

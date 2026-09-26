"""NMI of one section on an AP x common-pixel-size grid (pipeline metric:
gradient NMI, histology_frame + fixed_frame_features, crop centred on the
brainmask centroid at each AP). Output: <scratchpad>/ap_p_grid_<sNNN>.json"""
import json, sys
import numpy as np, nibabel as nib
sys.path.insert(0, "/media/antonio/data/golgi-cox-registration")
from pipeline import load_atlas_volume, load_brainmask, load_histology_data
from pipeline_v4 import (ATLAS_DIR, T2S_FILENAME, PROJECT_ROOT, load_config, apply_mask_source,
                         set_pixel_scale, histology_frame, fixed_frame_features, ap_mm_to_voxel,
                         weighted_nmi, orientation_k_from_choice)
tag = sys.argv[1]
P_GRID = np.round(np.arange(5.8, 7.61, 0.2), 2)
AP_GRID = np.round(np.arange(0.8, 4.41, 0.2), 2)
cfg = load_config()
k = orientation_k_from_choice(json.load(open(PROJECT_ROOT / "v4/orientation_choice.json")), cfg)
t2s, aff = load_atlas_volume(ATLAS_DIR / T2S_FILENAME); bm = load_brainmask()
hd = next(h for h in apply_mask_source(load_histology_data(), cfg) if h["name"].endswith(tag))
codes = nib.aff2axcodes(aff); ap_axis, R, S = codes.index("A"), codes.index("R"), codes.index("S")
cent = {}
for ap in AP_GRID:
    v = ap_mm_to_voxel(float(ap), aff, ap_axis, t2s.shape[ap_axis])
    r, s = np.argwhere(bm[:, v, :] > 0.5).mean(axis=0)
    cent[float(ap)] = (v, aff[R, 3] + r * aff[R, R], aff[S, 3] + s * aff[S, S])
out = {"p_grid": P_GRID.tolist(), "ap_grid": AP_GRID.tolist(), "nmi": [], "cov": []}
for p in P_GRID:
    set_pixel_scale(float(p)); hf = histology_frame(hd, k, cfg)
    px = hf["px_um"] / 1000.0; hf["fov_rc_mm"] = (hf["shape"][0] * px, hf["shape"][1] * px)
    row_n, row_c = [], []
    for ap in AP_GRID:
        v, cR, cS = cent[float(ap)]
        ff = fixed_frame_features(t2s, aff, bm, v, ap_axis, k, cR, cS, hf, cfg)
        ov = hf["mask"] & ff["mask"]
        row_n.append(float(weighted_nmi(hf["hgrad"], ff["grad"], ov)))
        row_c.append(float(ov.sum() / max(hf["mask"].sum(), 1)))
    out["nmi"].append(row_n); out["cov"].append(row_c)
    print(tag, "p", p, "done", flush=True)
json.dump(out, open(f"{sys.argv[2]}/ap_p_grid_{tag}.json", "w"))
print(tag, "written")

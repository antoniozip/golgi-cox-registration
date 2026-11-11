"""Does the table midline (dx_um = 0) and the registered atlas sit where the tissue is?  Per section, along scene x: tissue extent (mask columns),
atlas extent (label columns) and the midline the pipeline uses for dx_um (interhemispheric_midline of the tissue mask, as in scripts 6 and 14).
Found for 6_SNLsham_vetrino7_s005, where the midline is ~1.5 mm left of the midline visible in the stitched mosaics (report 5f).
Columns: atlas centre minus tissue centre, midline minus tissue centre, midline minus atlas centre (mm), atlas width / tissue width.
No ground truth for the midline exists here: these are consistency checks between three things that should roughly agree.
Sections: those of /tmp/rel_depth_hemi.pkl (script 6, the sections of the hemisphere tests).
Run from neurites/:  OMP_NUM_THREADS=1 uv run python ../analysis-output/regions/25_midline_check.py | tee ../analysis-output/regions/midline_check.txt
Writes midline_check.csv next to this script."""
import json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, tifffile
from skimage.transform import resize
from neurites.config import REPO_ROOT, load_config
from neurites.grid import gridmap_from_record
from neurites.pia import interhemispheric_midline

UM_PER_PX = 0.3465                 # um per scene pixel (the dx_um slope of s004 and s005; assumed the same for every section)
COL_FRAC = 0.02                    # a column counts as tissue / atlas if it holds at least this fraction of the maximum column count
CFG = load_config(); RECS = json.load(open(REPO_ROOT / CFG.io.out_dir / "scene_map.json"))


def extent(count: np.ndarray) -> tuple[int, int]:
    on = np.nonzero(count >= COL_FRAC * count.max())[0]
    return int(on[0]), int(on[-1])


def one(sec: str) -> dict:
    rec = RECS[sec]; lab = tifffile.imread(REPO_ROOT / "v4" / "parcels" / f"{sec}_labels.tif"); m = tifffile.imread(REPO_ROOT / "masks_v2" / f"{sec}_mask.tif") > 0
    gm = gridmap_from_record(rec, lab.shape, UM_PER_PX)
    work_px_um = gm.um_per_tiff_px * m.shape[0] / lab.shape[0]
    tissue_work = resize(m.astype(np.float32), lab.shape, order=1, anti_aliasing=True) > 0.5
    mr, mc = np.nonzero(interhemispheric_midline(tissue_work, lab, work_px_um))
    t0, t1 = extent((m[::4]).sum(0)); a0, a1 = extent((lab > 0).sum(0))
    xt = gm.tiff_to_scene(np.full(2, m.shape[0] / 2), np.array([t0, t1], float))[1]
    xa = gm.tiff_to_scene(*gm.work_to_tiff(np.full(2, lab.shape[0] / 2), np.array([a0, a1], float)))[1]
    out = dict(section=sec, tissue_c=xt.mean(), atlas_c=xa.mean(), tissue_w=xt[1] - xt[0], atlas_w=xa[1] - xa[0], n_mid=len(mr), mid=np.nan, mid_rows=np.nan)
    if len(mr) > 20:
        out["mid"] = gm.tiff_to_scene(*gm.work_to_tiff(np.array([np.median(mr)]), np.array([np.median(mc)])))[1][0]; out["mid_rows"] = mr.max() - mr.min()
    return out


if __name__ == "__main__":
    secs = sorted(pd.read_pickle("/tmp/rel_depth_hemi.pkl", )["section"].unique())
    with Pool(6) as p:
        D = pd.DataFrame(p.map(one, secs, chunksize=8))
    D["atlas_minus_tissue_mm"] = (D.atlas_c - D.tissue_c) * UM_PER_PX / 1000
    D["mid_minus_tissue_mm"] = (D.mid - D.tissue_c) * UM_PER_PX / 1000
    D["mid_minus_atlas_mm"] = (D.mid - D.atlas_c) * UM_PER_PX / 1000
    D["width_ratio"] = D.atlas_w / D.tissue_w
    D.to_csv(Path(__file__).parent / "midline_check.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(D)} sections; with a midline (> 20 pixels): {D.mid.notna().sum()}")
    for k in ["atlas_minus_tissue_mm", "mid_minus_tissue_mm", "mid_minus_atlas_mm"]:
        print(f"{k}: median {D[k].median():.2f} mm, 5-95 % {D[k].quantile(.05):.2f} to {D[k].quantile(.95):.2f}; |x| > 1 mm: {(D[k].abs() > 1).sum()}; > 1.5 mm: {(D[k].abs() > 1.5).sum()}")
    print(f"width_ratio (atlas / tissue): median {D.width_ratio.median():.2f}, 5-95 % {D.width_ratio.quantile(.05):.2f} to {D.width_ratio.quantile(.95):.2f}")
    show = ["section", "atlas_minus_tissue_mm", "mid_minus_tissue_mm", "mid_minus_atlas_mm", "width_ratio", "mid_rows"]
    print("\n20 largest |midline - tissue centre|:"); print(D.assign(a=D.mid_minus_tissue_mm.abs()).sort_values("a", ascending=False).head(20)[show].round(2).to_string(index=False))
    print("\n20 largest |atlas centre - tissue centre|:"); print(D.assign(a=D.atlas_minus_tissue_mm.abs()).sort_values("a", ascending=False).head(20)[show].round(2).to_string(index=False))
    print("\nthe development and drawn sections:")
    print(D[D.section.isin(["6_SNLsham_vetrino7_s004", "6_SNLsham_vetrino7_s005", "9_MIAveh_vetrino7_s002", "35_BTZ_vetrino7_s004", "36_BTZveh_vetrino7_s002", "46_MIA_vetrino7_s001", "7_SNL_vetrino7_s002"])][show].round(2).to_string(index=False))

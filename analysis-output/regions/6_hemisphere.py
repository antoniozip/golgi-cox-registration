"""(Variant of 4_relative_depth.py that also assigns each soma to the image-left / image-right hemisphere about the
mirror-axis midline; MIA, SNL and BTZ only.)
Soma relative cortical depth = d_pia / (d_pia + d_noncortex), per neuron of the target regions.

d_pia: distance to the pial surface (same map the neurite run used). d_noncortex: distance to the
nearest tissue pixel that is not isocortex (white matter, striatum, ...). Thickness = sum of both.
Run from neurites/:  OMP_NUM_THREADS=1 uv run python ../analysis-output/regions/4_relative_depth.py
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import ndimage

from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import scene_ref
from neurites.inputs import load_section_inputs
from neurites.pia import cortical_mask, interhemispheric_midline
from neurites.conditions import load_conditions
T = load_conditions(REPO_ROOT / 'config' / 'animals.yaml')
from aicspylibczi import CziFile
from pathlib import Path

MODELS = tuple(os.environ.get("HEMI_MODELS", "MIA,SNL,BTZ").split(","))      # e.g. HEMI_MODELS=CCI
OUT_PKL = os.environ.get("HEMI_OUT", "/tmp/rel_depth_hemi.pkl")
IDS = {int(i) for i in os.environ.get("HEMI_IDS", "405,413,411,10,423,417,420,425,429,418,422").split(",")}
CFG = load_config()
RECS = json.load(open(REPO_ROOT / CFG.io.out_dir / "scene_map.json"))
COLS = ["parcel_id", "scene_y", "scene_x", "depth_um", "rel_angle_deg", "orient_dev_deg",
        "orient_coherence", "near_boundary", "length_um"]


def one(f: str):
    sec = os.path.basename(f)[:-12]
    if T.get(sec.split("_")[0], {}).get("model") not in MODELS:
        return None
    d = pd.read_csv(f, usecols=lambda c: c in COLS)
    d = d[d.parcel_id.isin(IDS)].copy()
    if d.empty:
        return None
    rec = RECS[sec]
    ref = scene_ref(CziFile(rec["czi"]), Path(rec["czi"]), rec["scene"])
    inp = load_section_inputs(sec, CFG, rec, ref.um_per_px)
    work_px_um = inp.gridmap.um_per_tiff_px * inp.tissue_tiff.shape[0] / inp.labels.shape[0]
    noncort = inp.tissue_work & ~cortical_mask(inp.labels)
    d_nc = ndimage.distance_transform_edt(~noncort) * work_px_um if noncort.any() else np.full(inp.labels.shape, np.nan)
    wy, wx = inp.gridmap.scene_to_work(d.scene_y.to_numpy(), d.scene_x.to_numpy())
    iy = np.clip(np.rint(wy).astype(int), 0, inp.labels.shape[0] - 1)
    ix = np.clip(np.rint(wx).astype(int), 0, inp.labels.shape[1] - 1)
    d["d_pia_um"] = inp.dist_work_um[iy, ix]
    d["d_nc_um"] = d_nc[iy, ix]
    d["thick_um"] = d.d_pia_um + d.d_nc_um
    d["rel_depth"] = d.d_pia_um / d.thick_um
    mid = interhemispheric_midline(inp.tissue_work, inp.labels, work_px_um)
    mr, mc = np.nonzero(mid)
    if len(mr) > 20:
        o = np.argsort(mr); axis = np.interp(iy, mr[o], mc[o])
        d["dx_um"] = (ix - axis) * work_px_um           # >0: image-right of the midline
    else:
        d["dx_um"] = np.nan
    d["section"] = sec
    return d.drop(columns=["scene_y", "scene_x"])


if __name__ == "__main__":
    files = sorted((REPO_ROOT / "v4" / "neurites").glob("*_neurons.csv"))
    if len(sys.argv) > 1:
        files = [f for f in files if sys.argv[1] in f.name][:int(sys.argv[2]) if len(sys.argv) > 2 else None]
    with Pool(int(os.environ.get("HEMI_POOL", "6"))) as p:
        out = [r for r in p.imap_unordered(one, map(str, files), chunksize=4) if r is not None]
    R = pd.concat(out, ignore_index=True)
    R.to_pickle(OUT_PKL)
    print(R.shape)

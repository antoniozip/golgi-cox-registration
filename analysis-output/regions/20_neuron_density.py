"""Neuron counts and parcel areas per section, parcel, hemisphere and cortical layer band, so that counts can be compared as densities.

Classes (same for neurons and for area, so density = n / area is consistent):
 - side: L (dx < -50 um, image-left = animal-left), R (dx > 50 um), M (within 50 um of the interhemispheric axis), U (no midline found in the section);
 - band (cortex, thickness QC 1200-2600 um): L1 0-0.10, L2/3 0.10-0.35, L4 0.35-0.50, L5 0.50-0.75, L6 0.75-1.0 of the relative depth
   d_pia / (d_pia + distance to the nearest non-cortical tissue); 'qcfail' = cortex with thickness outside the QC range; 'none' = non-cortex (hippocampus).
Counts per class: n_all (detected somata), n_arbor (has_vector), n_orient (stored orientation present and not within 78 um of a parcel boundary).
Area per class from the registration work grid (label pixels x work-pixel area).
Run from neurites/:  OMP_NUM_THREADS=1 uv run python ../analysis-output/regions/20_neuron_density.py [name-filter [n]]   (env DENS_POOL, DENS_OUT)"""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage
from aicspylibczi import CziFile

from neurites.config import REPO_ROOT, load_config
from neurites.conditions import load_conditions
from neurites.czi_io import scene_ref
from neurites.inputs import load_section_inputs
from neurites.pia import cortical_mask, interhemispheric_midline

HIPPO = [98, 97, 95, 96]
CORTEX = [405, 413, 411, 10, 423, 417, 420, 425, 429, 418, 422, 408, 406]
IDS = np.array(CORTEX + HIPPO)
SIDES = ["L", "R", "M", "U"]
BANDS = ["L1", "L2/3", "L4", "L5", "L6", "qcfail", "none"]
EDGES = [0.10, 0.35, 0.50, 0.75]                      # upper edges of L1, L2/3, L4, L5; the rest is L6
MID_UM = 50.0
CFG = load_config()
RECS = json.load(open(REPO_ROOT / CFG.io.out_dir / "scene_map.json"))
T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
COLS = ["parcel_id", "scene_y", "scene_x", "has_vector", "orient_dev_deg", "orient_axis_deg", "near_boundary"]


def classify(parcel, rel, thick, dx):
    """Integer class = (parcel index * 4 + side) * 7 + band for arrays of equal length."""
    pi = np.searchsorted(np.sort(IDS), parcel)
    side = np.full(len(parcel), 3)
    ok = np.isfinite(dx)
    side[ok & (dx < -MID_UM)] = 0; side[ok & (dx > MID_UM)] = 1; side[ok & (np.abs(dx) <= MID_UM)] = 2
    cort = np.isin(parcel, CORTEX)
    band = np.full(len(parcel), 6)
    qc = cort & (thick >= 1200) & (thick <= 2600)
    band[cort & ~qc] = 5
    band[qc] = np.searchsorted(EDGES, rel[qc], side="right")
    return (pi * 4 + side) * 7 + band


def one(f: str):
    sec = os.path.basename(f)[:-12]
    if T.get(sec.split("_")[0], {}).get("model") not in ("MIA", "SNL", "BTZ"):
        return None
    N = pd.read_csv(f, usecols=lambda c: c in COLS)
    rec = RECS[sec]
    ref = scene_ref(CziFile(rec["czi"]), Path(rec["czi"]), rec["scene"])
    inp = load_section_inputs(sec, CFG, rec, ref.um_per_px)
    gm, lab = inp.gridmap, inp.labels
    wpx = gm.um_per_tiff_px * inp.tissue_tiff.shape[0] / lab.shape[0]
    noncort = inp.tissue_work & ~cortical_mask(lab)
    d_nc = ndimage.distance_transform_edt(~noncort) * wpx if noncort.any() else np.full(lab.shape, np.nan)
    mr, mc = np.nonzero(interhemispheric_midline(inp.tissue_work, lab, wpx))
    o = np.argsort(mr) if len(mr) > 20 else None

    def maps(iy, ix):
        d_pia, nc = inp.dist_work_um[iy, ix], d_nc[iy, ix]
        thick = d_pia + nc
        dx = (ix - np.interp(iy, mr[o], mc[o])) * wpx if o is not None else np.full(len(iy), np.nan)
        return d_pia / thick, thick, dx

    ys, xs = np.nonzero(np.isin(lab, IDS))                                   # area: every target pixel
    rel, thick, dx = maps(ys, xs)
    ca = classify(lab[ys, xs], rel, thick, dx)
    sy, sx = N.scene_y.to_numpy(), N.scene_x.to_numpy()                       # neurons
    wy, wx = gm.scene_to_work(sy, sx)
    iy = np.clip(np.rint(wy).astype(int), 0, lab.shape[0] - 1); ix = np.clip(np.rint(wx).astype(int), 0, lab.shape[1] - 1)
    keep = np.isin(N.parcel_id.to_numpy(), IDS)
    N, iy, ix = N[keep], iy[keep], ix[keep]
    rel, thick, dx = maps(iy, ix)
    cn = classify(N.parcel_id.to_numpy(), rel, thick, dx)
    arb = N.has_vector.astype(bool).to_numpy()
    ori = (N.orient_axis_deg.notna() & ~N.near_boundary.astype(bool)).to_numpy()
    K = len(IDS) * 4 * 7
    area = np.bincount(ca, minlength=K) * wpx ** 2 / 1e6
    out = pd.DataFrame({"area_mm2": area, "n_all": np.bincount(cn, minlength=K), "n_arbor": np.bincount(cn[arb], minlength=K),
                        "n_orient": np.bincount(cn[ori], minlength=K)})
    k = np.arange(K); out["band"] = np.array(BANDS)[k % 7]; out["side"] = np.array(SIDES)[(k // 7) % 4]; out["parcel_id"] = np.sort(IDS)[k // 28]
    out = out[(out.area_mm2 > 0) | (out.n_all > 0)].copy()
    out["section"] = sec
    return out


if __name__ == "__main__":
    files = sorted((REPO_ROOT / "v4" / "neurites").glob("*_neurons.csv"))
    if len(sys.argv) > 1:
        files = [f for f in files if sys.argv[1] in f.name][:int(sys.argv[2]) if len(sys.argv) > 2 else None]
    with Pool(int(os.environ.get("DENS_POOL", 8))) as p:
        out = [r for r in p.imap_unordered(one, map(str, files), chunksize=2) if r is not None]
    R = pd.concat(out, ignore_index=True)
    R.to_pickle(os.environ.get("DENS_OUT", "/tmp/neuron_density.pkl"))
    print(R.shape, "rows;", R.section.nunique(), "sections")

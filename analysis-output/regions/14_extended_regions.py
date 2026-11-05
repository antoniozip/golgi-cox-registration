"""Neurons of SSs (422), M1 (408) and the hippocampal subfields CA1/CA2/CA3/DG (98/97/95/96), MIA + SNL + BTZ sections.

Per neuron: relative cortical depth (cortex only), side of the interhemispheric axis (dx_um < 0 = image-left), and
 - dev_pia_chk: pia-relative deviation recomputed here from the work-grid distance map (validates the frame conversion
   against the stored orient_dev_deg),
 - dev_lam / lam_coh / lam_energy: deviation of the arbor axis from the local lamination normal of the neuron's own
   parcel (structure tensor of the parcel mask, integration scale LAM_RHO_UM); used for the hippocampus, where the
   pia is not a meaningful reference.
Angles use the neurites convention: axis vector (d_row, d_col) = (cos, sin) in scene pixel coordinates.
Run from neurites/:  OMP_NUM_THREADS=1 uv run python ../analysis-output/regions/14_extended_regions.py [name-filter [n]]
M2 (406) was added in a second run:  EXT_IDS=406 EXT_OUT=/tmp/ext_m2.pkl (15_extended_tests.py reads both pickles)."""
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

IDS = {int(i) for i in os.environ.get("EXT_IDS", "408,422,98,97,95,96").split(",")}   # EXT_IDS overrides, e.g. 406 for M2
HIPPO = {98, 97, 95, 96}
LAM_RHO_UM, LAM_SIGMA_UM = 120.0, 20.0     # tensor integration scale, gradient pre-smoothing
CFG = load_config()
RECS = json.load(open(REPO_ROOT / CFG.io.out_dir / "scene_map.json"))
T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
COLS = ["soma_id", "tile_iy", "tile_ix", "parcel_id", "scene_y", "scene_x", "depth_um", "orient_dev_deg", "orient_coherence", "orient_axis_deg",
        "near_boundary", "soma_radius_um", "length_um"]


def pull_back(gm, sy, sx, gy, gx, step=50.0):
    """Gradient covector (work grid: d_row, d_col) -> scene coordinates through the local Jacobian of scene_to_work."""
    y0, x0 = gm.scene_to_work(sy, sx)
    yy, xy = gm.scene_to_work(sy + step, sx); yx, xx = gm.scene_to_work(sy, sx + step)
    a, b, c, d = (yy - y0) / step, (yx - y0) / step, (xy - x0) / step, (xx - x0) / step   # dwy/dsy, dwy/dsx, dwx/dsy, dwx/dsx
    return a * gy + c * gx, b * gy + d * gx


def axial_dev(axis_rad, normal_rad):
    return np.degrees(np.abs((axis_rad - normal_rad + np.pi / 2) % np.pi - np.pi / 2))


def lamination(labels, pid, work_px_um):
    """Gradient-dominant direction (d_row, d_col), coherence and energy of the parcel mask's structure tensor."""
    m = (labels == pid).astype(float)
    sg = LAM_SIGMA_UM / work_px_um
    gr, gc = ndimage.gaussian_filter(m, sg, order=(1, 0)), ndimage.gaussian_filter(m, sg, order=(0, 1))
    rho = LAM_RHO_UM / work_px_um
    jrr, jcc, jrc = (ndimage.gaussian_filter(v, rho) for v in (gr * gr, gc * gc, gr * gc))
    ang = 0.5 * np.arctan2(2 * jrc, jrr - jcc)                     # direction of largest eigenvalue = layer normal
    tr = jrr + jcc; diff = np.hypot(jrr - jcc, 2 * jrc)
    return np.cos(ang), np.sin(ang), diff / (tr + 1e-12), tr


def one(f: str):
    sec = os.path.basename(f)[:-12]
    if T.get(sec.split("_")[0], {}).get("model") not in ("MIA", "SNL", "BTZ"):
        return None
    d = pd.read_csv(f, usecols=lambda c: c in COLS)
    d = d[d.parcel_id.isin(IDS)].copy()
    if d.empty:
        return None
    rec = RECS[sec]
    ref = scene_ref(CziFile(rec["czi"]), Path(rec["czi"]), rec["scene"])
    inp = load_section_inputs(sec, CFG, rec, ref.um_per_px)
    gm, lab = inp.gridmap, inp.labels
    wpx = gm.um_per_tiff_px * inp.tissue_tiff.shape[0] / lab.shape[0]
    noncort = inp.tissue_work & ~cortical_mask(lab)
    d_nc = ndimage.distance_transform_edt(~noncort) * wpx if noncort.any() else np.full(lab.shape, np.nan)
    sy, sx = d.scene_y.to_numpy(), d.scene_x.to_numpy()
    wy, wx = gm.scene_to_work(sy, sx)
    iy = np.clip(np.rint(wy).astype(int), 0, lab.shape[0] - 1); ix = np.clip(np.rint(wx).astype(int), 0, lab.shape[1] - 1)
    d["d_pia_um"] = inp.dist_work_um[iy, ix]; d["d_nc_um"] = d_nc[iy, ix]
    d["thick_um"] = d.d_pia_um + d.d_nc_um; d["rel_depth"] = d.d_pia_um / d.thick_um
    d.loc[d.parcel_id.isin(HIPPO), ["thick_um", "rel_depth"]] = np.nan          # not cortex
    mid = interhemispheric_midline(inp.tissue_work, lab, wpx)
    mr, mc = np.nonzero(mid)
    d["dx_um"] = np.nan
    if len(mr) > 20:
        o = np.argsort(mr); d["dx_um"] = (ix - np.interp(iy, mr[o], mc[o])) * wpx
    axis = np.radians(d.orient_axis_deg.to_numpy())
    # deviation of the arbor axis from the interhemispheric axis (0 = dorsoventral, 90 = mediolateral), straight-line fit
    d["dev_mid"] = np.nan
    if len(mr) > 20:
        slope = np.polyfit(mr, mc, 1)[0]                                   # d_col / d_row of the midline in the work grid
        eps = 50.0
        yy, xy = gm.scene_to_work(sy + eps, sx); yx, xx = gm.scene_to_work(sy, sx + eps)
        vy, vx = np.cos(axis), np.sin(axis)
        wvy = ((yy - wy) / eps) * vy + ((yx - wy) / eps) * vx; wvx = ((xy - wx) / eps) * vy + ((xx - wx) / eps) * vx
        d["dev_mid"] = axial_dev(np.arctan2(wvx, wvy), np.arctan2(slope, 1.0))
    # pia-relative deviation recomputed from the work-grid distance map (validation of the frame conversion)
    dist = inp.dist_work_um
    gy = (dist[np.clip(iy + 2, 0, lab.shape[0] - 1), ix] - dist[np.clip(iy - 2, 0, lab.shape[0] - 1), ix])
    gx = (dist[iy, np.clip(ix + 2, 0, lab.shape[1] - 1)] - dist[iy, np.clip(ix - 2, 0, lab.shape[1] - 1)])
    py, px = pull_back(gm, sy, sx, gy, gx)
    d["dev_pia_chk"] = axial_dev(axis, np.arctan2(px, py))
    d["pia_normal_deg"] = np.degrees(np.arctan2(px, py))                    # pia normal in the scene frame, same convention as orient_axis_deg
    # lamination normal of the neuron's own parcel
    d["dev_lam"] = np.nan; d["lam_coh"] = np.nan; d["lam_energy"] = np.nan; d["lam_normal_deg"] = np.nan
    for pid in d.parcel_id.unique():
        k = (d.parcel_id == pid).to_numpy()
        nr, nc, coh, en = lamination(lab, pid, wpx)
        ly, lx = pull_back(gm, sy[k], sx[k], nr[iy[k], ix[k]], nc[iy[k], ix[k]])
        d.loc[k, "dev_lam"] = axial_dev(axis[k], np.arctan2(lx, ly))
        d.loc[k, "lam_normal_deg"] = np.degrees(np.arctan2(lx, ly))
        d.loc[k, "lam_coh"] = coh[iy[k], ix[k]]; d.loc[k, "lam_energy"] = en[iy[k], ix[k]]
    d["section"] = sec
    return d                                                               # soma_id is unique only within a tile: key = section, tile_iy, tile_ix, soma_id


if __name__ == "__main__":
    files = sorted((REPO_ROOT / "v4" / "neurites").glob("*_neurons.csv"))
    if len(sys.argv) > 1:
        files = [f for f in files if sys.argv[1] in f.name][:int(sys.argv[2]) if len(sys.argv) > 2 else None]
    with Pool(int(os.environ.get("EXT_POOL", 6))) as p:
        out = [r for r in p.imap_unordered(one, map(str, files), chunksize=4) if r is not None]
    R = pd.concat(out, ignore_index=True)
    R.to_pickle(os.environ.get("EXT_OUT", "/tmp/ext_regions.pkl"))
    print(R.shape)

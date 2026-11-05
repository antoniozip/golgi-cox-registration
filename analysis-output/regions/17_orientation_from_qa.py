"""Arbor orientation from the composite label image saved in each tile's qa/*.npz, for neurons the pipeline left without an
angle (more than 2 mm from the pia), plus a registration-free reference: the local neuropil grain.

Per neuron (parcels GRAIN_IDS, default the hippocampal subfields CA1 98, CA2 97, CA3 95, DG 96):
 - axis_deg / coh / n_px: same estimator as neurites.orientation.local_axis (doubled-angle mean of the neuron's own skeleton within
   orient_radius_um of the soma), applied to the composite label image (neurons that overlapped another neuron in xy can lose pixels there).
 - grain_deg / grain_coh / grain_nn: doubled-angle mean of the ridge direction of all OTHER neurons' skeleton pixels within GRAIN_R_UM of the
   soma (Gaussian weights, sigma GRAIN_R_UM / 2); grain_coh = resultant length (0 = no preferred direction, 1 = one direction); grain_nn = number of
   distinct neighbouring neurons.
 - dev_grain: axial deviation of the own axis from the grain (0-90 deg).
 - stored_axis_deg: the pipeline's own orient_axis_deg (NaN beyond 2 mm), kept to validate the composite estimator.
Angles use the neurites convention: axis vector (d_row, d_col) = (cos, sin) in scene pixel coordinates (tile pixels share the orientation).
Run from neurites/:  OMP_NUM_THREADS=1 uv run python ../analysis-output/regions/17_orientation_from_qa.py [name-filter [n]]
Env: GRAIN_IDS (parcel ids), GRAIN_OUT (default /tmp/qa_orient.pkl), GRAIN_POOL, GRAIN_EVERY (use every k-th section), GRAIN_R_UM (300)."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from aicspylibczi import CziFile
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from neurites.config import REPO_ROOT, load_config
from neurites.conditions import load_conditions
from neurites.czi_io import scene_ref
from neurites.orientation import _ridge_phi, local_axis
from neurites.soma import Soma

IDS = {int(i) for i in os.environ.get("GRAIN_IDS", "98,97,95,96").split(",")}
GRAIN_R_UM = float(os.environ.get("GRAIN_R_UM", 300.0))
CFG = load_config()
OUT = REPO_ROOT / CFG.io.out_dir
RECS = json.load(open(OUT / "scene_map.json"))
T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
COLS = ["soma_id", "parcel_id", "tile_iy", "tile_ix", "scene_y", "scene_x", "soma_radius_um", "orient_axis_deg", "depth_um"]


def axial_dev(a_rad, b_rad):
    return np.degrees(np.abs((a_rad - b_rad + np.pi / 2) % np.pi - np.pi / 2))


def tile_field(lab):
    """Skeleton pixels of the neuron labels with their ridge direction (doubled-angle components) and label; KD-tree on (row, col)."""
    mask = lab > 0
    ys, xs = np.nonzero(skeletonize(mask))
    phi = _ridge_phi(mask)[ys, xs]
    return cKDTree(np.column_stack([ys, xs])), np.cos(2 * phi), np.sin(2 * phi), lab[ys, xs]


def grain(tree, c2, s2, lbl, py, px, own, r_px):
    idx = np.asarray(tree.query_ball_point([py, px], r_px), dtype=int)
    idx = idx[lbl[idx] != own]
    if idx.size == 0:
        return np.nan, np.nan, 0
    d = np.hypot(tree.data[idx, 0] - py, tree.data[idx, 1] - px)
    w = np.exp(-0.5 * (d / (0.5 * r_px)) ** 2)
    c, s = (w * c2[idx]).sum(), (w * s2[idx]).sum()
    return float(np.degrees(0.5 * np.arctan2(s, c))), float(np.hypot(c, s) / w.sum()), int(np.unique(lbl[idx]).size)


def one(f: str):
    sec = os.path.basename(f)[:-12]
    if T.get(sec.split("_")[0], {}).get("model") not in ("MIA", "SNL", "BTZ"):
        return None
    N = pd.read_csv(f, usecols=lambda c: c in COLS)
    N = N[N.parcel_id.isin(IDS)]
    if N.empty:
        return None
    rec = RECS[sec]
    ref = scene_ref(CziFile(rec["czi"]), Path(rec["czi"]), rec["scene"])
    px_um = ref.um_per_px / CFG.io.scale
    rad = max(1, int(round(CFG.stats.orient_radius_um / px_um))); r_px = GRAIN_R_UM / px_um
    rows = []
    for (iy, ix), g in N.groupby(["tile_iy", "tile_ix"]):
        qa = OUT / sec / "qa" / f"tile_{iy:02d}_{ix:02d}.npz"
        if not qa.exists():
            continue
        z = np.load(qa)
        lab, (y0, x0), sc = z["labels"], z["origin"], float(z["scale"])
        if lab.size == 0 or not (lab > 0).any():
            continue
        tree, c2, s2, lbl = tile_field(lab)
        zeros = np.zeros(lab.shape, dtype=np.float32)
        for r in g.itertuples():
            py, px = (r.scene_y - y0) * sc, (r.scene_x - x0) * sc
            ax = local_axis([lab], Soma(int(r.soma_id), 0, py, px, r.soma_radius_um, 2), zeros, rad, CFG.stats.orient_min_skel_px)
            gd, gc, gn = grain(tree, c2, s2, lbl, py, px, int(r.soma_id), r_px)
            rows.append(dict(section=sec, tile_iy=int(iy), tile_ix=int(ix), soma_id=int(r.soma_id), scene_y=r.scene_y, scene_x=r.scene_x, parcel_id=int(r.parcel_id), depth_um=r.depth_um,
                             axis_deg=np.degrees(ax.phi) if ax else np.nan, coh=ax.coherence if ax else np.nan,
                             n_px=len(ax.rows) if ax else 0, grain_deg=gd, grain_coh=gc, grain_nn=gn,
                             stored_axis_deg=r.orient_axis_deg))
    if not rows:
        return None
    d = pd.DataFrame(rows)
    d["dev_grain"] = axial_dev(np.radians(d.axis_deg), np.radians(d.grain_deg))
    return d


if __name__ == "__main__":
    files = sorted(OUT.glob("*_neurons.csv"))
    if len(sys.argv) > 1:
        files = [f for f in files if sys.argv[1] in f.name][:int(sys.argv[2]) if len(sys.argv) > 2 else None]
    files = files[::int(os.environ.get("GRAIN_EVERY", 1))]
    with Pool(int(os.environ.get("GRAIN_POOL", 16))) as p:
        out = [r for r in p.imap_unordered(one, map(str, files), chunksize=2) if r is not None]
    R = pd.concat(out, ignore_index=True)
    R.to_pickle(os.environ.get("GRAIN_OUT", "/tmp/qa_orient.pkl"))
    print(R.shape, "neurons;", R.axis_deg.notna().mean().round(3), "with an axis;", R.grain_deg.notna().mean().round(3), "with a grain")

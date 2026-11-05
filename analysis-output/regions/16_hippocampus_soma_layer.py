"""Hippocampal lamination reference from the data: the local direction of the cell layer is the major axis of the soma
positions of the same subfield within SOMA_R_UM (all stained neurons, also those without an orientation); the layer
normal is perpendicular to it.  dev_soma = deviation of the neuron's arbor axis from that normal (0 = perpendicular to the
layer, 90 = along it; random = 45).  Scene coordinates, so no frame conversion is needed.
Run from neurites/:  OMP_NUM_THREADS=1 uv run python ../analysis-output/regions/16_hippocampus_soma_layer.py"""
import json, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from aicspylibczi import CziFile
from neurites.config import REPO_ROOT, load_config
from neurites.conditions import load_conditions
from neurites.czi_io import scene_ref

HIPPO = {98, 97, 95, 96}
SOMA_R_UM, MIN_NB = 150.0, 12
CFG = load_config(); RECS = json.load(open(REPO_ROOT / CFG.io.out_dir / "scene_map.json"))
T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
COLS = ["soma_id", "parcel_id", "scene_y", "scene_x", "depth_um", "orient_axis_deg", "orient_dev_deg"]


def one(f: str):
    sec = os.path.basename(f)[:-12]
    if T.get(sec.split("_")[0], {}).get("model") not in ("MIA", "SNL", "BTZ"):
        return None
    d = pd.read_csv(f, usecols=lambda c: c in COLS); d = d[d.parcel_id.isin(HIPPO)].copy()
    if len(d) < MIN_NB:
        return None
    rec = RECS[sec]; ref = scene_ref(CziFile(rec["czi"]), Path(rec["czi"]), rec["scene"])
    r_px = SOMA_R_UM / ref.um_per_px
    d["dev_soma"] = np.nan; d["soma_coh"] = np.nan; d["n_nb"] = 0
    for pid, g in d.groupby("parcel_id"):
        xy = g[["scene_y", "scene_x"]].to_numpy()
        tree = cKDTree(xy)
        for pos, idx in enumerate(g.index):
            nb = tree.query_ball_point(xy[pos], r_px)
            if len(nb) < MIN_NB: continue
            p = xy[nb] - xy[nb].mean(axis=0)
            w, v = np.linalg.eigh(np.cov(p.T))
            coh = (w[1] - w[0]) / (w[1] + w[0] + 1e-12)
            normal = v[:, 0]                                   # minor axis of the soma cloud = layer normal (d_row, d_col)
            d.loc[idx, ["soma_coh", "n_nb"]] = coh, len(nb)
            ax = np.radians(g.orient_axis_deg.iloc[pos])
            if np.isfinite(ax):
                dev = np.abs((ax - np.arctan2(normal[1], normal[0]) + np.pi / 2) % np.pi - np.pi / 2)
                d.loc[idx, "dev_soma"] = np.degrees(dev)
    d["section"] = sec
    return d[["section", "soma_id", "parcel_id", "depth_um", "dev_soma", "soma_coh", "n_nb"]]


if __name__ == "__main__":
    files = sorted((REPO_ROOT / "v4" / "neurites").glob("*_neurons.csv"))
    with Pool(int(os.environ.get("EXT_POOL", 6))) as p:
        out = [r for r in p.imap_unordered(one, map(str, files), chunksize=4) if r is not None]
    R = pd.concat(out, ignore_index=True); R.to_pickle("/tmp/hippo_soma_layer.pkl"); print(R.shape)

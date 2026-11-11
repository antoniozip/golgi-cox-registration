"""Hippocampal fissure tracing, step 2: waypoints (read by eye off the mosaics of 22_layer_trace_mosaics.py) -> smoothed line in scene pixels + overlay image.
<dir>/traces.json:  {"<section>_<L|R>": [[x, y], ...]}   waypoints in mosaic pixels (x = column, y = row as on the grid of the clean image), ordered along the line.
Writes <dir>/lines.json ({"<section>_<L|R>": {"scene_rc": [[row, col], ...], "um_per_scene_px": u}}: the cubic smoothing spline through the waypoints,
one vertex per ~5 mosaic px, scene pixel coordinates as in the neuron tables) and <dir>/<section>_<side>_trace.png (waypoints, line, normals every 100 px, somata coloured CA1 lime, CA2 cyan, CA3 orange, DG magenta: CA1 should lie on one side of the line, DG on the other).
Run from neurites/:  uv run python ../analysis-output/regions/23_layer_trace_lines.py [dir [key ...]]   (default dir: layer_trace; env LT_CACHE as in 22)"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import splev, splprep
from neurites.config import REPO_ROOT

CACHE = Path(os.environ.get("LT_CACHE", "/tmp/layer_trace_cache"))
SMOOTH_PX = 6.0                                                # rms deviation the spline may take from the waypoints (mosaic px)


def spline(pts):
    pts = np.asarray(pts, float); k = min(3, len(pts) - 1)
    tck, _ = splprep([pts[:, 0], pts[:, 1]], k=k, s=len(pts) * SMOOTH_PX ** 2)
    n = max(20, int(np.hypot(*np.diff(pts, axis=0).T).sum() / 5))
    x, y = splev(np.linspace(0, 1, n), tck)
    return np.column_stack([x, y])


if __name__ == "__main__":
    D = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "analysis-output" / "regions" / "layer_trace"
    traces = json.load(open(D / "traces.json")); keys = sys.argv[2:] or list(traces)
    HC = {98: "lime", 97: "cyan", 95: "orange", 96: "magenta"}                  # somata by subfield on the overlay (CA1, CA2, CA3, DG)
    E = pd.read_pickle("/tmp/ext_hip423.pkl"); E = E[E.parcel_id.isin(HC) & (E.dx_um.abs() > 50)]
    lines_p = D / "lines.json"; lines = json.load(open(lines_p)) if lines_p.exists() else {}
    for key in keys:
        sec, side = key.rsplit("_", 1); meta = json.load(open(D / f"{sec}_{side}.json")); ds = meta["ds"]
        xy = spline(traces[key]); f = meta["f"]
        lines[key] = dict(scene_rc=np.column_stack([meta["ymin"] + xy[:, 1] * f, meta["xmin"] + xy[:, 0] * f]).round(1).tolist(), um_per_scene_px=meta["um_per_mpx"] / f)
        C = np.load(CACHE / f"{sec}_{side}_ds{ds}.npy"); lo, hi = np.nanpercentile(C, 1), np.nanpercentile(C, 99.5)
        fig, ax = plt.subplots(figsize=(13, 13 * C.shape[0] / C.shape[1] + 0.3))
        ax.imshow(C, cmap="gray", vmin=lo, vmax=hi); w = np.asarray(traces[key], float)
        ax.plot(xy[:, 0], xy[:, 1], "-", c="red", lw=1.2); ax.plot(w[:, 0], w[:, 1], "o", ms=3, mfc="none", mec="yellow")
        e = E[(E.section == sec) & ((E.dx_um < 0) if side == "L" else (E.dx_um > 0))]
        for pid, c in HC.items():
            q = e[e.parcel_id == pid]; ax.plot((q.scene_x - meta["xmin"]) / f, (q.scene_y - meta["ymin"]) / f, ".", ms=2, c=c)
        ax.set_xlim(0, C.shape[1]); ax.set_ylim(C.shape[0], 0)
        tg = np.gradient(xy, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        for i in range(0, len(xy), 20):
            ax.plot([xy[i, 0], xy[i, 0] - 40 * tg[i, 1]], [xy[i, 1], xy[i, 1] + 40 * tg[i, 0]], "-", c="cyan", lw=0.8)
        ax.set_xticks(np.arange(0, C.shape[1], 50)); ax.set_yticks(np.arange(0, C.shape[0], 50)); ax.tick_params(labelsize=7, labeltop=True, labelright=True, top=True, right=True)
        ax.grid(color="yellow", alpha=0.12, lw=0.5); ax.set_title(f"{key}: fissure trace (red), waypoints (yellow), normals (cyan)", fontsize=9)
        plt.tight_layout(); plt.savefig(D / f"{sec}_{side}_trace.png", dpi=70); plt.close(fig)
        print(key, len(w), "waypoints,", len(xy), "vertices")
    json.dump(lines, open(lines_p, "w"))

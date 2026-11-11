"""Hippocampal cell-layer tracing, step 1: pick sections and render stitched minimum-projection mosaics per hemisphere to trace on.
Protocol and decision rules: plan/2026-11-05-hippocampus-orientation-plan.md (section "Layer tracing").

 - Sections: one per animal (MIA, SNL, BTZ), among sections with >= 300 hippocampal somata and >= 100 on each side, drawn at random (seed 0) and taken
   round-robin over the six arms until N are chosen (LT_N, default 20).
 - Mosaic: the QA minimum projections (qa/tile_*.npz) of all tiles overlapping the hippocampal somata of one hemisphere, 1 mosaic px = LT_DS tile px.
   <section>_<L|R>_clean.png carries only a coordinate grid (trace on this); <section>_<L|R>_ident.png adds the somata by subfield (identification only).
   <section>_<L|R>.json keeps the mosaic geometry: scene row/col of mosaic pixel (r, c) = (ymin + r * f, xmin + c * f), um per mosaic px.
Run from neurites/:  uv run python ../analysis-output/regions/22_layer_trace_mosaics.py [section ...]   (sections given on the command line skip the draw)
Env: LT_OUT (default ../analysis-output/regions/layer_trace), LT_CACHE (mosaic arrays, default /tmp/layer_trace_cache), LT_DS (4), LT_N (20), LT_RENDER
(render only the first k drawn sections, default all), LT_GRID (50 mosaic px), LT_MARGIN (scene px around the somata, default 1200)."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from aicspylibczi import CziFile
from skimage.transform import resize
from neurites.config import REPO_ROOT, load_config
from neurites.conditions import load_conditions
from neurites.czi_io import scene_ref

CFG = load_config(); OUT = REPO_ROOT / CFG.io.out_dir
RECS = json.load(open(OUT / "scene_map.json")); T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
DEST = Path(os.environ.get("LT_OUT", REPO_ROOT / "analysis-output" / "regions" / "layer_trace")); DEST.mkdir(parents=True, exist_ok=True)
CACHE = Path(os.environ.get("LT_CACHE", "/tmp/layer_trace_cache")); CACHE.mkdir(parents=True, exist_ok=True)
DS, N, GRID = int(os.environ.get("LT_DS", 4)), int(os.environ.get("LT_N", 20)), int(os.environ.get("LT_GRID", 50))
HIPPO = {98: "CA1", 97: "CA2", 95: "CA3", 96: "DG"}; COL = {98: "lime", 97: "cyan", 95: "orange", 96: "magenta"}
MARGIN = int(os.environ.get("LT_MARGIN", 1200))                # scene px around the somata of one hemisphere


def choose():
    E = pd.read_pickle("/tmp/ext_hip423.pkl"); H = E[E.parcel_id.isin(HIPPO) & (E.dx_um.abs() > 50)]
    g = H.groupby("section").agg(n=("soma_id", "size"), nl=("dx_um", lambda s: (s < 0).sum()), nr=("dx_um", lambda s: (s > 0).sum())).reset_index()
    g = g[(g.n >= 300) & (g.nl >= 100) & (g.nr >= 100)]
    g["animal"] = g.section.str.split("_").str[0]; g["model"] = g.animal.map(lambda a: T[a]["model"]); g["role"] = g.animal.map(lambda a: T[a]["role"])
    g = g[g.model.isin(["MIA", "SNL", "BTZ"])]
    rng = np.random.default_rng(0)
    pick = g.groupby("animal").apply(lambda d: d.iloc[rng.integers(len(d))], include_groups=False).reset_index()
    pick["arm"] = pick.model + "_" + pick.role
    arms = {a: d.sample(frac=1, random_state=0).section.tolist() for a, d in pick.groupby("arm")}
    out = []
    while len(out) < N and any(arms.values()):
        for a in sorted(arms):
            if arms[a] and len(out) < N:
                out.append(arms[a].pop())
    return pick.set_index("section").loc[out].reset_index()


def render(sec, side, H):
    s = H[(H.dx_um < 0) if side == "L" else (H.dx_um > 0)]
    tiles = {}
    for p in sorted((OUT / sec / "qa").glob("tile_*.npz")):
        z = np.load(p); y0, x0 = z["origin"]; sc = float(z["scale"]); h, w = z["gray_min"].shape
        if y0 < s.scene_y.max() + MARGIN and y0 + h / sc > s.scene_y.min() - MARGIN and x0 < s.scene_x.max() + MARGIN and x0 + w / sc > s.scene_x.min() - MARGIN:
            tiles[p] = (y0, x0, sc)
    sc = next(iter(tiles.values()))[2]; f = DS / sc                                   # scene px per mosaic px
    ymin = min(v[0] for v in tiles.values()); xmin = min(v[1] for v in tiles.values())
    ymax = max(v[0] + 2304 / sc for v in tiles.values()); xmax = max(v[1] + 2304 / sc for v in tiles.values())
    C = np.full((int((ymax - ymin) / f) + 2, int((xmax - xmin) / f) + 2), np.nan, np.float32)
    for p, (y0, x0, _) in tiles.items():
        g = np.load(p)["gray_min"].astype(np.float32); h, w = int(round(g.shape[0] / DS)), int(round(g.shape[1] / DS)); r = resize(g, (h, w), anti_aliasing=True)
        oy, ox = int((y0 - ymin) / f), int((x0 - xmin) / f); C[oy:oy + h, ox:ox + w] = r[: C.shape[0] - oy, : C.shape[1] - ox]
    r0, r1 = max(0, int((s.scene_y.min() - MARGIN / 2 - ymin) / f)), min(C.shape[0], int((s.scene_y.max() + MARGIN / 2 - ymin) / f))
    c0, c1 = max(0, int((s.scene_x.min() - MARGIN / 2 - xmin) / f)), min(C.shape[1], int((s.scene_x.max() + MARGIN / 2 - xmin) / f))
    C = C[r0:r1, c0:c1]; ymin, xmin = ymin + r0 * f, xmin + c0 * f
    ref = scene_ref(CziFile(RECS[sec]["czi"]), Path(RECS[sec]["czi"]), RECS[sec]["scene"]); um_tile_px = ref.um_per_px / CFG.io.scale
    meta = dict(section=sec, side=side, ds=DS, f=f, ymin=ymin, xmin=xmin, shape=list(C.shape), um_per_mpx=DS * um_tile_px, um_per_tile_px=um_tile_px)
    json.dump(meta, open(DEST / f"{sec}_{side}.json", "w")); np.save(CACHE / f"{sec}_{side}_ds{DS}.npy", C)
    lo, hi = np.nanpercentile(C, 1), np.nanpercentile(C, 99.5)
    for kind in ("clean", "ident"):
        fig, ax = plt.subplots(figsize=(15, 15 * C.shape[0] / C.shape[1] + 0.4))
        ax.imshow(C, cmap="gray", vmin=lo, vmax=hi, interpolation="bilinear")
        ax.set_xticks(np.arange(0, C.shape[1], GRID)); ax.set_yticks(np.arange(0, C.shape[0], GRID)); ax.tick_params(labelsize=7, labeltop=True, labelright=True, top=True, right=True)
        ax.grid(color="yellow", alpha=0.18 if kind == "clean" else 0.1, lw=0.5)
        if kind == "ident":
            for pid, c in COL.items():
                q = s[s.parcel_id == pid]; ax.plot((q.scene_x - xmin) / f, (q.scene_y - ymin) / f, ".", ms=2.5, c=c, label=HIPPO[pid])
            ax.legend(loc="lower right", fontsize=8)
        ax.set_title(f"{sec} {side}  ({kind}; 1 px = {meta['um_per_mpx']:.1f} um; image-left = animal-left)", fontsize=9)
        plt.tight_layout(); plt.savefig(DEST / f"{sec}_{side}_{kind}.png", dpi=75); plt.close(fig)
    return meta


if __name__ == "__main__":
    secs = sys.argv[1:]
    if not secs:
        P = choose(); P.to_csv(DEST / "sections.csv", index=False); print(P[["section", "model", "role", "n", "nl", "nr"]].to_string(index=False)); secs = P.section.tolist()[: int(os.environ.get("LT_RENDER", N))]
    E = pd.read_pickle("/tmp/ext_hip423.pkl"); E = E[E.parcel_id.isin(HIPPO) & (E.dx_um.abs() > 50)]
    for sec in secs:
        for side in "LR":
            m = render(sec, side, E[E.section == sec]); print(sec, side, m["shape"], f"{m['um_per_mpx']:.2f} um/px")

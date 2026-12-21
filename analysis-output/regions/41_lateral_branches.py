"""Lateral-branch metrics per neuron: extraction (pilot and archive modes).

For each neuron the stored QA label image (v4/neurites/<section>/qa/tile_YY_XX.npz) gives its own label
within 100 um of the soma; neurites.branches splits the skeleton into branches (spurs pruned, trunk =
longest path from the soma) and measures, against the pia axis at the soma: branches and lateral branches
(axial angle >= 50 deg; also 45 and 60), their lengths, the lateral share of length and the axes of the
whole arbor, the trunk and the smaller arbors. The pia axis is the stored arbor axis +- the stored
deviation, with the sign taken from the section's distance-to-pia gradient. Neuron rows and filters
(thickness 1200-2600 um, not near a parcel boundary, stored orientation present) come from
/tmp/rel_depth_hemi.pkl (script 6), joined by row position to <section>_neurons.csv and checked.
Design: plan/2026-12-15-lateral-branch-analysis-design.md.
Run from neurites/:
    OMP_NUM_THREADS=2 uv run python ../analysis-output/regions/41_lateral_branches.py --pilot --gallery <png>
"""
from __future__ import annotations

import argparse
import functools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aicspylibczi import CziFile
from neurites.branches import neuron_branch_metrics, skeleton_branches
from neurites.conditions import load_conditions
from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import scene_ref
from neurites.inputs import load_section_inputs

HERE = Path(__file__).resolve().parent
CFG = load_config()
NEUR = REPO_ROOT / CFG.io.out_dir
UM = 0.3465 / 0.5                                   # QA tile um per px
PKL = "/tmp/rel_depth_hemi.pkl"
IDS = {405, 413, 411, 10, 423, 417, 420, 425, 429, 418, 422}      # parcels kept by script 6
MODELS = ("MIA", "SNL", "BTZ")
THICK = (1200, 2600)
PILOT_PARCEL, PILOT_PER_SECTION = 423, 70
THRESHOLDS = (45.0, 60.0)                           # sensitivity thresholds next to the primary 50
_SCENES: dict = {}


def _crop(arr: np.ndarray, py: int, px: int, r: int, fill) -> np.ndarray:
    """(2r+1) x (2r+1) window of arr centred on (py, px); outside the array it is `fill`."""
    h, w = arr.shape
    win = np.full((2 * r + 1, 2 * r + 1), fill, dtype=arr.dtype)
    a0, b0, a1, b1 = max(py - r, 0), max(px - r, 0), min(py + r + 1, h), min(px + r + 1, w)
    if a1 > a0 and b1 > b0:
        win[a0 - (py - r):a1 - (py - r), b0 - (px - r):b1 - (px - r)] = arr[a0:a1, b0:b1]
    return win


def window_for(labels: np.ndarray, origin, scale: float, scene_y: float, scene_x: float, soma_id: int,
               radius_px: int) -> np.ndarray:
    """Boolean window of the neuron's own label centred on its soma; padding where the tile ends."""
    py, px = round((scene_y - origin[0]) * scale), round((scene_x - origin[1]) * scale)
    return _crop(labels == soma_id, py, px, radius_px, False)


def _axial(a: float, b: float) -> float:
    return abs((a - b + np.pi / 2) % np.pi - np.pi / 2)


def pia_axis(axis_deg: float, dev_deg: float, grad_pia: float) -> float:
    """Pia axis (rad, (-pi/2, pi/2]) = stored arbor axis +- stored deviation; the sign nearer grad_pia."""
    a, d = np.radians(axis_deg), np.radians(dev_deg)
    cands = [(c + np.pi / 2) % np.pi - np.pi / 2 for c in (a + d, a - d)]
    return float(min(cands, key=lambda c: _axial(c, grad_pia)))


def section_frame(sec: str):
    if not _SCENES:
        _SCENES.update(json.loads((NEUR / "scene_map.json").read_text()))
    rec = _SCENES[sec]
    ref = scene_ref(CziFile(rec["czi"]), Path(rec["czi"]), rec["scene"])
    inp = load_section_inputs(sec, CFG, rec, ref.um_per_px)
    gr, gc = np.gradient(inp.dist_work_um)
    return inp, gr, gc


def _metrics(br, pia: float) -> dict:
    m = neuron_branch_metrics(br, pia)
    for t in THRESHOLDS:
        x = neuron_branch_metrics(br, pia, lateral_deg=t)
        m |= {f"n_lateral_{int(t)}": x["n_lateral"], f"L_lateral_{int(t)}": x["L_lateral"],
              f"f_lateral_{int(t)}": x["f_lateral"]}
    return m


def process_section(sec: str, rows: pd.DataFrame, spur_um: float = 8.0, radius_um: float = 100.0,
                    collect: list | None = None) -> pd.DataFrame:
    """One row per neuron of `rows` (neurons.csv columns) whose QA tile exists; see the module docstring."""
    inp, gr, gc = section_frame(sec)
    radius_px, spur_px = round(radius_um / UM), spur_um / UM
    out = []
    for (iy, ix), g in rows.groupby(["tile_iy", "tile_ix"]):
        f = NEUR / sec / "qa" / f"tile_{int(iy):02d}_{int(ix):02d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        lab, origin, sc = z["labels"], z["origin"], float(z["scale"])
        gray = z["gray_min"].astype(np.float32)
        bg = float(np.percentile(gray[::4, ::4], 90))
        dark = np.clip((bg - gray) / bg, 0, 1)
        for r in g.itertuples():
            own = window_for(lab, origin, sc, r.scene_y, r.scene_x, r.soma_id, radius_px)
            wy, wx = inp.gridmap.scene_to_work(np.array([r.scene_y]), np.array([r.scene_x]))
            jy = int(np.clip(round(wy[0]), 0, gr.shape[0] - 1))
            jx = int(np.clip(round(wx[0]), 0, gr.shape[1] - 1))
            pia = pia_axis(r.orient_axis_deg, r.orient_dev_deg, float(np.arctan2(-gc[jy, jx], -gr[jy, jx])))
            soma_px = r.soma_radius_um / UM
            br = skeleton_branches(own, soma_px, radius_px, spur_px, UM)
            py, px = round((r.scene_y - origin[0]) * sc), round((r.scene_x - origin[1]) * sc)
            dk = _crop(dark, py, px, radius_px, 0.0)
            yy, xx = np.indices(own.shape)
            d = np.hypot(yy - radius_px, xx - radius_px)
            ring = (d > soma_px + 3 / UM) & (d < soma_px + 15 / UM) & (dk > 0.35)
            row = {"section": sec, "tile_iy": int(iy), "tile_ix": int(ix), "soma_id": int(r.soma_id),
                   "theta_stored": r.orient_dev_deg, "pia_axis_deg": float(np.degrees(pia)),
                   "ring_cov": float(own[ring].mean()) if ring.any() else np.nan, **_metrics(br, pia)}
            out.append(row)
            if collect is not None:
                collect.append((row, own, br, pia))
    return pd.DataFrame(out)


def population(models=MODELS, pkl: str | Path = PKL, ids: set[int] = IDS) -> dict[str, pd.DataFrame]:
    """Neurons that pass the analysis filters, by section: neurons.csv rows plus the pickle's depth columns."""
    T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
    R = pd.read_pickle(pkl)
    R["animal"] = R.section.str.split("_").str[0]
    R = R[R.animal.map(lambda a: T[a]["model"]).isin(models)]
    out = {}
    for sec, g in R.groupby("section"):
        d = pd.read_csv(NEUR / f"{sec}_neurons.csv")
        d = d[d.parcel_id.isin(ids)].reset_index(drop=True)
        if len(d) != len(g) or not (d.parcel_id.to_numpy() == g.parcel_id.to_numpy()).all():
            raise ValueError(f"{sec}: neurons.csv rows do not line up with {pkl}")
        d["thick_um"], d["rel_depth"], d["dx_um"] = g.thick_um.to_numpy(), g.rel_depth.to_numpy(), g.dx_um.to_numpy()
        keep = (d.thick_um.between(*THICK) & ~g.near_boundary.astype(bool).to_numpy() & d.orient_dev_deg.notna()
                & d.orient_axis_deg.notna())
        d = d[keep]
        if len(d):
            a = sec.split("_")[0]
            out[sec] = d.assign(animal=a, model=T[a]["model"], role=T[a]["role"])
    return out


def gallery(items: list, path: str, n: int = 40) -> None:
    rng = np.random.default_rng(0)
    pick = [items[i] for i in rng.permutation(len(items))[:n]]
    cols = 8
    fig, axs = plt.subplots(-(-len(pick) // cols), cols, figsize=(2.2 * cols, 2.3 * -(-len(pick) // cols)))
    for ax in np.ravel(axs):
        ax.axis("off")
    for ax, (row, own, br, pia) in zip(np.ravel(axs), pick, strict=False):
        c = own.shape[0] // 2
        ax.imshow(own, cmap="gray_r", alpha=0.35)
        for b in br:
            dev = np.degrees(_axial(b.axis_rad, pia))
            col = "#0072B2" if b.on_trunk else ("#D55E00" if dev >= 50 else "#555555")
            ax.plot(b.xs, b.ys, ".", ms=1.6, color=col)
        ax.plot([c - 30 * np.sin(pia), c + 30 * np.sin(pia)], [c - 30 * np.cos(pia), c + 30 * np.cos(pia)],
                "--", color="#009E73", lw=0.8)
        ax.plot(c, c, "o", mfc="none", mec="k", ms=4)
        ax.set_title(f"th {row['theta_all']:.0f}/{row['theta_stored']:.0f}  n{row['n_branches']} "
                     f"lat{row['n_lateral']}", fontsize=6.5, pad=1)
    fig.suptitle("trunk blue, lateral >= 50 deg orange, other grey; dashed green = pia axis; "
                 "title: theta graph / stored, branches, lateral", fontsize=7)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _pilot_one(args):
    sec, d, spur_um, radius_um = args
    d = d[d.parcel_id == PILOT_PARCEL]
    d = d.sample(min(len(d), PILOT_PER_SECTION), random_state=0)
    items: list = []
    r = process_section(sec, d, spur_um, radius_um, collect=items)
    return r.assign(animal=d.animal.iloc[0], model=d.model.iloc[0], role=d.role.iloc[0]), items[:3]


def pilot(spur_um: float, radius_um: float, gallery_path: str | None, procs: int = 6) -> pd.DataFrame:
    secs = pd.read_csv(HERE / "basal_feasibility.csv").section.unique()
    pop = population()
    jobs = [(sec, pop[sec], spur_um, radius_um) for sec in secs if sec in pop]
    t0 = time.time()
    with Pool(procs) as p:
        res = list(p.imap_unordered(_pilot_one, jobs))
    R = pd.concat([r for r, _ in res], ignore_index=True)
    print(f"pilot: {len(R)} neurons, {R.section.nunique()} sections, {(time.time() - t0) / len(R) * 1e3:.0f} ms "
          f"per neuron wall time with {procs} processes (spur {spur_um} um, radius {radius_um} um)")
    if gallery_path:
        gallery([i for _, items in res for i in items], gallery_path)
    return R


def _with_meta(sec: str, d: pd.DataFrame, spur_um: float, radius_um: float) -> pd.DataFrame:
    r = process_section(sec, d, spur_um, radius_um)
    meta = d[["tile_iy", "tile_ix", "soma_id", "parcel_id", "rel_depth", "dx_um", "thick_um", "animal", "model",
              "role"]]
    return r.merge(meta, on=["tile_iy", "tile_ix", "soma_id"], how="left")


def _compute(job) -> str:
    process, sec, d, path = job
    r = process(sec, d)
    tmp = path.with_suffix(".tmp")
    r.to_csv(tmp, index=False)
    tmp.replace(path)                                # a section is cached only when it is complete
    return sec


def run_archive(pop: dict[str, pd.DataFrame], cache_dir: Path, process, procs: int = 6) -> pd.DataFrame:
    """Process every section without a cache file (resumable), then concatenate all sections of `pop`."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(process, sec, d, cache_dir / f"{sec}.csv") for sec, d in pop.items()
            if not (cache_dir / f"{sec}.csv").exists()]
    t0 = time.time()
    if procs > 1 and jobs:
        with Pool(procs) as p:
            for i, _ in enumerate(p.imap_unordered(_compute, jobs), 1):
                if i % 20 == 0 or i == len(jobs):
                    print(f"{i}/{len(jobs)} sections, {time.time() - t0:.0f} s", flush=True)
    else:
        for j in jobs:
            _compute(j)
    return pd.concat([pd.read_csv(cache_dir / f"{sec}.csv") for sec in pop], ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--spur", type=float, default=8.0)
    ap.add_argument("--radius", type=float, default=100.0)
    ap.add_argument("--gallery")
    ap.add_argument("--out")
    ap.add_argument("--archive", action="store_true")
    ap.add_argument("--parcels", default="423", help="comma-separated parcel ids for --archive, or 'all'")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    if a.pilot:
        R = pilot(a.spur, a.radius, a.gallery)
        R.to_csv(a.out or HERE / "lateral_branches_pilot.csv", index=False)
    if a.archive:
        pop = population()
        if a.parcels != "all":
            keep = {int(x) for x in a.parcels.split(",")}
            pop = {s: d[d.parcel_id.isin(keep)] for s, d in pop.items()}
            pop = {s: d for s, d in pop.items() if len(d)}
        tag = f"spur{a.spur:g}_r{a.radius:g}"
        proc = functools.partial(_with_meta, spur_um=a.spur, radius_um=a.radius)
        R = run_archive(pop, HERE / "lateral_branches_cache" / tag, proc, a.procs)
        R.to_csv(a.out or HERE / "lateral_branches.csv", index=False)
        print(f"archive: {len(R)} neurons from {R.section.nunique()} sections")


if __name__ == "__main__":
    main()

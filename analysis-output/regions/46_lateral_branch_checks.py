"""Quality checks behind the limits stated for the lateral-branch analysis (report section 4.13).

1 soma label   does the QA label image carry the neuron's own label at its soma centre? All neurons below L1, and the
               primary family of script 42 on the neurons where it does.
2 untraced     secondary family with untraced neurons (no skeleton) counted as zero instead of left out.
3 pia axis     stored pia axis against the local gradient (15 sections) and against a plane fitted to the distance-to-pia
               map within 400 um (12 sections per model).
4 pruning      reach lost by repeated spur pruning (6 sections per model, up to 40 neurons each).
5 label reach  farthest own-label pixel from the soma, in 40 tiles of the 250 um sample.
Section samples are seeded. Writes lateral_branch_checks.txt. Run from neurites/:
    OMP_NUM_THREADS=2 uv run python ../analysis-output/regions/46_lateral_branch_checks.py [--procs 12]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from multiprocessing import Pool
from pathlib import Path

import neurites.branches as B
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TILE_KEY = ["tile_iy", "tile_ix"]
KEY = [*TILE_KEY, "soma_id"]
RADIUS_PX = 144                                     # 100 um
LAYERS = ([-1, 0.10, 0.35, 0.50, 0.75, 1.01], ["L1", "L2/3", "L4", "L5", "L6"])


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S = _load("lateral_branches_41", "41_lateral_branches.py")
T = _load("lateral_branch_tests_42", "42_lateral_branch_tests.py")


def label_at(labels: np.ndarray, origin, scale: float, scene_y: float, scene_x: float) -> int:
    """Label at the soma centre, or -1 outside the tile."""
    y, x = round((scene_y - origin[0]) * scale), round((scene_x - origin[1]) * scale)
    inside = 0 <= y < labels.shape[0] and 0 <= x < labels.shape[1]
    return int(labels[y, x]) if inside else -1


def plane_axis_deg(dist: np.ndarray, y: int, x: int, k: int) -> float:
    """Direction to the pia (deg, atan2(dx, dy)) from a plane fitted to the distance map within k px; NaN if < 6 px."""
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    m = np.hypot(yy, xx) <= k
    z = dist[np.clip(y + yy[m], 0, dist.shape[0] - 1), np.clip(x + xx[m], 0, dist.shape[1] - 1)]
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < 6:
        return float("nan")
    c = np.linalg.lstsq(np.column_stack([np.ones(ok.sum()), yy[m][ok], xx[m][ok]]), z[ok], rcond=None)[0]
    return float(np.degrees(np.arctan2(-c[2], -c[1])))


def axial_diff(a, b):
    return np.abs((np.asarray(a) - np.asarray(b) + 90) % 180 - 90)


def with_soma(d: pd.DataFrame, sec: str) -> pd.DataFrame:
    n = pd.read_csv(S.NEUR / f"{sec}_neurons.csv", usecols=[*KEY, "scene_y", "scene_x", "soma_radius_um"])
    return d.merge(n, on=KEY, validate="one_to_one")


def tiles(sec: str, d: pd.DataFrame):
    for (iy, ix), g in d.groupby(TILE_KEY):
        with np.load(S.NEUR / sec / "qa" / f"tile_{int(iy):02d}_{int(ix):02d}.npz") as z:
            yield g, z["labels"], z["origin"], float(z["scale"])


def soma_label(job) -> pd.DataFrame:
    sec, d = job
    out = []
    for g, lab, origin, scale in tiles(sec, with_soma(d, sec)):
        at = [label_at(lab, origin, scale, q.scene_y, q.scene_x) for q in g.itertuples()]
        out.append(g[KEY].assign(section=sec, at=at))
    return pd.concat(out)


def pia_check(job) -> pd.DataFrame:
    sec, d = job
    d = with_soma(d, sec)
    inp, gr, gc = S.section_frame(sec)
    dist = inp.dist_work_um
    wy, wx = inp.gridmap.scene_to_work(d.scene_y.to_numpy(), d.scene_x.to_numpy())
    ref = inp.gridmap.scene_to_work(np.array([0.0, 1000.0]), np.array([0.0, 1000.0]))[0]
    k = max(2, round(400 * abs(ref[1] - ref[0]) / 1000))
    y = np.clip(np.round(wy).astype(int), 0, dist.shape[0] - 1)
    x = np.clip(np.round(wx).astype(int), 0, dist.shape[1] - 1)
    grad = np.degrees(np.arctan2(-gc[y, x], -gr[y, x]))
    fit = [plane_axis_deg(dist, j, i, k) for j, i in zip(y, x, strict=True)]
    return d.assign(off_grad=axial_diff(d.pia_axis_deg, grad), off_fit=axial_diff(d.pia_axis_deg, fit))


def prune_check(job) -> pd.DataFrame:
    sec, d = job
    d = with_soma(d.sample(min(40, len(d)), random_state=0), sec)
    full, out = B._MAX_PRUNE_ROUNDS, []
    for g, lab, origin, scale in tiles(sec, d):
        for q in g.itertuples():
            own = S.window_for(lab, origin, scale, q.scene_y, q.scene_x, q.soma_id, RADIUS_PX)
            row = {}
            for name, rounds in (("none", 0), ("full", full)):
                B._MAX_PRUNE_ROUNDS = rounds
                br = B.skeleton_branches(own, q.soma_radius_um / S.UM, RADIUS_PX, 8 / S.UM, S.UM)
                row[name] = S.UM * max((np.hypot(b.ys - RADIUS_PX, b.xs - RADIUS_PX).max() for b in br), default=0.0)
            out.append(row)
    B._MAX_PRUNE_ROUNDS = full
    return pd.DataFrame(out)


def reach_check(big: pd.DataFrame) -> pd.DataFrame:
    pick = big[["section", *TILE_KEY]].drop_duplicates().sample(40, random_state=0)
    out = []
    for sec, d in big.merge(pick, on=["section", *TILE_KEY]).groupby("section"):
        for g, lab, origin, scale in tiles(sec, with_soma(d, sec)):
            for q in g.itertuples():
                y, x = (q.scene_y - origin[0]) * scale, (q.scene_x - origin[1]) * scale
                yy, xx = np.nonzero(lab == q.soma_id)
                if len(yy):
                    out.append({"reach": np.hypot(yy - y, xx - x).max() * S.UM,
                                "edge": min(y, x, lab.shape[0] - y, lab.shape[1] - x) * S.UM})
    return pd.DataFrame(out)


def pick_sections(A: pd.DataFrame, per_model: int, seed: int) -> list[tuple[str, pd.DataFrame]]:
    secs = A.groupby("model").section.unique()
    names = [s for m in secs.index for s in np.random.default_rng(seed).choice(secs[m], per_model, replace=False)]
    return [(s, A[A.section == s]) for s in names]


def families(Z: pd.DataFrame, family: str) -> str:
    q = Z[(Z.family == family) & Z.p.notna()]
    return (f"{family}: {len(q)} tests, {int((q.p < .05).sum())} raw p < 0.05, "
            f"smallest p {q.p.min():.3f}, smallest adjusted p {q.p_bh.min():.3f}")


def soma_section(A: pd.DataFrame, pool) -> list[str]:
    L = pd.concat(pool.map(soma_label, list(A[A.rel_depth >= 0.10].groupby("section"))))
    D = A.merge(L, on=["section", *KEY], validate="one_to_one")
    D["intact"] = D["at"] == D.soma_id
    lost = D[~D.intact]
    Z = T.run(D[D.intact])
    q = Z[(Z.family == "primary") & (Z.model == "MIA") & (Z["mode"] == "both hemispheres")]
    g = D.groupby("intact").agg(n=("L_total", "size"), median_L_total=("L_total", "median"),
                                no_skeleton=("L_total", lambda v: (v == 0).mean()))
    return ["== 1 own label at the soma centre (below L1) ==",
            (f"{len(D)} neurons, {100 * len(lost) / len(D):.1f} % without it: another neuron's label in "
            f"{100 * (lost['at'] > 0).mean():.1f} %, background in {100 * (lost['at'] == 0).mean():.1f} %"),
            g.round(3).to_string(), "intact share, mean of animal means:",
            D.groupby(["model", "role", "animal"]).intact.mean().groupby(["model", "role"]).mean().round(3).to_string(),
            "intact neurons only, " + families(Z, "primary"),
            q[["band", "metric", "diff", "p", "p_bh"]].round(3).to_string(index=False), ""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    A = pd.read_csv(HERE / "lateral_branches.csv")
    all_secs = np.random.default_rng(0).choice(np.sort(A.section.unique()), 15, replace=False)
    with Pool(a.procs) as pool:
        out = soma_section(A, pool)
        out += ["== 2 untraced neurons in the secondary family ==", "left out (script 42): " + families(T.run(A), "secondary"),
                "counted as zero: " + families(T.run(A, keep_untraced=True), "secondary"), ""]
        P = pd.concat(pool.map(pia_check, [(s, A[A.section == s]) for s in all_secs]))
        F = pd.concat(pool.map(pia_check, pick_sections(A, 12, 2)))
        Q = pd.concat(pool.map(prune_check, pick_sections(A, 6, 1)))
    F["layer"] = pd.cut(F.rel_depth, LAYERS[0], labels=LAYERS[1])
    out += ["== 3 pia axis ==", (f"against the local gradient: {len(P)} neurons, median {P.off_grad.median():.2f} deg, "
            f"{100 * (P.off_grad > 10).mean():.2f} % over 10 deg"),
            f"against a plane fit within 400 um: {len(F)} neurons",
            F.groupby("layer", observed=True).off_fit.agg(n="size", median="median", over_20deg=lambda v: (v > 20).mean())
            .round(4).to_string(), ""]
    lost = Q.none - Q.full
    out += ["== 4 repeated pruning against none ==", (f"{len(Q)} neurons: {100 * (lost > 10).mean():.1f} % lose > 10 um of "
            f"reach, {100 * (lost > 25).mean():.1f} % lose > 25 um"), ""]
    E = reach_check(pd.read_csv(HERE / "lateral_branches_r250_sample.csv"))
    out += ["== 5 label reach from the soma ==", (f"{len(E)} neurons: median {E.reach.median():.0f} um, 90th percentile "
            f"{E.reach.quantile(.9):.0f} um; soma < 250 um from a tile edge: {100 * (E.edge < 250).mean():.1f} %")]
    text = "\n".join(out)
    (HERE / "lateral_branch_checks.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

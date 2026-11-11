"""Hippocampal fissure tracing, step 3: does the traced fissure give a usable layer reference, and which automatic reference is wrong?
Decision rules (written beforehand): plan/2026-11-05-hippocampus-orientation-plan.md, section "Layer tracing".

Reference normal at a neuron = normal of the traced fissure line at its nearest vertex (tangent over +-TAN_UM along the line); neurons farther than MAX_UM, or whose nearest vertex is an end of the line, are
dropped. Per neuron, axial deviations (0-90 deg, random = 45) of: the arbor axis, the atlas-shape normal (lam_normal_deg), the neuropil grain (grain_coh >= GATE),
the soma-cloud layer normal (recomputed here: normal to the major axis of the same subfield's somata within SOMA_R_UM, >= 12 neighbours) and the pia normal
from the fissure normal. Summaries per subfield and distance bin, pooled over neurons and as means over traced hemispheres with a bootstrap interval.
Reliability: python 24_layer_trace_evaluate.py --reliability dirA dirB; --exclude none-or-sections replaces the default exclusion of the development section   (tangent difference between two independent traces of the same hemispheres).
Run from neurites/ (/tmp tables of 17 and 14 needed):  uv run python ../analysis-output/regions/24_layer_trace_evaluate.py [--exclude sec ...] | tee ../analysis-output/regions/layer_trace_evaluation.txt
Env: LT_OUT (trace dir, default ../analysis-output/regions/layer_trace)."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from neurites.config import REPO_ROOT

KEY = ["section", "tile_iy", "tile_ix", "soma_id"]
HIPPO = {98: "CA1", 97: "CA2", 95: "CA3", 96: "DG"}
TAN_UM, MAX_UM, GATE, SOMA_R_UM, MIN_NB = 150.0, 1500.0, 0.10, 150.0, 12
DEV = "section 6_SNLsham_vetrino7_s004"
DIR = Path(os.environ.get("LT_OUT", REPO_ROOT / "analysis-output" / "regions" / "layer_trace"))
ax = lambda a, b: np.abs((a - b + 90) % 180 - 90)


def normals(line, um):
    """Vertices (row, col) of a line and the fissure-normal angle (neurites convention: vector (d_row, d_col) = (cos, sin)) at each, tangent over +-TAN_UM."""
    P = np.asarray(line, float); s = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))] * um
    a = np.column_stack([np.interp(np.clip(s + TAN_UM, 0, s[-1]), s, P[:, k]) for k in (0, 1)])
    b = np.column_stack([np.interp(np.clip(s - TAN_UM, 0, s[-1]), s, P[:, k]) for k in (0, 1)])
    d = a - b
    return P, np.degrees(np.arctan2(d[:, 0], -d[:, 1])), s


def soma_normal(q, um):
    """Normal to the major axis of the same-subfield somata within SOMA_R_UM (per section and subfield), NaN with fewer than MIN_NB neighbours."""
    out = np.full(len(q), np.nan); pos = {i: k for k, i in enumerate(q.index)}
    for (sec, _), g in q.groupby(["section", "parcel_id"]):
        xy = g[["scene_y", "scene_x"]].to_numpy(); r = SOMA_R_UM / um[sec]; tree = cKDTree(xy)
        for k, nb in enumerate(tree.query_ball_point(xy, r)):
            if len(nb) < MIN_NB:
                continue
            c = np.cov(xy[nb].T); w, v = np.linalg.eigh(c); major = v[:, 1]                    # (row, col) of the largest-variance direction
            out[pos[g.index[k]]] = np.degrees(np.arctan2(major[0], -major[1]))                    # normal = (-major_col, major_row)
    return out


def tables(excl):
    E = pd.read_pickle("/tmp/ext_hip423.pkl")[KEY + ["lam_normal_deg", "pia_normal_deg", "dx_um"]]
    Q = pd.read_pickle("/tmp/qa_orient_hip.pkl").merge(E, on=KEY, how="left", validate="one_to_one")
    return Q[~Q.section.isin(excl)]


def evaluate(excl):
    L = json.load(open(DIR / "lines.json")); Q = tables(excl)
    notes = json.load(open(DIR / "trace_notes.json")) if (DIR / "trace_notes.json").exists() else {}      # a trace of a granule-layer band (not the fissure) is evaluated on dentate neurons only
    keys = [k for k in L if k.rsplit("_", 1)[0] not in excl]
    rows = []
    for key in keys:
        sec, side = key.rsplit("_", 1); u = L[key]["um_per_scene_px"]
        q = Q[(Q.section == sec) & ((Q.dx_um < 0) if side == "L" else (Q.dx_um > 0))].copy()
        if "granule layer" in notes.get(key, "") and "not the fissure" in notes.get(key, ""):
            q = q[q.parcel_id == 96].copy()
        P, ang, _ = normals(L[key]["scene_rc"], u); d, i = cKDTree(P).query(q[["scene_y", "scene_x"]].to_numpy())
        q["dist_um"] = d * u; q["fissure_normal"] = ang[i]; q["soma_normal"] = soma_normal(q, {sec: u}) if len(q) else np.nan
        q["trace"] = key; rows.append(q[(i > 0) & (i < len(P) - 1)])                          # nearest vertex at an end of the line: the normal is not defined there
    N = pd.concat(rows, ignore_index=True); N = N[N.dist_um <= MAX_UM]
    N["subfield"] = N.parcel_id.map(HIPPO); N["dbin"] = pd.cut(N.dist_um, [0, 500, 1000, MAX_UM], labels=["0-500", "500-1000", "1000-1500"])
    N["arbor"] = ax(N.axis_deg, N.fissure_normal)
    N["atlas"] = ax(N.lam_normal_deg, N.fissure_normal)
    N["grain"] = np.where((N.grain_coh >= GATE) & (N.grain_nn >= 5), ax(N.grain_deg, N.fissure_normal), np.nan)
    N["soma_cloud"] = ax(N.soma_normal, N.fissure_normal)
    N["pia"] = ax(N.pia_normal_deg, N.fissure_normal)
    N["arbor_best20"] = np.where(N.arbor.notna(), np.maximum(N.arbor - 20, 0), np.nan)         # bound: the deviation if every trace error (up to 20 deg) favoured the arbors
    return N, keys


def boot(v, rng, b=2000):
    v = np.asarray(v)[~np.isnan(v)]
    if len(v) < 3:
        return np.nan, np.nan
    m = rng.choice(v, (b, len(v))).mean(1); return np.percentile(m, 2.5), np.percentile(m, 97.5)


def report(N, keys):
    M = ["arbor", "arbor_best20", "atlas", "grain", "soma_cloud", "pia"]; rng = np.random.default_rng(0)
    print(f"traced hemispheres: {len(keys)} ({len({k.rsplit('_', 1)[0] for k in keys})} sections); neurons within {MAX_UM:.0f} um of the line: {len(N)}; "
          f"with arbor axis {N.arbor.notna().sum()}\nrandom = 45 deg; 0 = along the fissure normal (perpendicular to the layer)\n")
    pd.set_option("display.width", 220)
    for name, g in [("all subfields", N)] + [(s, N[N.subfield == s]) for s in HIPPO.values()]:
        print(f"== {name}: deviation from the fissure normal, mean (median) [n] ==")
        t = g.groupby("dbin", observed=True).agg(n=("arbor", "size"), **{m: (m, lambda s: f"{s.mean():.1f} ({s.median():.1f}) [{s.notna().sum()}]") for m in M})
        tot = pd.DataFrame({"n": [len(g)], **{m: [f"{g[m].mean():.1f} ({g[m].median():.1f}) [{g[m].notna().sum()}]"] for m in M}}, index=["all"])
        print(pd.concat([t, tot]).to_string())
        tm = g.groupby("trace")[M].mean(); lo = {m: boot(tm[m].to_numpy(), rng) for m in M}
        print("  mean over traced hemispheres [95% bootstrap]: " + "; ".join(f"{m} {tm[m].mean():.1f} [{lo[m][0]:.1f}, {lo[m][1]:.1f}]" for m in M) + f"  (n traces {tm[M[0]].notna().sum()})\n")
    print("== arbor deviation by arbor coherence (all subfields, within 1000 um) ==")
    g = N[N.dist_um <= 1000]; print(g.groupby(pd.cut(g.coh, [0, .3, .5, .7, 1.01]), observed=True).arbor.agg(["size", "mean", "median"]).round(1).to_string())
    print("\n== per animal arm: arbor deviation (CA1, CA2, CA3, DG pooled), traces ==")
    print(N.groupby("trace").agg(n=("arbor", "size"), arbor=("arbor", "mean"), atlas=("atlas", "mean"), grain=("grain", "mean"), soma_cloud=("soma_cloud", "mean")).round(1).to_string())


def reliability(da, db):
    A, B = json.load(open(Path(da) / "lines.json")), json.load(open(Path(db) / "lines.json")); out = []
    for k in sorted(set(A) & set(B)):
        u = A[k]["um_per_scene_px"]; Pa, ta, _ = normals(A[k]["scene_rc"], u); Pb, tb, _ = normals(B[k]["scene_rc"], B[k]["um_per_scene_px"])
        d, i = cKDTree(Pb).query(Pa[::10]); out.append(pd.DataFrame(dict(trace=k, offset_um=d * u, dtan=ax(ta[::10], tb[i]))))
    R = pd.concat(out); print("== reliability: tangent difference and offset between two traces of the same hemisphere ==")
    print(R.groupby("trace").agg(points=("dtan", "size"), median_dtan=("dtan", "median"), p90_dtan=("dtan", lambda s: s.quantile(.9)), median_offset_um=("offset_um", "median")).round(1).to_string())
    print(f"all: median tangent difference {R.dtan.median():.1f} deg, 90th percentile {R.dtan.quantile(.9):.1f} deg, median offset {R.offset_um.median():.0f} um")


if __name__ == "__main__":
    if "--reliability" in sys.argv:
        reliability(*sys.argv[sys.argv.index("--reliability") + 1:][:2])
    else:
        ex = set(sys.argv[sys.argv.index("--exclude") + 1:]) if "--exclude" in sys.argv else {DEV.split()[1]}      # default: leave out the development section
        N, keys = evaluate(ex); report(N, keys)

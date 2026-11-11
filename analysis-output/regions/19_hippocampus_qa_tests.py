"""Case vs control in CA1, CA2, CA3, DG with QA-based orientation for ALL hippocampal neurons (no 2 mm cut-off) and the neuropil-grain reference.
Decision rules fixed in plan/2026-11-05-hippocampus-orientation-plan.md:
 - the composite estimator must reproduce the stored axis (median difference < 5 deg), else stop;
 - the coherence gate G for dev_grain is the smallest grain coherence at which, in SSp-hl, the grain is on average within 30 deg of the pia normal
   (neurons with grain coherence >= G); if there is none, no grain-referenced test is run;
 - animal = unit, exact permutation test on animal means, BH within model x family; MIA and SNL cases vs controls, BTZ as bilateral calibration.
Families: grain-referenced (dev_grain), reference-free (own arbor coherence, grain coherence, share of neurons with an arbor axis), pia-referenced (dev_pia at all
depths: replication of the exploratory CA3 hit of report 5c, whose selection was by depth), each also as left-right (case-ctrl) for all subfields pooled.
Inputs as 18_orientation_qa_validation.py.  Run from neurites/:  uv run python ../analysis-output/regions/19_hippocampus_qa_tests.py | tee ../analysis-output/regions/hippocampus_qa_tests.txt"""
import itertools, os, sys
import numpy as np, pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions
from neurites.group_stats import bh_adjust

T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
NAMES = {98: "CA1", 97: "CA2", 95: "CA3", 96: "DG", 423: "SSp-hl"}
ax = lambda a, b: np.abs((a - b + 90) % 180 - 90)
KEY = ["section", "tile_iy", "tile_ix", "soma_id"]                      # soma_id alone repeats across tiles
E = pd.read_pickle("/tmp/ext_hip423.pkl")[KEY + ["pia_normal_deg", "lam_normal_deg", "lam_coh", "dx_um", "near_boundary", "thick_um"]]
Q = pd.concat([pd.read_pickle(f) for f in ("/tmp/qa_orient_hip.pkl", "/tmp/qa_orient_ctl.pkl")], ignore_index=True).merge(E, on=KEY, how="left", validate="one_to_one")
EXCL = [s for s in os.environ.get("EXCLUDE_SECTIONS", "").split(",") if s]                  # sensitivity runs: sections to leave out (report 5f); default none
Q = Q[~Q.section.isin(EXCL)].copy()
Q["animal"] = Q.section.str.split("_").str[0]; Q["model"] = Q.animal.map(lambda a: T[a]["model"]); Q["role"] = Q.animal.map(lambda a: T[a]["role"])
Q["region"] = Q.parcel_id.map(NAMES); Q["near_boundary"] = Q.near_boundary.astype(bool)
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)

# ---- rule 1: composite estimator vs stored axis
H = Q[Q.parcel_id != 423].copy()
v = H[H.stored_axis_deg.notna() & H.axis_deg.notna()]; err = ax(v.stored_axis_deg, v.axis_deg).median()
print(f"rule 1: composite vs stored axis, median difference {err:.2f} deg ({len(v)} neurons) -> {'pass' if err < 5 else 'FAIL'}")
if err >= 5:
    sys.exit("composite estimator does not reproduce the stored axis; re-run process_tile on the hippocampal tiles instead")

# ---- rule 2: coherence gate from the SSp-hl positive control
ctl = Q[(Q.parcel_id == 423) & Q.grain_deg.notna() & Q.pia_normal_deg.notna() & Q.thick_um.between(1200, 2600) & (Q.grain_nn >= 5)].copy()
ctl["d"] = ax(ctl.grain_deg, ctl.pia_normal_deg)
print("rule 2: SSp-hl, mean deviation of the grain from the pia normal among neurons with grain coherence >= t (random = 45)")
G = None
for t in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40):
    s = ctl[ctl.grain_coh >= t]
    print(f"   t = {t:.2f}: n {len(s):6d}, mean {s.d.mean():5.1f}, median {s.d.median():5.1f}")
    if G is None and len(s) >= 1000 and s.d.mean() <= 30:
        G = t
print(f"   gate G = {G}")

# ---- metrics
H["has_axis"] = H.axis_deg.notna().astype(float)
H["dev_pia"] = ax(H.axis_deg, H.pia_normal_deg)
ok = H.grain_nn >= 5
H["grain_coh_m"] = np.where(ok, H.grain_coh, np.nan)
H["dev_grain_g"] = np.where(ok & (H.grain_coh >= (G if G is not None else 9)), H.dev_grain, np.nan)
H["coh_m"] = H.coh
MINN, MID = 20, 50

def perm(a, b):
    x = np.concatenate([a, b]); n = len(a); obs = abs(a.mean() - b.mean()); c = t = 0
    for comb in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool); m[list(comb)] = True; t += 1; c += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12
    return c / t

def cmp(vals):
    a = vals[vals.role == "case"].v.to_numpy(); b = vals[vals.role == "control"].v.to_numpy()
    if min(len(a), len(b)) < 3:
        return dict(n_case=len(a), n_ctrl=len(b))
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return dict(n_case=len(a), n_ctrl=len(b), mean_case=a.mean(), mean_ctrl=b.mean(), diff=a.mean() - b.mean(), g=(a.mean() - b.mean()) / sp, p=perm(a, b))

def animal_vals(d, col):
    g = d.dropna(subset=[col]).groupby(["animal", "role"])[col].agg(["mean", "size"]).reset_index(); g = g[g["size"] >= MINN]
    return g.rename(columns={"mean": "v"})

def lr_vals(d, col):
    d = d.dropna(subset=[col, "dx_um"]); d = d[d.dx_um.abs() > MID].assign(side=lambda x: np.where(x.dx_um < 0, "L", "R"))
    g = d.groupby(["animal", "role", "side"])[col].agg(["mean", "size"]).reset_index(); g = g[g["size"] >= MINN]
    w = g.pivot_table(index=["animal", "role"], columns="side", values="mean")
    if not {"L", "R"} <= set(w.columns):
        return pd.DataFrame(columns=["animal", "role", "v"])
    w = w.dropna().reset_index(); return w.assign(v=w.L - w.R)[["animal", "role", "v"]]

FAM = {"dev_grain_g": "hippocampus grain-referenced", "coh_m": "hippocampus reference-free", "grain_coh_m": "hippocampus reference-free",
       "has_axis": "hippocampus reference-free", "dev_pia": "hippocampus pia-referenced (replication)"}
rows = []
for model in ["MIA", "SNL", "BTZ"]:
    for reg in ["CA1", "CA2", "CA3", "DG", "CA1-3+DG"]:
        d = H[(H.model == model) & ((H.region == reg) if reg != "CA1-3+DG" else True)]
        d = d if reg == "CA1-3+DG" else d[~d.near_boundary]
        for metric, fam in FAM.items():
            if metric == "dev_grain_g" and G is None:
                continue
            rows.append(dict(model=model, region=reg, family=fam, metric=metric, **cmp(animal_vals(d, metric))))
            if reg == "CA1-3+DG" and metric != "has_axis":
                rows.append(dict(model=model, region=reg, family=fam.replace("hippocampus", "hippocampus left-right (case-ctrl)"), metric=metric, **cmp(lr_vals(d, metric))))
Z = pd.DataFrame(rows)
Z["p_bh"] = Z.groupby(["model", "family"]).p.transform(lambda s: pd.Series(bh_adjust(s.dropna().to_numpy()), index=s.dropna().index).reindex(s.index))
# model-wide BH over every test of the model: the left-right families hold one test per model, where the within-family BH changes nothing
Z["p_bh_model"] = Z.groupby("model").p.transform(lambda s: pd.Series(bh_adjust(s.dropna().to_numpy()), index=s.dropna().index).reindex(s.index))
Z.to_csv(os.environ.get("TEST_OUT", "../analysis-output/regions/hippocampus_qa_tests.csv"), index=False)
print(f"\n== {Z.p.notna().sum()} tests; raw p < 0.05, smallest raw / BH-adjusted p per family ==")
print(Z[Z.p.notna()].groupby("family").agg(tests=("p", "size"), raw_lt05=("p", lambda s: (s < .05).sum()), min_p=("p", "min"), min_bh=("p_bh", "min")).round(3).to_string())
print("\n== raw p < 0.10 ==")
print(Z[Z.p < .10][["model", "region", "family", "metric", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "diff", "g", "p", "p_bh", "p_bh_model"]].round(3).to_string(index=False))
print("\n== all-hippocampus summary (CA1-3+DG, both hemispheres) ==")
print(Z[(Z.region == "CA1-3+DG") & ~Z.family.str.contains("left-right")][["model", "metric", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "diff", "g", "p"]].round(3).to_string(index=False))
print("\n== coverage by arm: neurons with an arbor axis; neurons passing the grain gate ==")
H["pass_gate"] = (H.grain_coh_m >= (G if G is not None else 9)).astype(float)
print(H.groupby(["model", "role"]).agg(neurons=("soma_id", "size"), has_axis=("has_axis", "mean"), grain_gate=("pass_gate", "mean"), grain_coh=("grain_coh_m", "mean"), mean_dev_grain=("dev_grain_g", "mean")).round(3).to_string())

print("\n== dev_grain (gated) and dev_pia by subfield, case vs control ==")
print(Z[Z.metric.isin(["dev_grain_g", "dev_pia"]) & ~Z.family.str.contains("left-right")][["model", "region", "metric", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "diff", "g", "p", "p_bh"]].round(3).to_string(index=False))
print("\n== left-right (case - control of left minus right), all subfields pooled ==")
print(Z[Z.family.str.contains("left-right")][["model", "family", "metric", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "diff", "g", "p", "p_bh", "p_bh_model"]].round(3).to_string(index=False))

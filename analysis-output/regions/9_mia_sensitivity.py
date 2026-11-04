"""MIA sensitivity to the roles of animals 5 and 12 (arm assigned by name majority).
Scenarios: as assigned | exclude 5 and 12 | 5 and 12 as cases.  Left = affected hemisphere (image-left).
Endpoint A (primary): SSp-hl L5+L6 left-minus-right deviation, case vs control.  B: SSp-hl layers, both hemispheres pooled.
C: other regions, all layers below L1.   Run from neurites/:  uv run python ../analysis-output/regions/9_mia_sensitivity.py"""
import itertools, numpy as np, pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions
T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
R = pd.read_pickle("/tmp/rel_depth_hemi.pkl")
R["animal"] = R.section.str.split("_").str[0]
R = R[R.animal.map(lambda a: T[a]["model"]) == "MIA"].copy()
NAMES = {405: "PL", 413: "ILA", 411: "Cg1", 10: "Cg2", 423: "SSp-hl", 417: "SSp-fl", 420: "SSp-f", 425: "SSp-bf", 429: "SSp-tr", 418: "SSp-dz", 422: "SSs"}
R["region"] = R.parcel_id.map(NAMES)
q = R[(R.thick_um >= 1200) & (R.thick_um <= 2600) & R.orient_dev_deg.notna() & ~R.near_boundary.astype(bool)].copy()
q["side"] = np.where(q.dx_um < 0, "L", "R"); q.loc[q.dx_um.abs() <= 50, "side"] = None; q.loc[q.dx_um.isna(), "side"] = None
MINN = 20
SCEN = {"as assigned": {}, "exclude 5,12": {"5": None, "12": None}, "5,12 as cases": {"5": "case", "12": "case"}}
def role_of(a, s):
    return s.get(a, T[a]["role"])
def perm_p(a, b):
    x = np.concatenate([a, b]); n = len(a); obs = abs(a.mean() - b.mean()); c = t = 0
    for comb in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool); m[list(comb)] = True; t += 1; c += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12
    return c / t
def compare(vals):
    """vals: DataFrame animal, role, v -> (n_case, n_ctrl, diff, g, p, sd_pooled)"""
    a = vals[vals.role == "case"].v.to_numpy(); b = vals[vals.role == "control"].v.to_numpy()
    if min(len(a), len(b)) < 3: return dict(n_case=len(a), n_ctrl=len(b))
    sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
    return dict(n_case=len(a), n_ctrl=len(b), diff=a.mean()-b.mean(), sd=sp, g=(a.mean()-b.mean())/sp, p=perm_p(a, b))
def animal_vals(d, role_map, minn=MINN):
    g = d.groupby("animal").orient_dev_deg.agg(["mean", "size"]); g = g[g["size"] >= minn]
    return pd.DataFrame({"animal": g.index, "role": [role_map[a] for a in g.index], "v": g["mean"].to_numpy()}).dropna(subset=["role"])
def lr_vals(d, role_map):
    g = d.groupby(["animal", "side"]).orient_dev_deg.agg(["mean", "size"]).reset_index(); g = g[g["size"] >= MINN]
    w = g.pivot_table(index="animal", columns="side", values="mean")
    w = (w.L - w.R).dropna()
    return pd.DataFrame({"animal": w.index, "role": [role_map[a] for a in w.index], "v": w.to_numpy()}).dropna(subset=["role"])
BANDS = {"L2/3": (.10, .35), "L4": (.35, .50), "L5": (.50, .75), "L6": (.75, 1.01), "L5+L6": (.50, 1.01)}
out = []
for name, s in SCEN.items():
    rm = {a: role_of(a, s) for a in q.animal.unique()}
    hl = q[q.region == "SSp-hl"]
    d = hl[(hl.rel_depth >= .5) & (hl.rel_depth < 1.01)]
    out.append(dict(scenario=name, test="A PRIMARY SSp-hl L5+L6 left-right (interaction)", **compare(lr_vals(d, rm))))
    aca = q[q.region.isin(["Cg1", "Cg2"]) & (q.rel_depth >= .1)]
    out.append(dict(scenario=name, test="A2 exploratory: ACA below L1 left-right (interaction)", **compare(lr_vals(aca, rm))))
    for b, (lo, hi) in BANDS.items():
        out.append(dict(scenario=name, test=f"B SSp-hl {b} (both hemispheres)", **compare(animal_vals(hl[(hl.rel_depth >= lo) & (hl.rel_depth < hi)], rm))))
    for reg, regs in {"SSp (all)": ["SSp-bf", "SSp-dz", "SSp-f", "SSp-fl", "SSp-hl", "SSp-tr"], "PL": ["PL"], "ILA": ["ILA"], "ACA": ["Cg1", "Cg2"]}.items():
        dd = q[q.region.isin(regs) & (q.rel_depth >= .1)]
        out.append(dict(scenario=name, test=f"C {reg} below L1 (both hemispheres)", **compare(animal_vals(dd, rm))))
O = pd.DataFrame(out)
O.to_csv("../analysis-output/regions/mia_sensitivity.csv", index=False)
pd.set_option("display.width", 220)
for t, g in O.groupby("test", sort=True):
    print(g[["scenario", "n_case", "n_ctrl", "diff", "sd", "g", "p"]].round(3).to_string(index=False, header=(t.startswith("A"))), "  <-", t)

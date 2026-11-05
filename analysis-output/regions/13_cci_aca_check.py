"""Descriptive check of left-right (affected - other) arbor deviation in CCI (1 case = animal 50, 1 sham = animal 51)
against the animal-level values of the other models.  Needs /tmp/rel_depth_hemi.pkl (MIA, SNL, BTZ) and
/tmp/rel_depth_hemi_cci.pkl (HEMI_MODELS=CCI HEMI_OUT=... 6_hemisphere.py).
Run from neurites/:  uv run python ../analysis-output/regions/13_cci_aca_check.py"""
import numpy as np, pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions

T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
R = pd.concat([pd.read_pickle("/tmp/rel_depth_hemi.pkl"), pd.read_pickle("/tmp/rel_depth_hemi_cci.pkl")], ignore_index=True)
R["animal"] = R.section.str.split("_").str[0]; R["slide"] = R.section.str.rsplit("_s", n=1).str[0]
R["model"] = R.animal.map(lambda a: T[a]["model"]); R["role"] = R.animal.map(lambda a: T[a]["role"])
NAMES = {405: "PL", 413: "ILA", 411: "Cg1", 10: "Cg2", 423: "SSp-hl", 417: "SSp-fl", 420: "SSp-f", 425: "SSp-bf", 429: "SSp-tr", 418: "SSp-dz", 422: "SSs"}
R["region"] = R.parcel_id.map(NAMES)
q = R[(R.thick_um >= 1200) & (R.thick_um <= 2600) & R.orient_dev_deg.notna() & ~R.near_boundary.astype(bool) & (R.dx_um.abs() > 50) & (R.rel_depth >= .1)].copy()
q["side"] = np.where(q.dx_um < 0, "L", "R")
REG = {"ACA": ["Cg1", "Cg2"], "Cg1": ["Cg1"], "Cg2": ["Cg2"], "PL": ["PL"], "SSp-hl": ["SSp-hl"], "SSp ref (non-hl)": ["SSp-bf", "SSp-dz", "SSp-f", "SSp-fl", "SSp-tr", "SSs"]}
MINN = 20
rng = np.random.default_rng(0)

def lr(d, by):
    g = d.groupby(by + ["side"]).orient_dev_deg.agg(["mean", "size"]).reset_index(); g = g[g["size"] >= MINN]
    w = g.pivot_table(index=by, columns="side", values="mean")
    return (w.L - w.R).dropna() if {"L", "R"} <= set(w.columns) else pd.Series(dtype=float)

print("== CCI animals: left - right deviation (deg); animal value (neurons L/R), slide-level mean [bootstrap 95% CI over slides] (n slides) ==")
for reg, regs in REG.items():
    for an in ["50", "51"]:
        d = q[(q.animal == an) & q.region.isin(regs)]
        a = lr(d, ["animal"]); s = lr(d, ["animal", "slide"])
        nl, nr = (d.side == "L").sum(), (d.side == "R").sum()
        if len(a) == 0: print(f"{reg:17s} animal {an} ({T[an]['role']}): too few neurons ({nl}/{nr})"); continue
        sv = s.to_numpy(); ci = np.percentile([rng.choice(sv, len(sv)).mean() for _ in range(4000)], [2.5, 97.5]) if len(sv) >= 3 else (np.nan, np.nan)
        print(f"{reg:17s} animal {an} ({T[an]['role']:7s}): {a.iloc[0]:+6.1f} ({nl}/{nr})   slides {sv.mean() if len(sv) else np.nan:+6.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] (n={len(sv)})")

print("\n== reference: animal-level ACA left - right in the other models (deg) ==")
dA = lr(q[q.region.isin(REG["ACA"]) & (q.model != "CCI")], ["animal"]).to_frame("D")
dA["model"] = dA.index.map(lambda a: T[a]["model"]); dA["role"] = dA.index.map(lambda a: T[a]["role"])
print(dA.groupby(["model", "role"]).D.agg(["size", "mean", "min", "max"]).round(1).to_string())
c = lr(q[q.region.isin(REG["ACA"]) & (q.animal == "50")], ["animal"]); k = lr(q[q.region.isin(REG["ACA"]) & (q.animal == "51")], ["animal"])
if len(c) and len(k):
    ctrl = dA[(dA.model.isin(["MIA", "SNL"])) & (dA.role == "control")].D; case = dA[(dA.model.isin(["MIA", "SNL"])) & (dA.role == "case")].D
    print(f"\nCCI case {c.iloc[0]:+.1f}: percentile among MIA+SNL cases (n={len(case)}) {100 * (case < c.iloc[0]).mean():.0f}, among MIA+SNL controls (n={len(ctrl)}) {100 * (ctrl < c.iloc[0]).mean():.0f}")
    print(f"CCI sham {k.iloc[0]:+.1f}: percentile among MIA+SNL cases {100 * (case < k.iloc[0]).mean():.0f}, among MIA+SNL controls {100 * (ctrl < k.iloc[0]).mean():.0f}")
    print(f"CCI case - sham = {c.iloc[0] - k.iloc[0]:+.1f} (MIA -6.0, SNL -5.8)")

print("\n== do the medial regions share an animal-level left - right offset? corr across animals (all models incl. CCI) ==")
J = pd.concat({k: lr(q[q.region.isin(v)], ["animal"]) for k, v in REG.items() if k in ("ACA", "PL", "SSp-hl", "SSp ref (non-hl)")}, axis=1).dropna()
print(f"n animals {len(J)}"); print(J.corr().round(2).to_string())

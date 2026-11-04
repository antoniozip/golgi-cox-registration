"""Diagnose the left-right asymmetry of arbor deviation in PL (control animals, MIA 7/7 positive).
Run from neurites/:  uv run python ../analysis-output/regions/8_pl_asymmetry.py"""
import numpy as np, pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions
T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
R = pd.read_pickle("/tmp/rel_depth_hemi.pkl")
R["animal"] = R.section.str.split("_").str[0]
R["model"] = R.animal.map(lambda a: T[a]["model"]); R["role"] = R.animal.map(lambda a: T[a]["role"])
NAMES = {405: "PL", 413: "ILA", 411: "Cg1", 10: "Cg2", 423: "SSp-hl", 417: "SSp-fl", 420: "SSp-f",
         425: "SSp-bf", 429: "SSp-tr", 418: "SSp-dz", 422: "SSs"}
R["region"] = R.parcel_id.map(NAMES)
q = R[(R.thick_um >= 1200) & (R.thick_um <= 2600) & R.orient_dev_deg.notna() & ~R.near_boundary.astype(bool) & (R.dx_um.abs() > 50)].copy()
q["side"] = np.where(q.dx_um < 0, "L", "R"); q["adx"] = q.dx_um.abs()
pd.set_option("display.width", 220)

def lr(d, col="orient_dev_deg", minn=20):
    g = d.groupby(["animal", "side"])[col].agg(["mean", "size"]).reset_index(); g = g[g["size"] >= minn]
    w = g.pivot_table(index="animal", columns="side", values="mean")
    return (w.L - w.R).dropna() if {"L", "R"} <= set(w.columns) else pd.Series(dtype=float)

print("== D1. L-R of mean deviation, per region, pooled over ALL animals (per-animal differences) ==")
rows = []
for reg in ["PL", "ILA", "Cg1", "Cg2", "SSp-hl", "SSp-fl", "SSp-bf", "SSs"]:
    for grp, d in [("all", q), ("MIA", q[q.model == "MIA"]), ("SNL", q[q.model == "SNL"]), ("BTZ", q[q.model == "BTZ"])]:
        s = lr(d[d.region == reg]); 
        if len(s) >= 4: rows.append(dict(region=reg, group=grp, n=len(s), mean=s.mean(), pos=(s > 0).sum(), sem=s.std() / np.sqrt(len(s))))
print(pd.DataFrame(rows).round(2).to_string(index=False))

pl = q[q.region == "PL"]
print("\n== D2. PL deviation by side and distance from the midline (all animals, neuron-level means) ==")
pl = pl.assign(bin=pd.cut(pl.adx, [50, 200, 400, 600, 900, 5000]))
print(pl.groupby(["bin", "side"], observed=True).orient_dev_deg.agg(["mean", "size"]).unstack().round(1).to_string())
print("mean |dx| (um) per side:", pl.groupby("side").adx.mean().round(0).to_dict(),
      "| mean d_pia:", pl.groupby("side").d_pia_um.mean().round(0).to_dict(),
      "| mean rel_depth:", pl.groupby("side").rel_depth.mean().round(3).to_dict(),
      "| mean thickness:", pl.groupby("side").thick_um.mean().round(0).to_dict())

print("\n== D3. per-animal PL L-R of dev vs L-R of mean |dx| (midline-offset test) ==")
dd = lr(pl.assign(v=pl.adx), "v", 20)
ee = lr(pl, "orient_dev_deg")
j = pd.concat([ee.rename("dev_LR"), dd.rename("adx_LR")], axis=1).dropna()
print(f"n={len(j)} corr(dev_LR, adx_LR)={j.corr().iloc[0,1]:.2f}; animals with L-R |dx| > 0 (left PL farther from axis): {(j.adx_LR>0).sum()}")

print("\n== D4. per-section PL L-R (MIA controls and cases), sections with >=20 neurons per side ==")
sec = []
for (s, an, model, role), d in pl.groupby(["section", "animal", "model", "role"]):
    l, r = d[d.side == "L"].orient_dev_deg, d[d.side == "R"].orient_dev_deg
    if len(l) >= 20 and len(r) >= 20: sec.append(dict(section=s, model=model, role=role, nL=len(l), nR=len(r), LR=l.mean() - r.mean()))
S = pd.DataFrame(sec)
print(S.groupby(["model", "role"]).LR.agg(["size", "mean", "median", lambda x: (x > 0).mean()]).round(2).rename(columns={"<lambda_0>": "frac_pos"}).to_string())
print(S[S.model == "MIA"].sort_values("LR").round(1).to_string(index=False))

print("\n== D5. depth-standardised L-R (equal weight on 0.1-wide relative-depth bins that have >=8 neurons per side) ==")
def lr_std(d, minb=8):
    d = d.assign(b=np.floor(d.rel_depth * 10).clip(0, 9))
    out = {}
    for an, g in d.groupby("animal"):
        diffs = []
        for b, gb in g.groupby("b"):
            l, r = gb[gb.side == "L"].orient_dev_deg, gb[gb.side == "R"].orient_dev_deg
            if len(l) >= minb and len(r) >= minb: diffs.append(l.mean() - r.mean())
        if len(diffs) >= 3: out[an] = np.mean(diffs)
    return pd.Series(out)
rows = []
for reg in ["PL", "Cg1", "Cg2", "SSp-hl", "SSs"]:
    for grp, d in [("all", q), ("MIA", q[q.model == "MIA"]), ("SNL", q[q.model == "SNL"]), ("BTZ", q[q.model == "BTZ"])]:
        s = lr_std(d[d.region == reg])
        if len(s) >= 4: rows.append(dict(region=reg, group=grp, n=len(s), mean=s.mean(), pos=(s > 0).sum(), sem=s.std() / np.sqrt(len(s))))
print(pd.DataFrame(rows).round(2).to_string(index=False))

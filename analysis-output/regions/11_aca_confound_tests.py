"""Is the ACA left-right case-vs-control contrast (MIA -6.0, SNL -5.8 deg) a slide/batch or sham/cohort artefact?
T1 cohort/sham: left-right per region x model x arm; MIA/SNL arms vs the bilateral BTZ reference.
T2 slide/batch: slide-level variance, vetrino-number strata, reference-region adjustment, leave-one-animal-out, distance from midline.
Run from neurites/:  uv run python ../analysis-output/regions/11_aca_confound_tests.py"""
import itertools, numpy as np, pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions

T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
R = pd.read_pickle("/tmp/rel_depth_hemi.pkl")
R["animal"] = R.section.str.split("_").str[0]
R["slide"] = R.section.str.rsplit("_s", n=1).str[0]
R["vet"] = R.slide.str.extract(r"[vV]etrino(\d+)")[0].astype(int)
R["model"] = R.animal.map(lambda a: T[a]["model"]); R["role"] = R.animal.map(lambda a: T[a]["role"])
NAMES = {405: "PL", 413: "ILA", 411: "Cg1", 10: "Cg2", 423: "SSp-hl", 417: "SSp-fl", 420: "SSp-f", 425: "SSp-bf", 429: "SSp-tr", 418: "SSp-dz", 422: "SSs"}
R["region"] = R.parcel_id.map(NAMES)
q = R[(R.thick_um >= 1200) & (R.thick_um <= 2600) & R.orient_dev_deg.notna() & ~R.near_boundary.astype(bool) & (R.dx_um.abs() > 50) & (R.rel_depth >= .1)].copy()
q["side"] = np.where(q.dx_um < 0, "L", "R")
MINN = 20
ACA, REF = ["Cg1", "Cg2"], ["SSp-bf", "SSp-dz", "SSp-f", "SSp-fl", "SSp-tr", "SSs"]       # reference: lateral cortex, not hindlimb
pd.set_option("display.width", 220)

def perm(a, b, nmax=200000):
    x = np.concatenate([a, b]); n = len(a); obs = abs(a.mean() - b.mean()); combs = itertools.combinations(range(len(x)), n)
    c = t = 0
    for comb in combs:
        m = np.zeros(len(x), bool); m[list(comb)] = True; t += 1; c += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12
    return c / t

def D(d, by=("animal",), minn=MINN):
    g = d.groupby(list(by) + ["side"]).orient_dev_deg.agg(["mean", "size"]).reset_index(); g = g[g["size"] >= minn]
    w = g.pivot_table(index=list(by), columns="side", values="mean")
    return (w.L - w.R).dropna().rename("D") if {"L", "R"} <= set(w.columns) else pd.Series(dtype=float, name="D")

meta = q.drop_duplicates("animal").set_index("animal")[["model", "role"]]
print("== T1. left - right deviation (deg) per region, animal means; n animals in brackets ==")
rows = []
for reg, regs in {"ACA": ACA, "Cg1": ["Cg1"], "Cg2": ["Cg2"], "PL": ["PL"], "SSp-hl": ["SSp-hl"], "SSp ref (non-hl)": REF}.items():
    d = D(q[q.region.isin(regs)]); d = d.to_frame().join(meta)
    row = {"region": reg}
    for (m, r), g in d.groupby(["model", "role"]):
        row[f"{m} {r}"] = f"{g.D.mean():+.1f} [{len(g)}]"
    rows.append(row)
print(pd.DataFrame(rows).set_index("region").to_string())

print("\n== T1b. ACA left - right: right-injury arms vs the bilateral BTZ reference (exact permutation) ==")
dA = D(q[q.region.isin(ACA)]).to_frame().join(meta); btz = dA[dA.model == "BTZ"].D.to_numpy()
t1 = []
for m in ["MIA", "SNL"]:
    for r in ["control", "case"]:
        a = dA[(dA.model == m) & (dA.role == r)].D.to_numpy()
        t1.append(dict(arm=f"{m} {r}", n=len(a), mean=a.mean(), btz_mean=btz.mean(), n_btz=len(btz), diff=a.mean() - btz.mean(), p=perm(a, btz)))
print(pd.DataFrame(t1).round(3).to_string(index=False))

print("\n== T2a. slides per arm, MIA and SNL (vetrino number) ==")
s = q[q.model.isin(["MIA", "SNL"])].drop_duplicates("slide")
print(pd.crosstab([s.model, s.role], s.vet).to_string())

print("\n== T2b. ACA left - right at slide level: how much is animal-level? ==")
ds = D(q[q.region.isin(ACA)], by=("animal", "slide")).reset_index(); ds = ds.join(meta, on="animal")
for m in ["MIA", "SNL"]:
    g = ds[ds.model == m]; k = g.groupby("animal").D.size(); g = g[g.animal.isin(k[k >= 2].index)]
    ga = g.groupby("animal").D; n, N = ga.ngroups, len(g)
    ssb = (ga.size() * (ga.mean() - g.D.mean()) ** 2).sum(); ssw = ((g.D - ga.transform("mean")) ** 2).sum()
    msb, msw = ssb / (n - 1), ssw / (N - n); n0 = (N - (ga.size() ** 2).sum() / N) / (n - 1)
    print(f"{m}: {n} animals with >=2 slides, {N} slides; between-animal SD {np.sqrt(max((msb - msw) / n0, 0)):.1f}, within-animal (slide-to-slide) SD {np.sqrt(msw):.1f}, ICC {max((msb - msw) / (msb + (n0 - 1) * msw), 0):.2f}")

print("\n== T2c. case - control in ACA left - right within each vetrino number (slide-level values averaged per animal) ==")
rows = []
for m in ["MIA", "SNL"]:
    for v in sorted(ds.slide.str.extract(r"[vV]etrino(\d+)")[0].astype(int).unique()):
        g = ds[(ds.model == m) & (ds.slide.str.extract(r"[vV]etrino(\d+)")[0].astype(int) == v)].groupby(["animal", "role"]).D.mean().reset_index()
        a, b = g[g.role == "case"].D.to_numpy(), g[g.role == "control"].D.to_numpy()
        rows.append(dict(model=m, vetrino=v, n_case=len(a), n_ctrl=len(b), diff=(a.mean() - b.mean()) if min(len(a), len(b)) else np.nan))
print(pd.DataFrame(rows).round(2).to_string(index=False))

print("\n== T2d. reference-region adjustment: ACA D ~ role + D(lateral SSp/SSs), animals; role effect (deg) with permutation p over role labels ==")
dr = D(q[q.region.isin(REF)]).rename("Dref")
J = dA.join(dr).dropna()
rows = []
for m in ["MIA", "SNL"]:
    g = J[J.model == m]; y = g.D.to_numpy(); roles = (g.role == "case").to_numpy().astype(float); ref = g.Dref.to_numpy()
    fit = lambda r: np.linalg.lstsq(np.column_stack([np.ones(len(y)), r, ref]), y, rcond=None)[0]
    b = fit(roles); n = int(roles.sum()); obs = abs(b[1]); c = t = 0
    for comb in itertools.combinations(range(len(y)), n):
        r = np.zeros(len(y)); r[list(comb)] = 1; t += 1; c += abs(fit(r)[1]) >= obs - 1e-12
    unadj = y[roles == 1].mean() - y[roles == 0].mean()
    rows.append(dict(model=m, n=len(y), corr_ACA_vs_ref=np.corrcoef(y, ref)[0, 1], unadjusted_diff=unadj, adjusted_role_effect=b[1], p_adjusted=c / t))
print(pd.DataFrame(rows).round(3).to_string(index=False))

print("\n== T2e. leave-one-animal-out: ACA case - control left - right ==")
rows = []
for m in ["MIA", "SNL"]:
    g = dA[dA.model == m]
    for an in g.index:
        h = g.drop(an); a, b = h[h.role == "case"].D.to_numpy(), h[h.role == "control"].D.to_numpy()
        rows.append(dict(model=m, dropped=an, role=g.loc[an, "role"], diff=a.mean() - b.mean(), p=perm(a, b)))
L = pd.DataFrame(rows)
print(L.groupby("model").agg(min_diff=("diff", "min"), max_diff=("diff", "max"), max_p=("p", "max"), min_p=("p", "min")).round(3).to_string())
print(L.sort_values("p").tail(4).round(3).to_string(index=False))

print("\n== T2f. ACA left - right by distance from the midline, case - control (animal means per bin) ==")
q["adx"] = q.dx_um.abs(); q["bin"] = pd.cut(q.adx, [50, 150, 300, 600, 5000])
rows = []
for m in ["MIA", "SNL"]:
    for b, d in q[q.region.isin(ACA) & (q.model == m)].groupby("bin", observed=True):
        v = D(d).to_frame().join(meta); a, c = v[v.role == "case"].D.to_numpy(), v[v.role == "control"].D.to_numpy()
        rows.append(dict(model=m, bin=str(b), n_case=len(a), n_ctrl=len(c), diff=(a.mean() - c.mean()) if min(len(a), len(c)) >= 3 else np.nan))
print(pd.DataFrame(rows).round(2).to_string(index=False))

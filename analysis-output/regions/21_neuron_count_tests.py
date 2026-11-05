"""Neuron numbers: how many neurons are available per animal and region, and do they differ between cases and controls?
Input: /tmp/neuron_density.pkl (20_neuron_density.py).  Animal = unit; exact permutation test on animal values; BH within model x family;
MIA and SNL cases vs controls, BTZ (bilateral) as a calibration; CCI and SNI excluded.  Left-right only as the case-vs-control difference of ln(density L / density R).
Density = detected somata / parcel area (mm2) summed over the animal's sections (ratio of sums, so sections with more tissue weigh more); cortex uses
the thickness-QC classes (1200-2600 um), whole region = L1-L6 bands, all hemisphere classes.
Families: density whole region | density by layer band (SSp-hl, PL, ILA, ACA) | left-right density ratio | share of neurons with an arbor | coverage (area per section).
Run from neurites/:  uv run python ../analysis-output/regions/21_neuron_count_tests.py | tee ../analysis-output/regions/neuron_count_tests.txt"""
import itertools
import numpy as np, pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions
from neurites.group_stats import bh_adjust

T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
D = pd.read_pickle("/tmp/neuron_density.pkl")
D["animal"] = D.section.str.split("_").str[0]; D["model"] = D.animal.map(lambda a: T[a]["model"]); D["role"] = D.animal.map(lambda a: T[a]["role"])
REGS = {"SSp-hl": [423], "SSp (all)": [417, 420, 425, 429, 418, 423], "PL": [405], "ILA": [413], "ACA": [411, 10], "SSs": [422], "M1": [408], "M2": [406],
        "CA1": [98], "CA2": [97], "CA3": [95], "DG": [96], "Hippocampus": [98, 97, 95, 96],
        "Cortex (pooled, post hoc)": [417, 420, 425, 429, 418, 423, 405, 413, 411, 10, 422, 408, 406]}
HIP = {"CA1", "CA2", "CA3", "DG", "Hippocampus"}
BANDS = {"L1": ["L1"], "L2/3": ["L2/3"], "L4": ["L4"], "L5": ["L5"], "L6": ["L6"], "L5+L6": ["L5", "L6"]}
PRIMARY = ["SSp-hl", "PL", "ILA", "ACA"]
MIN_AREA, MIN_SIDE_AREA, MIN_SIDE_N = 0.5, 0.25, 5
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 40)

def cls(reg, bands=None, sides=None):
    d = D[D.parcel_id.isin(REGS[reg])]
    d = d[d.band == "none"] if reg in HIP else d[d.band.isin(bands or ["L1", "L2/3", "L4", "L5", "L6"])]
    return d[d.side.isin(sides)] if sides else d

def per_animal(d, cols=("area_mm2", "n_all", "n_arbor", "n_orient")):
    g = d.groupby(["animal", "model", "role"])[list(cols)].sum().reset_index()
    g["sections"] = g.animal.map(d.groupby("animal").section.nunique())
    return g

def perm(a, b):
    x = np.concatenate([a, b]); n = len(a); obs = abs(a.mean() - b.mean()); c = t = 0
    for comb in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool); m[list(comb)] = True; t += 1; c += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12
    return c / t

def cmp(v):
    a = v[v.role == "case"].v.dropna().to_numpy(); b = v[v.role == "control"].v.dropna().to_numpy()
    if min(len(a), len(b)) < 3:
        return dict(n_case=len(a), n_ctrl=len(b))
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return dict(n_case=len(a), n_ctrl=len(b), mean_case=a.mean(), mean_ctrl=b.mean(), diff=a.mean() - b.mean(), ratio=a.mean() / b.mean() if b.mean() else np.nan,
                g=(a.mean() - b.mean()) / sp, p=perm(a, b))

# ---------------------------------------------------------------- assessment: how many neurons are there?
print("== assessment: neurons per animal and region (MIA, SNL, BTZ; all hemisphere classes; cortex = QC-pass bands) ==")
print("   n_all = detected somata, n_arbor = with a usable arbor, n_orient = with a pipeline orientation outside parcel boundaries (<= 2 mm from the pia)")
rows = []
for reg in REGS:
    g = per_animal(cls(reg))
    for (m, r), s in g.groupby(["model", "role"]):
        rows.append(dict(region=reg, model=m, role=r, animals=len(s), sections_med=s.sections.median(), area_mm2_med=s.area_mm2.median(), n_all_total=int(s.n_all.sum()),
                         n_all_med=s.n_all.median(), n_all_min=s.n_all.min(), n_all_max=s.n_all.max(), n_orient_med=s.n_orient.median(), n_orient_min=s.n_orient.min(),
                         animals_ge20_orient=int((s.n_orient >= 20).sum())))
A = pd.DataFrame(rows)
print(A.round(1).to_string(index=False))
print("\n== animals with >= 20 oriented neurons on BOTH sides (needed for the left-right endpoint; pipeline orientation, thickness QC, not near a boundary) ==")
rows = []
for reg in PRIMARY + ["SSs", "M1", "M2"]:
    d = cls(reg, sides=["L", "R"]).groupby(["animal", "model", "role", "side"]).n_orient.sum().unstack("side").reset_index()
    for (m, r), s in d.groupby(["model", "role"]):
        rows.append(dict(region=reg, model=m, role=r, animals=len(s), both_sides_ge20=int(((s.L >= 20) & (s.R >= 20)).sum()), median_L=s.L.median(), median_R=s.R.median()))
print(pd.DataFrame(rows).pivot_table(index=["region", "model"], columns="role", values=["animals", "both_sides_ge20"], aggfunc="first").to_string())

# ---------------------------------------------------------------- tests
tests = []
def add(model, region, family, band, metric, v):
    tests.append(dict(model=model, region=region, family=family, band=band, metric=metric, **cmp(v)))

for model in ["MIA", "SNL", "BTZ"]:
    for reg in REGS:
        g = per_animal(cls(reg)); g = g[(g.model == model) & (g.area_mm2 >= MIN_AREA)]
        add(model, reg, "density whole region", "all", "neurons_per_mm2", g.assign(v=g.n_all / g.area_mm2))
        add(model, reg, "share with an arbor", "all", "frac_arbor", g.assign(v=g.n_arbor / g.n_all))
        add(model, reg, "coverage (area per section)", "all", "area_mm2_per_section", g.assign(v=g.area_mm2 / g.sections))
        sl = cls(reg, sides=["L", "R"]).groupby(["animal", "model", "role", "side"])[["area_mm2", "n_all"]].sum().unstack("side")
        sl = sl[sl.index.get_level_values("model") == model]
        ok = (sl[("area_mm2", "L")] >= MIN_SIDE_AREA) & (sl[("area_mm2", "R")] >= MIN_SIDE_AREA) & (sl[("n_all", "L")] >= MIN_SIDE_N) & (sl[("n_all", "R")] >= MIN_SIDE_N)
        sl = sl[ok]
        v = np.log((sl[("n_all", "L")] / sl[("area_mm2", "L")]) / (sl[("n_all", "R")] / sl[("area_mm2", "R")]))
        add(model, reg, "left-right density ratio (case-ctrl)", "all", "ln(dens L / dens R)", v.rename("v").reset_index())
    for reg in PRIMARY:
        for band, bs in BANDS.items():
            g = per_animal(cls(reg, bands=bs)); g = g[(g.model == model) & (g.area_mm2 >= MIN_AREA / 2)]
            add(model, reg, "density by layer band", band, "neurons_per_mm2", g.assign(v=g.n_all / g.area_mm2))
        sl = cls(reg, bands=["L5", "L6"], sides=["L", "R"]).groupby(["animal", "model", "role", "side"])[["area_mm2", "n_all"]].sum().unstack("side")
        sl = sl[sl.index.get_level_values("model") == model]
        ok = (sl[("area_mm2", "L")] >= MIN_SIDE_AREA / 2) & (sl[("area_mm2", "R")] >= MIN_SIDE_AREA / 2) & (sl[("n_all", "L")] >= MIN_SIDE_N) & (sl[("n_all", "R")] >= MIN_SIDE_N)
        sl = sl[ok]
        v = np.log((sl[("n_all", "L")] / sl[("area_mm2", "L")]) / (sl[("n_all", "R")] / sl[("area_mm2", "R")]))
        add(model, reg, "left-right density ratio (case-ctrl)", "L5+L6", "ln(dens L / dens R)", v.rename("v").reset_index())
Z = pd.DataFrame(tests)
Z["p_bh"] = Z.groupby(["model", "family"]).p.transform(lambda s: pd.Series(bh_adjust(s.dropna().to_numpy()), index=s.dropna().index).reindex(s.index))
Z.to_csv("../analysis-output/regions/neuron_count_tests.csv", index=False)
print(f"\n== {Z.p.notna().sum()} tests: raw p < 0.05 and smallest raw / BH-adjusted p per family ==")
print(Z[Z.p.notna()].groupby("family").agg(tests=("p", "size"), raw_lt05=("p", lambda s: (s < .05).sum()), min_p=("p", "min"), min_bh=("p_bh", "min")).round(3).to_string())
print("\n== raw p < 0.10 ==")
print(Z[Z.p < .10][["model", "region", "family", "band", "metric", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "ratio", "g", "p", "p_bh"]].round(3).to_string(index=False))
print("\n== density whole region (neurons / mm2), case vs control ==")
print(Z[Z.family == "density whole region"][["model", "region", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "ratio", "g", "p", "p_bh"]].round(3).to_string(index=False))
print("\n== left-right density ratio, case - control of ln(L/R), whole region ==")
print(Z[(Z.family == "left-right density ratio (case-ctrl)") & (Z.band == "all")][["model", "region", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "diff", "g", "p", "p_bh"]].round(3).to_string(index=False))
print("\n== coverage: parcel area per section (mm2) ==")
print(Z[Z.family == "coverage (area per section)"][["model", "region", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "p"]].round(3).to_string(index=False))

print("\n== between-animal spread of the whole-region density and the effect the design could detect (80 % power, two-sided 0.05, normal approximation) ==")
rows = []
for reg in ["SSp-hl", "PL", "ACA", "M1", "Cortex (pooled, post hoc)", "Hippocampus"]:
    g = per_animal(cls(reg)); g = g[g.area_mm2 >= MIN_AREA].assign(dens=lambda x: x.n_all / x.area_mm2)
    for model in ["MIA", "SNL", "BTZ"]:
        a, b = (g[(g.model == model) & (g.role == r)].dens.to_numpy() for r in ("case", "control"))
        if min(len(a), len(b)) < 3:
            continue
        cv = np.sqrt((((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))) / np.concatenate([a, b]).mean()
        rows.append(dict(region=reg, model=model, n_case=len(a), n_ctrl=len(b), mean_density=np.concatenate([a, b]).mean(), cv_between_animals=cv,
                         detectable_difference=(1.96 + 0.84) * cv * np.sqrt(1 / len(a) + 1 / len(b))))
print(pd.DataFrame(rows).round(3).to_string(index=False))

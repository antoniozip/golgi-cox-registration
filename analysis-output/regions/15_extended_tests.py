"""Case vs control in SSs (422), M1 (408), M2 (406) and the hippocampal subfields (CA1 98, CA2 97, CA3 95, DG 96).
Animal = unit; exact permutation test on animal means; BH within model x family.  CCI/SNI excluded.
Cortex: whole region below L1, relative-depth bands, left-right (affected - other) contrast, thickness.
Hippocampus: reference-free metrics (soma radius, arbor coherence) and reference-dependent ones (pia, lamination, midline) flagged exploratory.
Input: /tmp/ext_regions.pkl and /tmp/ext_m2.pkl (14_extended_regions.py).  Run from neurites/:  uv run python ../analysis-output/regions/15_extended_tests.py"""
import itertools, os, numpy as np, pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions
from neurites.group_stats import bh_adjust

T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
R = pd.concat([pd.read_pickle(f) for f in ("/tmp/ext_regions.pkl", "/tmp/ext_m2.pkl")], ignore_index=True)
EXCL = [s for s in os.environ.get("EXCLUDE_SECTIONS", "").split(",") if s]                  # sensitivity runs: sections to leave out (report 5f); default none
R = R[~R.section.isin(EXCL)]
R["animal"] = R.section.str.split("_").str[0]
R["model"] = R.animal.map(lambda a: T[a]["model"]); R["role"] = R.animal.map(lambda a: T[a]["role"])
NAMES = {408: "M1", 406: "M2", 422: "SSs", 98: "CA1", 97: "CA2", 95: "CA3", 96: "DG"}
R["region"] = R.parcel_id.map(NAMES)
R["near_boundary"] = R.near_boundary.astype(bool)
R["frac_orth"] = np.where(R.orient_dev_deg.notna(), (R.orient_dev_deg < 30).astype(float), np.nan)
R["frac_orth_lam"] = np.where(R.dev_lam.notna(), (R.dev_lam < 30).astype(float), np.nan)
MINN, MID = 20, 50
pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)

def perm(a, b):
    x = np.concatenate([a, b]); n = len(a); obs = abs(a.mean() - b.mean()); c = t = 0
    for comb in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool); m[list(comb)] = True; t += 1; c += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12
    return c / t

def cmp(vals):
    a = vals[vals.role == "case"].v.to_numpy(); b = vals[vals.role == "control"].v.to_numpy()
    if min(len(a), len(b)) < 3: return dict(n_case=len(a), n_ctrl=len(b))
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return dict(n_case=len(a), n_ctrl=len(b), mean_case=a.mean(), mean_ctrl=b.mean(), diff=a.mean() - b.mean(), g=(a.mean() - b.mean()) / sp, p=perm(a, b))

def animal_vals(d, col):
    g = d.dropna(subset=[col]).groupby(["animal", "role"])[col].agg(["mean", "size"]).reset_index(); g = g[g["size"] >= MINN]
    return g.rename(columns={"mean": "v"})

def lr_vals(d, col):
    d = d.dropna(subset=[col, "dx_um"]); d = d[d.dx_um.abs() > MID].assign(side=lambda x: np.where(x.dx_um < 0, "L", "R"))
    g = d.groupby(["animal", "role", "side"])[col].agg(["mean", "size"]).reset_index(); g = g[g["size"] >= MINN]
    w = g.pivot_table(index=["animal", "role"], columns="side", values="mean")
    if not {"L", "R"} <= set(w.columns): return pd.DataFrame(columns=["animal", "role", "v"])
    w = w.dropna().reset_index(); return w.assign(v=w.L - w.R)[["animal", "role", "v"]]

rows = []
def add(model, region, family, band, metric, vals):
    rows.append(dict(model=model, region=region, family=family, band=band, metric=metric, **cmp(vals)))

# ------------------------------------------------------------------ cortex
cx = R[R.region.isin(["M1", "M2", "SSs"]) & R.thick_um.between(1200, 2600) & R.orient_dev_deg.notna() & ~R.near_boundary].copy()
BANDS = {"below L1": (.10, 1.01), "L2/3": (.10, .35), "L4": (.35, .50), "L5": (.50, .75), "L6": (.75, 1.01), "deep L5+L6": (.50, 1.01)}
for model in ["MIA", "SNL", "BTZ"]:
    for reg in ["M1", "M2", "SSs"]:
        d = cx[(cx.model == model) & (cx.region == reg)]
        for band, (lo, hi) in BANDS.items():
            db = d[(d.rel_depth >= lo) & (d.rel_depth < hi)]
            for metric in ("orient_dev_deg", "frac_orth"):
                add(model, reg, "cortex both hemispheres", band, metric, animal_vals(db, metric))
            if band in ("below L1", "deep L5+L6"):
                add(model, reg, "cortex left-right (case-ctrl)", band, "orient_dev_deg", lr_vals(db, "orient_dev_deg"))
# thickness (animal median), no QC
th = R[R.region.isin(["M1", "M2", "SSs"])].groupby(["model", "region", "role", "animal"]).thick_um.median().reset_index()
for (m, reg), g in th.groupby(["model", "region"]):
    if m in ("MIA", "SNL", "BTZ"):
        add(m, reg, "cortical thickness", "all", "thick_um", g.rename(columns={"thick_um": "v"})[["animal", "role", "v"]])

# ------------------------------------------------------------------ hippocampus
R["hip"] = R.region.isin(["CA1", "CA2", "CA3", "DG"])
H = R[R.hip].copy(); H["formation"] = "CA1-3+DG"
print("== hippocampus coverage: share of neurons with orientation (within 2 mm of the pia), by arm and whether a midline was found ==")
H["has_axis"] = H.orient_axis_deg.notna(); H["has_mid"] = H.dx_um.notna()
print(H.groupby(["model", "role"]).agg(neurons=("has_axis", "size"), with_orientation=("has_axis", "mean"), sections_with_midline=("has_mid", "mean")).round(2).to_string())
print(H.groupby("has_mid").agg(neurons=("has_axis", "size"), with_orientation=("has_axis", "mean")).round(2).to_string())
LAMQ = 0.5
for model in ["MIA", "SNL", "BTZ"]:
    for reg in ["CA1", "CA2", "CA3", "DG", "CA1-3+DG"]:
        d = H[(H.model == model) & ((H.region == reg) if reg != "CA1-3+DG" else True)]
        d_sub = d if reg == "CA1-3+DG" else d[~d.near_boundary]
        for metric in ("soma_radius_um", "orient_coherence", "orient_dev_deg", "dev_lam", "dev_mid"):
            dd = d_sub if metric != "dev_lam" else d_sub[d_sub.lam_coh >= LAMQ]
            fam = "hippocampus reference-free" if metric in ("soma_radius_um", "orient_coherence") else "hippocampus reference-dependent (exploratory)"
            add(model, reg, fam, "all", metric, animal_vals(dd, metric))
            if metric != "soma_radius_um" and reg == "CA1-3+DG":
                add(model, reg, fam.replace("hippocampus", "hippocampus left-right (case-ctrl)"), "all", metric, lr_vals(dd, metric))
Z = pd.DataFrame(rows)
Z["p_bh"] = Z.groupby(["model", "family"]).p.transform(lambda s: pd.Series(bh_adjust(s.dropna().to_numpy()), index=s.dropna().index).reindex(s.index))
Z.to_csv(os.environ.get("TEST_OUT", "../analysis-output/regions/extended_regions_tests.csv"), index=False)
print("\n== tests run (with p), raw p < 0.05, smallest raw / BH-adjusted p, per family ==")
print(Z[Z.p.notna()].groupby("family").agg(tests=("p", "size"), raw_lt05=("p", lambda s: (s < .05).sum()), min_p=("p", "min"), min_bh=("p_bh", "min")).round(3).to_string())
print("\n== raw p < 0.10 ==")
print(Z[Z.p < .10][["model", "region", "family", "band", "metric", "n_case", "n_ctrl", "diff", "g", "p", "p_bh"]].round(3).to_string(index=False))
print("\n== M1 and SSs deep layers (L5+L6), both hemispheres: orient_dev_deg ==")
print(Z[(Z.band == "deep L5+L6") & (Z.metric == "orient_dev_deg") & Z.region.isin(["M1", "M2", "SSs"])][["model", "region", "family", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "diff", "g", "p"]].round(3).to_string(index=False))
print("\n== cortical thickness by arm ==")
print(Z[Z.family == "cortical thickness"][["model", "region", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "p"]].round(3).to_string(index=False))

# ------------------------------------------------------------------ validity checks
c = R[R.region.isin(["M1", "M2", "SSs"]) & R.orient_dev_deg.notna() & R.dev_pia_chk.notna()]
e = (c.dev_pia_chk - c.orient_dev_deg).abs()
print(f"\n== frame check: pia deviation recomputed from the work grid vs stored, {len(c)} cortical neurons: median |diff| {e.median():.2f} deg, 90th pct {e.quantile(.9):.2f}, corr {np.corrcoef(c.dev_pia_chk, c.orient_dev_deg)[0, 1]:.3f}")
h = H[H.dev_lam.notna() & (H.lam_coh >= LAMQ)]
print("== hippocampus: mean deviation (deg; random orientation = 45) by subfield: lamination-normal | pia | midline axis ==")
print(h.groupby("region")[["dev_lam", "orient_dev_deg", "dev_mid"]].mean().round(1).join(h.groupby("region").size().rename("n")).to_string())
print("share of hippocampal neurons with a lamination reference (coherence >= %.1f): %.2f" % (LAMQ, (H[H.dev_lam.notna()].lam_coh >= LAMQ).mean()))

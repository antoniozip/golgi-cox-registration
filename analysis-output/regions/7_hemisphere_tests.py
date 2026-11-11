"""Within-animal hemisphere contrast: affected (image-left, contralateral to the right-side injury) vs the other side.

MIA and SNL: injury on the right, affected hemisphere = left.  BTZ is bilateral (null check only).
Assumes image-left = animal-left on every slide (NOT verified; see the sign check in the output).
Run from neurites/:  uv run python ../analysis-output/regions/7_hemisphere_tests.py
"""
import itertools, os, numpy as np, pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions
from neurites.group_stats import bh_adjust

T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
R = pd.read_pickle("/tmp/rel_depth_hemi.pkl")
EXCL = [s for s in os.environ.get("EXCLUDE_SECTIONS", "").split(",") if s]                  # sensitivity runs: sections to leave out (report 5f); default none
R = R[~R.section.isin(EXCL)]
R["animal"] = R.section.str.split("_").str[0]
R["model"] = R.animal.map(lambda a: T[a]["model"]); R["role"] = R.animal.map(lambda a: T[a]["role"])
NAMES = {405: "PL", 413: "ILA", 411: "Cg1", 10: "Cg2", 423: "SSp-hl", 417: "SSp-fl", 420: "SSp-f",
         425: "SSp-bf", 429: "SSp-tr", 418: "SSp-dz", 422: "SSs"}
R["region"] = R.parcel_id.map(NAMES)
MID_UM, MINN = 50, 20
q = R[(R.thick_um >= 1200) & (R.thick_um <= 2600) & R.orient_dev_deg.notna() & ~R.near_boundary.astype(bool)
      & (R.dx_um.abs() > MID_UM)].copy()
q["side"] = np.where(q.dx_um < 0, "L", "R")
print(f"neurons kept {len(q)}; sections without a midline: {R.groupby('section').dx_um.apply(lambda s: s.isna().all()).sum()}")
SSP = ["SSp-bf", "SSp-dz", "SSp-f", "SSp-fl", "SSp-hl", "SSp-tr"]
FAM = {"SSp-hl": ["SSp-hl"], "SSp (all)": SSP, "PL": ["PL"], "ILA": ["ILA"], "ACA": ["Cg1", "Cg2"]}
BANDS = {"all (>=L2/3)": (.10, 1.01), "L2/3": (.10, .35), "L4": (.35, .50), "L5": (.50, .75), "L6": (.75, 1.01),
         "deep L5+L6": (.50, 1.01)}

def perm_two(a, b):
    x = np.concatenate([a, b]); n = len(a); obs = abs(a.mean() - b.mean()); c = t = 0
    for comb in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool); m[list(comb)] = True
        t += 1; c += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12
    return c / t

def signflip(d):
    obs = abs(d.mean()); c = 0
    for s in itertools.product([1, -1], repeat=len(d)):
        c += abs((np.array(s) * d).mean()) >= obs - 1e-12
    return c / 2 ** len(d)

def side_means(d):
    g = d.groupby(["animal", "role", "side"]).orient_dev_deg.agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= MINN]
    w = g.pivot_table(index=["animal", "role"], columns="side", values="mean")
    if not {"L", "R"} <= set(w.columns):
        return pd.DataFrame(columns=["animal", "role", "L", "R", "diff"])
    w = w.dropna().reset_index()
    return w.assign(diff=w.L - w.R)

rows = []
for model in ["MIA", "SNL", "BTZ"]:
    for fam, regs in FAM.items():
        for band, (lo, hi) in BANDS.items():
            d = q[(q.model == model) & q.region.isin(regs) & (q.rel_depth >= lo) & (q.rel_depth < hi)]
            w = side_means(d)
            case, ctrl = w[w.role == "case"], w[w.role == "control"]
            r = dict(model=model, region=fam, band=band, n_case=len(case), n_ctrl=len(ctrl))
            if len(case) >= 4:
                r.update(case_LminusR=case["diff"].mean(), case_pos=(case["diff"] > 0).sum(), p_case_paired=signflip(case["diff"].to_numpy()))
            if len(ctrl) >= 4:
                r.update(ctrl_LminusR=ctrl["diff"].mean(), ctrl_pos=(ctrl["diff"] > 0).sum(), p_ctrl_paired=signflip(ctrl["diff"].to_numpy()))
            if len(case) >= 3 and len(ctrl) >= 3:
                a, b = case["diff"].to_numpy(), ctrl["diff"].to_numpy()
                sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
                r.update(interaction=a.mean() - b.mean(), g=(a.mean() - b.mean()) / sp, p_interaction=perm_two(a, b))
            rows.append(r)
Z = pd.DataFrame(rows)
Z["bh_interaction"] = Z.groupby(["model", "region"]).p_interaction.transform(lambda s: bh_adjust(s.to_numpy()) if s.notna().all() else np.nan)
Z.to_csv(os.environ.get("TEST_OUT", "../analysis-output/regions/hemisphere_tests.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
c = ["model", "region", "band", "n_case", "n_ctrl", "case_LminusR", "case_pos", "p_case_paired", "ctrl_LminusR", "ctrl_pos", "p_ctrl_paired", "interaction", "g", "p_interaction"]
print(Z[Z.region == "SSp-hl"][c].round(3).to_string(index=False))
print("\nSmallest interaction p per model/region:")
print(Z.groupby(["model", "region"]).p_interaction.min().round(3).unstack().to_string())
print("\nControl-animal L-R (orientation/asymmetry check), all >=L2/3:")
print(Z[Z.band == "all (>=L2/3)"][["model", "region", "n_ctrl", "ctrl_LminusR", "ctrl_pos", "p_ctrl_paired"]].round(3).to_string(index=False))

"""Anterior-posterior (AP) level: do the arms differ in AP, and does it move the case-vs-control results?
AP of a section = ap_mm of its registration report (v4/reports/<section>_report.json: slide prior + 0.1 mm per section, partly read visually, +-0.3-0.5 mm).
 (A) balance: per model and region family, the animal means of AP (neuron-weighted) in the case and control arms, difference, exact permutation p.
 (B) adjustment: the case-vs-control tests of script 5 (animal mean of the arbor deviation per band) and the left-minus-right interaction tests of script 7,
     with each animal's value adjusted to the grand mean AP of its test cell:  v_adj = v - b * (AP_animal - AP_grand).  b = within-animal slope of the section
     means on AP (animal fixed effects, weights = neurons, sections with >= 10 neurons, >= 6 sections and AP spread >= 0.5 mm, pooled over models and arms,
     otherwise b = 0).  The unadjusted columns reproduce the committed p values of scripts 5 and 7 (checked at the end).
Needs /tmp/rel_depth.pkl (script 4) and /tmp/rel_depth_hemi.pkl (script 6).
Run from neurites/:  uv run python ../analysis-output/regions/27_ap_adjust.py | tee ../analysis-output/regions/ap_adjust.txt     (writes ap_adjusted_tests.csv)"""
import itertools, json
from pathlib import Path
import numpy as np, pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions

T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
NAMES = {405: "PL", 413: "ILA", 411: "Cg1", 10: "Cg2", 423: "SSp-hl", 417: "SSp-fl", 420: "SSp-f", 425: "SSp-bf", 429: "SSp-tr", 418: "SSp-dz", 422: "SSs"}
SSP = ["SSp-bf", "SSp-dz", "SSp-f", "SSp-fl", "SSp-hl", "SSp-tr"]
FAM = {"SSp-hl": ["SSp-hl"], "SSp (all)": SSP, "PL": ["PL"], "ILA": ["ILA"], "ACA": ["Cg1", "Cg2"]}
BANDS = {"L2/3": (.10, .35), "L4": (.35, .50), "L5": (.50, .75), "L6": (.75, 1.01), "deep L5+L6": (.50, 1.01), "all (>=L2/3)": (.10, 1.01)}
MINN, MINN_SEC, MID_UM, MIN_SECTIONS, MIN_SPREAD = 20, 10, 50, 6, 0.5
OUT = Path(__file__).parent


def load(path: str) -> pd.DataFrame:
    R = pd.read_pickle(path); R["animal"] = R.section.str.split("_").str[0]; R = R[R.animal.isin(T)]
    R["model"] = R.animal.map(lambda a: T[a]["model"]); R["role"] = R.animal.map(lambda a: T[a]["role"]); R = R[R.model.isin(["MIA", "SNL", "BTZ"])]
    R["region"] = R.parcel_id.map(NAMES)
    R = R[(R.thick_um >= 1200) & (R.thick_um <= 2600) & R.orient_dev_deg.notna() & ~R.near_boundary.astype(bool)].copy()
    ap = {s: json.load(open(REPO_ROOT / "v4" / "reports" / f"{s}_report.json"))["ap_mm"] for s in R.section.unique()}
    R["ap"] = R.section.map(ap)
    return R


def perm_two(a, b):
    x = np.concatenate([a, b]); n = len(a); obs = abs(a.mean() - b.mean()); c = t = 0
    for comb in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool); m[list(comb)] = True
        t += 1; c += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12
    return c / t


def fe_slope(sec: pd.DataFrame) -> float:
    """Within-animal slope of the section value on AP (columns animal, v, ap, w); 0 if too little data."""
    sec = sec[sec.groupby("animal").v.transform("size") >= 2]
    if len(sec) < MIN_SECTIONS:
        return 0.0
    ad = sec.ap - sec.groupby("animal").ap.transform("mean"); vd = sec.v - sec.groupby("animal").v.transform("mean")
    if ad.max() - ad.min() < MIN_SPREAD:
        return 0.0
    return float((sec.w * ad * vd).sum() / (sec.w * ad ** 2).sum())


def adjust(animal: pd.DataFrame, b: float) -> np.ndarray:
    return (animal.v - b * (animal.ap - animal.ap.mean())).to_numpy()


def cell_case_control(d: pd.DataFrame):
    """Animal means (>= MINN neurons) of the arbor deviation; returns the animal table or None."""
    g = d.groupby(["animal", "role"]).agg(v=("orient_dev_deg", "mean"), n=("orient_dev_deg", "size"), ap=("ap", "mean")).reset_index()
    return g[g.n >= MINN]


def cell_lr(d: pd.DataFrame):
    g = d.groupby(["animal", "role", "side"]).agg(v=("orient_dev_deg", "mean"), n=("orient_dev_deg", "size"), ap=("ap", "mean")).reset_index(); g = g[g.n >= MINN]
    w = g.pivot_table(index=["animal", "role"], columns="side", values=["v", "ap"])
    if not {"L", "R"} <= set(g.side):
        return None
    w = w.dropna().reset_index(); w.columns = ["animal", "role", "ap_L", "ap_R", "v_L", "v_R"]
    return pd.DataFrame(dict(animal=w.animal, role=w.role, v=w.v_L - w.v_R, ap=(w.ap_L + w.ap_R) / 2))


def slope_case_control(d: pd.DataFrame) -> float:
    s = d.groupby(["animal", "section"]).agg(v=("orient_dev_deg", "mean"), w=("orient_dev_deg", "size"), ap=("ap", "first")).reset_index()
    return fe_slope(s[s.w >= MINN_SEC])


def slope_lr(d: pd.DataFrame) -> float:
    s = d.groupby(["animal", "section", "side"]).agg(v=("orient_dev_deg", "mean"), w=("orient_dev_deg", "size"), ap=("ap", "first")).reset_index(); s = s[s.w >= MINN_SEC]
    w = s.pivot_table(index=["animal", "section"], columns="side", values=["v", "w", "ap"]).dropna()
    if w.empty:
        return 0.0
    return fe_slope(pd.DataFrame(dict(animal=w.index.get_level_values(0), v=(w[("v", "L")] - w[("v", "R")]).to_numpy(), w=np.minimum(w[("w", "L")], w[("w", "R")]).to_numpy(), ap=w[("ap", "L")].to_numpy())))


def test(animal: pd.DataFrame, b: float) -> dict:
    case, ctrl = animal[animal.role == "case"], animal[animal.role == "control"]
    out = dict(n_case=len(case), n_ctrl=len(ctrl), b_ap=b)
    if min(len(case), len(ctrl)) < 3:
        return out
    a, c = case.v.to_numpy(), ctrl.v.to_numpy(); adj = adjust(animal, b); ia = (animal.role == "case").to_numpy()
    out.update(dAP=case.ap.mean() - ctrl.ap.mean(), diff=a.mean() - c.mean(), p=perm_two(a, c), diff_adj=adj[ia].mean() - adj[~ia].mean(), p_adj=perm_two(adj[ia], adj[~ia]))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
    rows, bal = [], []
    for kind, path in (("case_vs_control", "/tmp/rel_depth.pkl"), ("LminusR_interaction", "/tmp/rel_depth_hemi.pkl")):
        R = load(path)
        if kind == "LminusR_interaction":
            R = R[R.dx_um.abs() > MID_UM].copy(); R["side"] = np.where(R.dx_um < 0, "L", "R")
        for fam, regs in FAM.items():
            for band, (lo, hi) in BANDS.items():
                d = R[R.region.isin(regs) & (R.rel_depth >= lo) & (R.rel_depth < hi)]
                b = slope_case_control(d) if kind == "case_vs_control" else slope_lr(d)
                for model in ["MIA", "SNL", "BTZ"]:
                    dm = d[d.model == model]
                    animal = cell_case_control(dm) if kind == "case_vs_control" else cell_lr(dm)
                    if animal is None or animal.empty:
                        continue
                    if kind == "case_vs_control" and band == "all (>=L2/3)":                      # (A) balance, once per family and model
                        case, ctrl = animal[animal.role == "case"], animal[animal.role == "control"]
                        if min(len(case), len(ctrl)) >= 3:
                            bal.append(dict(model=model, region=fam, n_case=len(case), n_ctrl=len(ctrl), ap_case=case.ap.mean(), ap_ctrl=ctrl.ap.mean(), sd_case=case.ap.std(), sd_ctrl=ctrl.ap.std(),
                                            dAP=case.ap.mean() - ctrl.ap.mean(), p_ap=perm_two(case.ap.to_numpy(), ctrl.ap.to_numpy())))
                    rows.append(dict(kind=kind, model=model, region=fam, band=band, **test(animal, b)))
    Z = pd.DataFrame(rows); B = pd.DataFrame(bal)
    Z.to_csv(OUT / "ap_adjusted_tests.csv", index=False)
    print("(A) AP balance between arms (animal means of the neuron-weighted AP, mm; + = more anterior):")
    print(B.round(2).to_string(index=False))
    print(f"\nanimal-mean AP differs between arms at p < 0.05 in {(B.p_ap < .05).sum()} of {len(B)} model x family cells; |dAP| > 0.5 mm in {(B.dAP.abs() > .5).sum()}")
    T2 = Z[Z.p.notna()].copy(); T2["dp"] = T2.p_adj - T2.p
    print(f"\n(B) {len(T2)} tests with both arms >= 3 animals. unadjusted p < 0.05: {(T2.p < .05).sum()}, adjusted p < 0.05: {(T2.p_adj < .05).sum()}; "
          f"rows crossing 0.05: {((T2.p < .05) != (T2.p_adj < .05)).sum()}; median |dp| {T2.dp.abs().median():.3f}; max |dp| {T2.dp.abs().max():.3f}; "
          f"median |d effect| {(T2.diff_adj - T2['diff']).abs().median():.2f} deg, max {(T2.diff_adj - T2['diff']).abs().max():.2f} deg; slopes b used (|b| > 0): {(T2.b_ap.abs() > 0).sum()} of {len(T2)}")
    print("\nslope b (deg per mm AP, within animal) per kind, family and band:"); print(T2.groupby(["kind", "region", "band"]).b_ap.first().unstack().round(2).to_string())
    print("\nlargest changes of the p value:"); print(T2.reindex(T2.dp.abs().sort_values(ascending=False).index).head(12)[["kind", "model", "region", "band", "n_case", "n_ctrl", "dAP", "diff", "diff_adj", "p", "p_adj"]].round(3).to_string(index=False))
    print("\nprimary endpoint (SSp-hl, deep L5+L6, left minus right, case - control):")
    print(T2[(T2.kind == "LminusR_interaction") & (T2.region == "SSp-hl") & (T2.band == "deep L5+L6")][["model", "n_case", "n_ctrl", "dAP", "b_ap", "diff", "p", "diff_adj", "p_adj"]].round(3).to_string(index=False))
    print("\nrows with unadjusted or adjusted p < 0.05:"); print(T2[(T2.p < .05) | (T2.p_adj < .05)][["kind", "model", "region", "band", "n_case", "n_ctrl", "dAP", "b_ap", "diff", "diff_adj", "p", "p_adj"]].round(3).to_string(index=False))
    # reproduction of the committed tables (unadjusted p)
    L5 = pd.read_csv(OUT / "layer_tests.csv"); L5 = L5[(L5.kind == "layer") & (L5.metric == "orient_dev_deg")].set_index(["model", "region", "band"])
    L5.index = L5.index.set_levels(L5.index.levels[1].str.replace("ACA (Cg1+Cg2)", "ACA", regex=False), level=1)
    H7 = pd.read_csv(OUT / "hemisphere_tests.csv").set_index(["model", "region", "band"])
    a = Z[(Z.kind == "case_vs_control") & Z.p.notna()].set_index(["model", "region", "band"]); a = a[a.index.isin(L5.index)]
    c = Z[(Z.kind == "LminusR_interaction") & Z.p.notna()].set_index(["model", "region", "band"])
    print(f"\nreproduction: script 5 rows {len(a)}, max |p - committed| = {(a.p - L5.loc[a.index, 'p']).abs().max():.2e}; script 7 rows {len(c)}, max |p - committed| = {(c.p - H7.loc[c.index, 'p_interaction']).abs().max():.2e}")

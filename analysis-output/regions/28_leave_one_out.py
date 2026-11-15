"""Leave-one-animal-out for the nominally significant (raw p < 0.05) arbor-deviation results of scripts 5 and 7.
Rows: layer_tests.csv (metric orient_dev_deg, case vs control per relative-depth band or decile) and hemisphere_tests.csv (left minus right, case - control interaction),
each recomputed from the cached tables with the functions of 27_ap_adjust.py (same filters, same exact permutation test; the full-data p is checked against the
committed value).  For each row every animal in turn is dropped (the test needs >= 3 animals per arm): range of the effect and of p, number of drops that keep
p < 0.05, number that flip the sign, and the animal whose removal moves the effect most.  Also the MIA SSp-hl L5+L6 row of script 9 and the absolute-depth rows of script 3.  Not covered: metric frac_orthogonal, the hippocampal and extended tests.
Needs /tmp/rel_depth.pkl and /tmp/rel_depth_hemi.pkl.   Run from neurites/:  uv run python ../analysis-output/regions/28_leave_one_out.py | tee ../analysis-output/regions/leave_one_out.txt
Writes leave_one_out.csv next to this script."""
import importlib.util
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("ap", HERE / "27_ap_adjust.py"); ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)
BANDS = {"L1": (0, .10), "L2/3": (.10, .35), "L4": (.35, .50), "L5": (.50, .75), "L6": (.75, 1.0001), "deep L5+L6": (.50, 1.01), "all (>=L2/3)": (.10, 1.01),
         **{f"d{i}": (i / 10, (i + 1) / 10 + (1e-4 if i == 9 else 0)) for i in range(10)}}
FAMNAME = {"ACA (Cg1+Cg2)": "ACA"}


def effect_p(animal: pd.DataFrame):
    case, ctrl = animal[animal.role == "case"], animal[animal.role == "control"]
    if min(len(case), len(ctrl)) < 3:
        return np.nan, np.nan
    return case.v.mean() - ctrl.v.mean(), ap.perm_two(case.v.to_numpy(), ctrl.v.to_numpy())


def one_row(animal: pd.DataFrame) -> dict:
    eff, p = effect_p(animal)
    drops = []
    for _, r in animal.iterrows():
        e, q = effect_p(animal[animal.animal != r.animal]); drops.append((r.animal, r.role, e, q))
    D = pd.DataFrame(drops, columns=["animal", "role", "eff", "p"]).dropna()
    infl = D.iloc[(D.eff - eff).abs().argmax()] if len(D) else None
    return dict(n_case=int((animal.role == "case").sum()), n_ctrl=int((animal.role == "control").sum()), effect=eff, p=p, n_drops=len(D), eff_min=D.eff.min(), eff_max=D.eff.max(),
                p_min=D.p.min(), p_max=D.p.max(), drops_p_lt05=int((D.p < .05).sum()), sign_flips=int((np.sign(D.eff) != np.sign(eff)).sum()),
                most_influential=f"{infl.animal} ({infl.role}) -> {infl.eff:.2f}, p {infl.p:.3f}" if infl is not None else "")


if __name__ == "__main__":
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 60)
    L5 = pd.read_csv(HERE / "layer_tests.csv"); L5 = L5[(L5.metric == "orient_dev_deg") & (L5.p < .05)]
    H7 = pd.read_csv(HERE / "hemisphere_tests.csv"); H7 = H7[H7.p_interaction < .05]
    R5, R7 = ap.load("/tmp/rel_depth.pkl"), ap.load("/tmp/rel_depth_hemi.pkl")
    R7 = R7[R7.dx_um.abs() > ap.MID_UM].copy(); R7["side"] = np.where(R7.dx_um < 0, "L", "R")
    rows = []
    for _, f in L5.iterrows():
        fam = FAMNAME.get(f.region, f.region); lo, hi = BANDS[f.band]
        d = R5[(R5.model == f.model) & R5.region.isin(ap.FAM[fam]) & (R5.rel_depth >= lo) & (R5.rel_depth < hi)]
        rows.append(dict(kind="case_vs_control (script 5)", model=f.model, region=fam, band=f.band, committed_p=f.p, **one_row(ap.cell_case_control(d))))
    for _, f in H7.iterrows():
        lo, hi = BANDS[f.band]
        d = R7[(R7.model == f.model) & R7.region.isin(ap.FAM[f.region]) & (R7.rel_depth >= lo) & (R7.rel_depth < hi)]
        rows.append(dict(kind="L-R interaction (script 7)", model=f.model, region=f.region, band=f.band, committed_p=f.p_interaction, **one_row(ap.cell_lr(d))))
    # script 9: MIA SSp-hl L5+L6, both hemispheres pooled (the report's tentative deep-layer pattern; the band does not exist in script 5)
    MS = pd.read_csv(HERE / "mia_sensitivity.csv"); cp = MS[(MS.scenario == "as assigned") & (MS.test == "B SSp-hl L5+L6 (both hemispheres)")].p.iloc[0]
    d = R5[(R5.model == "MIA") & (R5.region == "SSp-hl") & (R5.rel_depth >= .5) & (R5.rel_depth < 1.01)]
    rows.append(dict(kind="case_vs_control (script 9)", model="MIA", region="SSp-hl", band="L5+L6", committed_p=cp, **one_row(ap.cell_case_control(d))))
    # script 3: absolute-depth bands (other table, no thickness filter, >= 30 neurons per animal)
    RT = pd.read_csv(HERE / "region_tests.csv"); RT = RT[(RT.family == "depth") & (RT.metric == "orient_dev_deg") & (RT.p < .05)]
    N3 = pd.read_pickle("/tmp/target_neurons2.pkl"); N3 = N3[N3.orient_dev_deg.notna() & ~N3.near_boundary.astype(bool) & (N3.depth_um <= 2000)]
    G3 = {"SSp (all)": ap.SSP, "SSp-hl": ["SSp-hl"], "PL": ["PL"], "ILA": ["ILA"], "ACA (Cg1+Cg2)": ["Cg1", "Cg2"]}
    for _, f in RT.iterrows():
        lo = int(f.band.split("-")[0]); d = N3[(N3.model == f.model) & N3.region.isin(G3[f.region]) & (N3.depth_um >= lo) & (N3.depth_um < lo + 250)]
        g = d.groupby(["animal", "role"]).orient_dev_deg.agg(v="mean", n="size").reset_index(); g = g[g.n >= 30]
        rows.append(dict(kind="case_vs_control (script 3)", model=f.model, region=f.region, band=f.band + " um", committed_p=f.p, **one_row(g)))
    Z = pd.DataFrame(rows); Z.to_csv(HERE / "leave_one_out.csv", index=False)
    print(f"{len(Z)} nominally significant rows (script 5: {len(L5)}, script 7: {len(H7)}, plus script 9 and script 3); full-data p vs committed: max |diff| = {(Z.p - Z.committed_p).abs().max():.1e}\n")
    c = ["kind", "model", "region", "band", "n_case", "n_ctrl", "effect", "p", "eff_min", "eff_max", "p_min", "p_max", "drops_p_lt05", "n_drops", "sign_flips", "most_influential"]
    print(Z[c].round(3).to_string(index=False))
    print(f"\nrows keeping p < 0.05 after every single drop: {(Z.drops_p_lt05 == Z.n_drops).sum()} of {len(Z)}; rows where some drop flips the sign: {(Z.sign_flips > 0).sum()}; "
          f"median fraction of drops that keep p < 0.05: {(Z.drops_p_lt05 / Z.n_drops).median():.2f}")

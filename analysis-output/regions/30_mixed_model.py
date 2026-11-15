"""Mixed models with a random effect for section: neuron-level arbor deviation, same cells and filters as scripts 5 and 7 (via 27_ap_adjust.load).
 case vs control (script 5 cells):  v ~ case + (1 | animal) + (1 | section within animal).   Effect = case - control.
 left-minus-right interaction (script 7 cells):  v ~ case * right + (1 | animal) + (1 | section within animal) + (1 | animal x side).   Effect = case:right interaction
   reported as (L - R) case - control = - the case:right coefficient.
Animals are included as in scripts 5 and 7 (>= MINN neurons in the cell; both sides for L-R); cells need >= 3 animals per arm.
Inference: Wald t on the fixed effect with df = n_animals - 2 (the number of independent units; a normal reference is too liberal with 5-7 animals per arm).
Reported next to the exact animal-mean permutation p of scripts 5/7 (same cell).  Also the variance shares (animal, section, neuron) per cell.
Run from neurites/ (needs statsmodels):  uv run --with statsmodels python ../analysis-output/regions/30_mixed_model.py | tee ../analysis-output/regions/mixed_model.txt
Writes mixed_model.csv.  Needs /tmp/rel_depth.pkl and /tmp/rel_depth_hemi.pkl."""
import importlib.util, warnings
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("ap", HERE / "27_ap_adjust.py"); ap = importlib.util.module_from_spec(spec); spec.loader.exec_module(ap)
warnings.simplefilter("ignore")


def fit(d: pd.DataFrame, formula: str, vc: dict, term: str) -> dict:
    d = d.assign(g=d.animal)
    best = None
    for meth in (["bfgs"], ["powell"], ["lbfgs"]):          # lbfgs alone lands on poor local optima (variance components blown up); keep the best REML likelihood
        try:
            m = smf.mixedlm(formula, d, groups="g", re_formula="1", vc_formula=vc).fit(reml=True, method=meth, maxiter=500)
        except Exception:                                    # singular / non-convergent
            continue
        if best is None or m.llf > best.llf + 1e-6:
            best = m
    if best is None:
        return dict(ok=False, err="all optimizers failed")
    m = best
    nA = d.animal.nunique(); b, se = float(m.params[term]), float(m.bse[term]); t = b / se if se > 0 else np.nan
    vcs = dict(zip(m.model.exog_vc.names, np.asarray(m.vcomp).tolist()))
    va, vs, ve = float(np.asarray(m.cov_re).reshape(-1)[0]), float(vcs.get("section", 0)), float(m.scale)
    tot = va + vs + ve + float(vcs.get("animal_side", 0))
    return dict(ok=True, converged=bool(m.converged), coef=b, se=se, t=t, p=float(2 * stats.t.sf(abs(t), nA - 2)) if np.isfinite(t) else np.nan, p_wald_z=float(m.pvalues[term]),
                share_animal=va / tot, share_section=vs / tot, share_resid=ve / tot, n_neurons=len(d), n_sections=d.section.nunique())


def main() -> None:
    pd.set_option("display.width", 230); pd.set_option("display.max_columns", 30)
    rows = []
    for kind, path in (("case_vs_control", "/tmp/rel_depth.pkl"), ("LminusR_interaction", "/tmp/rel_depth_hemi.pkl")):
        R = ap.load(path)
        if kind == "LminusR_interaction":
            R = R[R.dx_um.abs() > ap.MID_UM].copy(); R["side"] = np.where(R.dx_um < 0, "L", "R")
        R = R.assign(v=R.orient_dev_deg, case=(R.role == "case").astype(int))
        for fam, regs in ap.FAM.items():
            for band, (lo, hi) in ap.BANDS.items():
                d = R[R.region.isin(regs) & (R.rel_depth >= lo) & (R.rel_depth < hi)]
                for model in ["MIA", "SNL", "BTZ"]:
                    dm = d[d.model == model]
                    animal = ap.cell_case_control(dm) if kind == "case_vs_control" else ap.cell_lr(dm)
                    if animal is None or animal.empty or min((animal.role == "case").sum(), (animal.role == "control").sum()) < 3:
                        continue
                    keep = set(animal.animal); dm = dm[dm.animal.isin(keep)].copy()
                    perm = ap.test(animal, 0.0)
                    if kind == "case_vs_control":
                        f = fit(dm, "v ~ case", {"section": "0 + C(section)"}, "case"); eff_perm = perm.get("diff")
                    else:
                        dm["right"] = (dm.side == "R").astype(int); dm["animal_side"] = dm.animal + dm.side
                        f = fit(dm, "v ~ case * right", {"section": "0 + C(section)", "animal_side": "0 + C(animal_side)"}, "case:right")
                        if f["ok"]:
                            f["coef"] = -f["coef"]; f["t"] = -f["t"]
                        eff_perm = perm.get("diff")
                    rows.append(dict(kind=kind, model=model, region=fam, band=band, n_case=perm["n_case"], n_ctrl=perm["n_ctrl"], effect_perm=eff_perm, p_perm=perm.get("p"), **f))
    Z = pd.DataFrame(rows); Z.to_csv(HERE / "mixed_model.csv", index=False)
    O = Z[Z.ok == True].copy()                                                                                        # noqa: E712
    print(f"{len(Z)} cells, {len(O)} fitted, {int((O.converged == False).sum())} not converged\n")                   # noqa: E712
    print("variance shares (median over cells): animal %.2f, section %.2f, neuron %.2f" % (O.share_animal.median(), O.share_section.median(), O.share_resid.median()))
    print("  hippocampus-free cortex cells; by kind:"); print(O.groupby("kind")[["share_animal", "share_section", "share_resid"]].median().round(3).to_string())
    print(f"\nmixed p < 0.05 (df = animals - 2): {(O.p < .05).sum()}; with a normal reference: {(O.p_wald_z < .05).sum()}; permutation on animal means: {(O.p_perm < .05).sum()}")
    print(f"both mixed and permutation p < 0.05: {((O.p < .05) & (O.p_perm < .05)).sum()}; sign of effect agrees (mixed vs animal mean): {(np.sign(O.coef) == np.sign(O.effect_perm)).mean():.2f}; "
          f"median |mixed - animal-mean effect| = {(O.coef - O.effect_perm).abs().median():.2f} deg")
    O["bh"] = np.nan
    for _, g in O.groupby(["kind", "model", "region"]):
        p = g.p.to_numpy(); o = np.argsort(p); r = np.empty(len(p)); q = p[o] * len(p) / np.arange(1, len(p) + 1); q = np.minimum.accumulate(q[::-1])[::-1]; r[o] = np.minimum(q, 1); O.loc[g.index, "bh"] = r
    print(f"BH < 0.05 within kind x model x family (mixed p): {(O.bh < .05).sum()}\n")
    c = ["kind", "model", "region", "band", "n_case", "n_ctrl", "n_neurons", "n_sections", "effect_perm", "coef", "se", "p_perm", "p", "p_wald_z", "bh", "share_animal", "share_section"]
    print("rows with mixed or permutation p < 0.05:"); print(O[(O.p < .05) | (O.p_perm < .05)][c].round(3).to_string(index=False))
    print("\nprimary endpoint (SSp-hl, deep L5+L6, left minus right, case - control):")
    print(O[(O.kind == "LminusR_interaction") & (O.region == "SSp-hl") & (O.band == "deep L5+L6")][c].round(3).to_string(index=False))
    print("\nlargest disagreements in p (mixed minus permutation):")
    O["dp"] = O.p - O.p_perm; print(O.reindex(O.dp.abs().sort_values(ascending=False).index).head(8)[c + ["dp"]].round(3).to_string(index=False))
    print(f"\nnot fitted: {len(Z) - len(O)}", Z[Z.ok != True].err.value_counts().to_dict() if (Z.ok != True).any() else "")      # noqa: E712


if __name__ == "__main__":
    main()

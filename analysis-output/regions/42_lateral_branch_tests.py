"""Case vs control on the lateral-branch metrics of script 41.

Animal = unit (>= 20 neurons per animal and cell), exact two-sided permutation (neurites.permtest), bootstrap
95 % CI, BH within model x family (neurites.group_stats.bh_adjust); MIA, SNL, BTZ only. Left - right is always
tested as case - control of (L - R) (side L if dx_um < 0; |dx_um| > 50).
Bands: below L1 (relative depth 0.10-1.01) and deep L5+L6 (0.50-1.01). Families per model; primary, secondary and
exploratory are pre-specified (plan/2026-12-15-lateral-branch-analysis-design.md); small arbors (added after the pilot
showed merged labels) and whole arbor (added after the first results) are post hoc:
  primary      SSp-hl, lateral share of length and theta of the smaller arbors, both hemispheres and left - right
  secondary    SSp-hl, number of branches, number of lateral branches and lateral length; traced neurons only
               (L_total > 0: a neuron without a skeleton is a failed trace, not a neuron with zero branches)
  small arbors SSp-hl, the primary readouts on neurons with < 600 um of skeleton (labels of several cells merge above that)
  whole arbor  SSp-hl, theta of all branches together; traced neurons only
  exploratory  the other regions, primary readouts
Reads lateral_branches.csv (script 41). Run from neurites/:
    uv run python ../analysis-output/regions/42_lateral_branch_tests.py [--csv lateral_branches.csv]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from neurites.group_stats import bh_adjust
from neurites.permtest import compare_arms_exact

HERE = Path(__file__).resolve().parent
NAMES = {405: "PL", 413: "ILA", 411: "Cg1", 10: "Cg2", 423: "SSp-hl", 417: "SSp-fl", 420: "SSp-f", 425: "SSp-bf",
         429: "SSp-tr", 418: "SSp-dz", 422: "SSs"}
PRIMARY_REGION = "SSp-hl"
MODELS = ["MIA", "SNL", "BTZ"]
BANDS = {"below L1": (0.10, 1.01), "deep L5+L6": (0.50, 1.01)}
MINN, MID, SMALL_UM = 20, 50, 600.0
PRIMARY_METRICS = ["f_lateral", "theta_smaller"]
WHOLE_METRICS = ["theta_all"]
TRACED_ONLY = {"secondary", "whole arbor"}
STATS = ["mean_case", "mean_ctrl", "diff", "ci_lo", "ci_hi", "g", "p"]
SECONDARY_METRICS = ["n_branches", "n_lateral", "L_lateral"]


def animal_means(d: pd.DataFrame, col: str, min_n: int = MINN) -> pd.DataFrame:
    g = d.dropna(subset=[col]).groupby(["animal", "role"])[col].agg(["mean", "size"]).reset_index()
    return g[g["size"] >= min_n].rename(columns={"mean": "v"})[["animal", "role", "v"]]


def lr_values(d: pd.DataFrame, col: str, min_n: int = MINN, mid: float = MID) -> pd.DataFrame:
    """Left minus right animal mean (neurons farther than `mid` um from the midline, >= min_n per side)."""
    d = d.dropna(subset=[col, "dx_um"])
    d = d[d.dx_um.abs() > mid].assign(side=lambda x: np.where(x.dx_um < 0, "L", "R"))
    g = d.groupby(["animal", "role", "side"])[col].agg(["mean", "size"]).reset_index()
    g = g[g["size"] >= min_n].set_index(["animal", "role", "side"])["mean"]
    w = pd.merge(*(g[g.index.get_level_values("side") == s].rename(s).reset_index(["animal", "role"]) for s in "LR"),
                 on=["animal", "role"])                  # animals with both sides; empty when there are none
    return w.assign(v=w.L - w.R)[["animal", "role", "v"]]


def _compare(v: pd.DataFrame) -> dict:
    return compare_arms_exact(v[v.role == "case"].v.to_numpy(), v[v.role == "control"].v.to_numpy())


def run(R: pd.DataFrame, keep_untraced: bool = False) -> pd.DataFrame:
    """All families; keep_untraced counts neurons without a skeleton as 0 branches and 0 um in the secondary family."""
    R = R[R.model.isin(MODELS)].copy()
    R["region"] = R.parcel_id.map(NAMES)
    jobs = [("primary", [PRIMARY_REGION], PRIMARY_METRICS, None),
            ("secondary", [PRIMARY_REGION], SECONDARY_METRICS, None),
            ("small arbors", [PRIMARY_REGION], PRIMARY_METRICS, SMALL_UM),
            ("whole arbor", [PRIMARY_REGION], WHOLE_METRICS, None),
            ("exploratory", [r for r in R.region.dropna().unique() if r != PRIMARY_REGION], PRIMARY_METRICS, None)]
    rows = []
    for family, regions, metrics, max_len in jobs:
        for model in MODELS:
            for region in regions:
                d = R[(R.model == model) & (R.region == region)]
                if max_len is not None:
                    d = d[d.L_total < max_len]
                if family in TRACED_ONLY and not (keep_untraced and family == "secondary"):
                    d = d[d.L_total > 0]
                for band, (lo, hi) in BANDS.items():
                    db = d[(d.rel_depth >= lo) & (d.rel_depth < hi)]
                    for metric in metrics:
                        for mode, fn in (("both hemispheres", animal_means), ("left - right", lr_values)):
                            rows.append({"family": family, "model": model, "region": region, "band": band,
                                         "metric": metric, "mode": mode, **_compare(fn(db, metric))})
    Z = pd.DataFrame(rows)
    Z = Z.assign(**{c: np.nan for c in STATS if c not in Z})      # absent when no cell was testable
    Z["p_bh"] = np.nan
    for idx in Z.groupby(["model", "family"]).groups.values():
        ok = Z.loc[idx, "p"].notna()
        if ok.any():
            Z.loc[ok[ok].index, "p_bh"] = bh_adjust(Z.loc[ok[ok].index, "p"].to_numpy())
    return Z


def group_values(R: pd.DataFrame) -> pd.DataFrame:
    """Mean and SD over animals of each readout (both hemispheres, traced neurons), per model, band and arm."""
    d = R[(R.parcel_id == 423) & (R.L_total > 0) & R.model.isin(MODELS)]
    rows = []
    for model in MODELS:
        for band, (lo, hi) in BANDS.items():
            db = d[(d.model == model) & (d.rel_depth >= lo) & (d.rel_depth < hi)]
            for role in ("control", "case"):
                row = {"model": model, "band": band, "role": role}
                for c in ("theta_smaller", "n_branches", "n_lateral", "L_lateral", "f_lateral", "theta_all"):
                    v = animal_means(db[db.role == role], c).v
                    row |= {"animals": len(v), c: v.mean(), f"{c}_sd": v.std(ddof=1)}
                rows.append(row)
    return pd.DataFrame(rows)


def summary(Z: pd.DataFrame, R: pd.DataFrame) -> str:
    cols = ["model", "region", "band", "metric", "mode", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "diff", "ci_lo",
            "ci_hi", "g", "p", "p_bh"]
    t = Z[Z.p.notna()]
    fam = t.groupby("family").agg(tests=("p", "size"), raw_lt05=("p", lambda s: int((s < .05).sum())),
                                  min_p=("p", "min"), min_bh=("p_bh", "min")).round(3)
    untestable = Z[Z.p.isna()].groupby("family").size().rename("untestable")
    out = ["== families (tests run, raw p < 0.05, smallest raw and BH p; expected raw hits by chance = 5 %) ==",
           fam.join(untestable).fillna(0).to_string(), ""]
    for fm in Z.family.unique():
        q = t[t.family == fm]
        out += [f"== {fm}: tests with raw p < 0.10 ==", q[q.p < .10][cols].round(3).to_string(index=False), ""]
    prim = Z[(Z.family == "primary")][cols]
    out += ["== primary family, all tests ==", prim.round(3).to_string(index=False), ""]
    d = R[(R.parcel_id == 423) & R.f_lateral.notna()]
    share = {(m, r): animal_means(g, "f_lateral").v.mean() for (m, r), g in d.groupby(["model", "role"])}
    out += ["== lateral share of length (random directions: 0.44), SSp-hl, mean of animal means ==",
            pd.Series(share).round(3).to_string()]
    out += ["", "== SSp-hl readouts, mean and SD of animal means, both hemispheres, traced neurons ==",
            group_values(R).round(3).to_string(index=False)]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(HERE / "lateral_branches.csv"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    R = pd.read_csv(a.csv)
    Z = run(R)
    Z.to_csv(HERE / f"lateral_branch_tests{a.tag}.csv", index=False)
    text = summary(Z, R)
    (HERE / f"lateral_branch_tests{a.tag}.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

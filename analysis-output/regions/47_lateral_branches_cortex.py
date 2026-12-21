"""Lateral-branch metrics and case-vs-control tests in every isocortical area except SSp-hl.

Plan: plan/2026-12-16-lateral-branches-other-cortex-plan.md. Extraction as in script 41 (spur 8 um, radius 100 um) on at
most 600 neurons per animal and area (relative depth >= 0.10, seed 0); tests as in script 42, BH within model x family
over all areas: main (lateral share, smaller-arbor angle), further (lateral branches, lateral length, whole-arbor angle;
traced neurons only).
Needs /tmp/rel_depth_hemi.pkl (script 6) and, for the areas script 6 leaves out, lateral_branches_cache/
rel_depth_cortex_other.pkl:
    OMP_NUM_THREADS=1 HEMI_POOL=14 HEMI_IDS=400,401,402,403,404,406,407,408,409,410,414,416,424,427,430 \
        HEMI_OUT=../analysis-output/regions/lateral_branches_cache/rel_depth_cortex_other.pkl \
        uv run python ../analysis-output/regions/6_hemisphere.py
--extract writes lateral_branches_cortex.csv.gz (per-section cache, resumable); the default run tests it and writes
lateral_branches_cortex_{tests,animals}.csv and lateral_branches_cortex.txt. Run from neurites/:
    OMP_NUM_THREADS=1 uv run python ../analysis-output/regions/47_lateral_branches_cortex.py [--extract --procs 16]
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from neurites.group_stats import bh_adjust

HERE = Path(__file__).resolve().parent
CACHE = HERE / "lateral_branches_cache"
OTHER_PKL = CACHE / "rel_depth_cortex_other.pkl"
NEURONS = HERE / "lateral_branches_cortex.csv.gz"
SSP_HL, PER_CELL, SPUR_UM, RADIUS_UM = 423, 600, 8.0, 100.0
AREAS = {417: "SSp-fl", 420: "SSp-f", 425: "SSp-bf", 429: "SSp-tr", 418: "SSp-dz", 422: "SSs", 408: "M1", 406: "M2",
         405: "PL", 413: "ILA", 411: "Cg1", 10: "Cg2", 427: "RSC dysgranular", 430: "RSC granular",
         416: "insular granular", 414: "insular dysgranular", 410: "insular agranular dorsal",
         409: "insular agranular ventral", 424: "insular agranular posterior", 403: "orbital medial",
         402: "orbital ventral", 400: "orbital ventrolateral", 401: "orbital lateral", 404: "orbital dorsolateral",
         407: "frontal association"}
OTHER_IDS = {400, 401, 402, 403, 404, 406, 407, 408, 409, 410, 414, 416, 424, 427, 430}
FAMILIES = {"main": ["f_lateral", "theta_smaller"], "further": ["n_lateral", "L_lateral", "theta_all"]}


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                        # worker processes look the functions up by module name
    spec.loader.exec_module(mod)
    return mod


T = _load("lateral_branch_tests_42", "42_lateral_branch_tests.py")


def sample_cells(pop: list[dict[str, pd.DataFrame]], n: int, seed: int = 0) -> dict[str, pd.DataFrame]:
    """At most n neurons per animal and area, drawn over all sections of the animal; keyed by section."""
    D = pd.concat([d.assign(_sec=s) for p in pop for s, d in p.items()], ignore_index=True)
    D = D[(D.parcel_id != SSP_HL) & (D.rel_depth >= 0.10)]
    D = D.sample(frac=1, random_state=seed).groupby(["animal", "parcel_id"]).head(n)
    return {s: d.drop(columns="_sec") for s, d in D.groupby("_sec")}


def extract(procs: int) -> None:
    S = _load("lateral_branches_41", "41_lateral_branches.py")
    pop = sample_cells([S.population(), S.population(pkl=OTHER_PKL, ids=OTHER_IDS)], PER_CELL)
    print(f"{sum(map(len, pop.values()))} neurons in {len(pop)} sections", flush=True)
    R = S.run_archive(pop, CACHE / f"cortex_spur{SPUR_UM:g}_r{RADIUS_UM:g}_n{PER_CELL}",
                      functools.partial(S._with_meta, spur_um=SPUR_UM, radius_um=RADIUS_UM), procs)
    R.to_csv(NEURONS, index=False)
    print(f"cortex: {len(R)} neurons, {R.section.nunique()} sections, {R.animal.nunique()} animals")


def run(R: pd.DataFrame) -> pd.DataFrame:
    """Both families in every area, band and mode; BH within model x family."""
    rows = []
    for (model, parcel), d in R.groupby(["model", "parcel_id"]):
        for band, (lo, hi) in T.BANDS.items():
            db = d[(d.rel_depth >= lo) & (d.rel_depth < hi)]
            for family, metrics in FAMILIES.items():
                q = db if family == "main" else db[db.L_total > 0]
                for metric in metrics:
                    for mode, fn in (("both hemispheres", T.animal_means), ("left - right", T.lr_values)):
                        rows.append({"family": family, "model": model, "region": AREAS[parcel], "band": band,
                                     "metric": metric, "mode": mode, **T._compare(fn(q, metric))})
    Z = pd.DataFrame(rows)
    Z = Z.assign(**{c: np.nan for c in (*T.STATS, "p_bh") if c not in Z})
    for idx in Z[Z.p.notna()].groupby(["model", "family"]).groups.values():
        Z.loc[idx, "p_bh"] = bh_adjust(Z.loc[idx, "p"].to_numpy())
    return Z


def animal_table(R: pd.DataFrame) -> pd.DataFrame:
    """Animal means of every readout per area and band (both hemispheres, traced neurons, >= 20 neurons)."""
    cols = ["theta_smaller", "n_branches", "n_lateral", "L_lateral", "f_lateral", "theta_all", "theta_stored", "L_total"]
    out = []
    for band, (lo, hi) in T.BANDS.items():
        d = R[(R.L_total > 0) & (R.rel_depth >= lo) & (R.rel_depth < hi)]
        g = d.groupby(["parcel_id", "model", "role", "animal"])
        out.append(g[cols].mean().assign(neurons=g.size(), band=band).reset_index())
    A = pd.concat(out, ignore_index=True)
    return A[A.neurons >= T.MINN].assign(region=lambda x: x.parcel_id.map(AREAS))


def summary(Z: pd.DataFrame, A: pd.DataFrame, R: pd.DataFrame) -> str:
    t = Z[Z.p.notna()]
    n_un = Z[Z.p.isna()].groupby(["family", "model"]).size().rename("untestable")
    fam = t.groupby(["family", "model"]).agg(tests=("p", "size"), raw_lt05=("p", lambda p: int((p < .05).sum())),
                                             min_p=("p", "min"), min_bh=("p_bh", "min"))
    cols = ["family", "model", "region", "band", "metric", "mode", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "diff",
            "ci_lo", "ci_hi", "p", "p_bh"]
    order = list(AREAS.values())
    b = A[A.band == "below L1"].groupby("region")
    read = ["theta_smaller", "f_lateral", "n_branches", "n_lateral", "L_lateral", "theta_all", "theta_stored"]
    desc = b[read].mean().assign(sd_theta_smaller=b.theta_smaller.std(), animals=b.animal.nunique(),
                                 neurons=R.groupby(R.parcel_id.map(AREAS)).size(),
                                 r_theta=b[["theta_smaller", "theta_stored"]].apply(lambda g: g.corr().iloc[0, 1]))
    unt = R.assign(u=R.L_total == 0).groupby(R.parcel_id.map(AREAS)).u.mean().rename("untraced")
    return "\n".join([
        f"{len(R)} neurons, {R.section.nunique()} sections, {R.animal.nunique()} animals, {R.parcel_id.nunique()} areas", "",
        "== families (BH within model x family, all areas) ==", fam.join(n_un).fillna(0).round(4).to_string(), "",
        "== tests with raw p < 0.05 ==", t[t.p < .05].sort_values("p")[cols].round(3).to_string(index=False), "",
        "== areas below L1: mean of animal means, all models and arms (random: 45 deg, 0.44) ==",
        desc.join(unt).reindex([o for o in order if o in desc.index]).round(2).to_string()])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    if a.extract:
        extract(a.procs)
        return
    R = pd.read_csv(NEURONS)
    Z, A = run(R), animal_table(R)
    Z.to_csv(HERE / "lateral_branches_cortex_tests.csv", index=False)
    A.round(4).to_csv(HERE / "lateral_branches_cortex_animals.csv", index=False)
    text = summary(Z, A, R)
    (HERE / "lateral_branches_cortex.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

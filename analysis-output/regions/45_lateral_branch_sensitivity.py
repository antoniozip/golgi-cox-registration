"""Sensitivity of the lateral-branch result (script 42) in SSp-hl: one table for every variation.

--extract: 250 um window on up to 300 SSp-hl neurons per animal (all animals of MIA, SNL, BTZ; relative depth >= 0.10;
seed 0), written to lateral_branches_r250_sample.csv; per-section cache, resumable.
Default: the primary family of script 42 under lateral thresholds 45/60 deg, spur 4/12 um and the 250 um window (next to
the same sampled neurons at 100 um), and the deep-layer effects adjusted at animal level for skeleton length and for the
stored whole-neuron theta. `adjusted` is the case coefficient of an OLS with the covariate; `p_resid` is the exact
permutation p on the residuals of the covariate-only fit (conservative when covariate and arm are correlated).
Writes lateral_branch_sensitivity.csv/.txt. Run from neurites/:
    uv run python ../analysis-output/regions/45_lateral_branch_sensitivity.py [--extract --procs 24]
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from neurites.permtest import exact_perm_p

HERE = Path(__file__).resolve().parent
KEY = ["section", "tile_iy", "tile_ix", "soma_id"]
SSP_HL, PER_ANIMAL, RADIUS_UM, SPUR_UM = 423, 300, 250.0, 8.0
SAMPLE_CSV = HERE / "lateral_branches_r250_sample.csv"
READOUTS = ("f_lateral", "theta_smaller")


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                        # worker processes look the functions up by module name
    spec.loader.exec_module(mod)
    return mod


T = _load("lateral_branch_tests_42", "42_lateral_branch_tests.py")


def with_threshold(R: pd.DataFrame, deg: int) -> pd.DataFrame:
    """Copy of R whose lateral columns use the `deg` threshold instead of 50."""
    return R.assign(**{c: R[f"{c}_{deg}"] for c in ("n_lateral", "L_lateral", "f_lateral")})


def adjusted_effect(W: pd.DataFrame, y: str, x: str) -> dict:
    """Case - control of y (one row per animal), raw and adjusted for covariate x."""
    case = (W.role == "case").to_numpy()
    v, c = W[y].to_numpy(float), W[x].to_numpy(float) - W[x].mean()
    b = np.linalg.lstsq(np.column_stack([np.ones(len(W)), case, c]), v, rcond=None)[0]
    X0 = np.column_stack([np.ones(len(W)), c])
    res = v - X0 @ np.linalg.lstsq(X0, v, rcond=None)[0]
    return {"raw": v[case].mean() - v[~case].mean(), "p_raw": exact_perm_p(v[case], v[~case]),
            "adjusted": float(b[1]), "p_resid": exact_perm_p(res[case], res[~case])}


def sample_per_animal(pop: dict[str, pd.DataFrame], n: int, seed: int = 0) -> dict[str, pd.DataFrame]:
    """At most n neurons per animal, drawn over all its sections."""
    D = pd.concat([d.assign(_sec=s) for s, d in pop.items()], ignore_index=True)
    D = D.sample(frac=1, random_state=seed).groupby("animal").head(n)
    return {s: d.drop(columns="_sec") for s, d in D.groupby("_sec")}


def extract(procs: int) -> None:
    S = _load("lateral_branches_41", "41_lateral_branches.py")
    pop = {s: d[(d.parcel_id == SSP_HL) & (d.rel_depth >= 0.10)] for s, d in S.population().items()}
    pop = sample_per_animal({s: d for s, d in pop.items() if len(d)}, PER_ANIMAL)
    R = S.run_archive(pop, HERE / "lateral_branches_cache" / f"spur{SPUR_UM:g}_r{RADIUS_UM:g}_sample",
                      functools.partial(S._with_meta, spur_um=SPUR_UM, radius_um=RADIUS_UM), procs)
    R.to_csv(SAMPLE_CSV, index=False)
    print(f"r250 sample: {len(R)} neurons, {R.section.nunique()} sections, {R.animal.nunique()} animals")


def variations() -> dict[str, pd.DataFrame]:
    ref = pd.read_csv(HERE / "lateral_branches.csv")
    out = {"reference (50 deg, spur 8, 100 um)": ref, "lateral >= 45 deg": with_threshold(ref, 45),
           "lateral >= 60 deg": with_threshold(ref, 60)}
    for s in (4, 12):
        out[f"spur {s} um"] = pd.read_csv(HERE / f"lateral_branches_spur{s}.csv")
    if SAMPLE_CSV.exists():
        big = pd.read_csv(SAMPLE_CSV)
        out["sample, 100 um"] = ref.merge(big[KEY], on=KEY)
        out["sample, 250 um"] = big
    return out


def animal_table(R: pd.DataFrame, model: str, band: tuple[float, float]) -> pd.DataFrame:
    d = R[(R.model == model) & (R.parcel_id == SSP_HL) & (R.rel_depth >= band[0]) & (R.rel_depth < band[1])]
    d = d[d.f_lateral.notna()]
    cols = [T.animal_means(d, c).set_index(["animal", "role"]).v.rename(c) for c in (*READOUTS, "L_total", "theta_stored")]
    return pd.concat(cols, axis=1).dropna().reset_index()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    if a.extract:
        extract(a.procs)
        return
    V = variations()
    Z = pd.concat([T.run(R).query("family == 'primary'").assign(variation=k) for k, R in V.items()], ignore_index=True)
    Z.to_csv(HERE / "lateral_branch_sensitivity.csv", index=False)
    show = ["variation", "model", "band", "metric", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "diff", "ci_lo", "ci_hi",
            "p", "p_bh"]
    q = Z[(Z["mode"] == "both hemispheres") & (Z.model == "MIA")].sort_values(["band", "metric"], kind="stable")
    fam = Z.groupby("variation", sort=False).agg(tests=("p", "count"), raw_lt05=("p", lambda p: int((p < .05).sum())),
                                                 min_p=("p", "min"), min_bh=("p_bh", "min"))
    adj = pd.DataFrame([{"model": m, "band": b, "readout": y, "covariate": x,
                         **adjusted_effect(animal_table(V[next(iter(V))], m, lim), y, x)}
                        for m in T.MODELS for b, lim in T.BANDS.items() for y in READOUTS
                        for x in ("L_total", "theta_stored")])
    out = ["== primary family of script 42 under each variation ==", fam.round(3).to_string(), "",
           "== MIA, both hemispheres ==", q[show].round(3).to_string(index=False), "",
           "== animal-level adjustment, both hemispheres ==", adj.round(3).to_string(index=False)]
    if "sample, 250 um" in V:
        m = V["sample, 100 um"].merge(V["sample, 250 um"], on=KEY, suffixes=("_100", "_250"))
        out += ["", f"== same {len(m)} neurons at 100 and 250 um: medians and Spearman r =="]
        out += [f"{c}: {m[c + '_100'].median():.2f} -> {m[c + '_250'].median():.2f}, "
                f"r = {m[c + '_100'].corr(m[c + '_250'], method='spearman'):.2f}"
                for c in ("L_total", "n_branches", "n_lateral", *READOUTS)]
    text = "\n".join(out)
    (HERE / "lateral_branch_sensitivity.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

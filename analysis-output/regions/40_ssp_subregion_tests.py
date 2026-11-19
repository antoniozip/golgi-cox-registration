"""Case vs control in each somatosensory subregion, with the design script 15 used for SSs, M1 and M2.

New family: SSp-fl (417), SSp-f (420), SSp-dz (418), SSp-bf (425), SSp-tr (429). SSp-hl (423) and SSs (422) are
recomputed with the same code as reference rows (already tested in scripts 5, 7 and 15) and kept out of the new
BH families. Animal = unit; exact two-sided permutation test on animal means over all relabellings; BH within
model x family; >= 20 neurons per animal and cell; MIA, SNL and BTZ only (CCI and SNI excluded).
Per region and model:
  both hemispheres  theta and share with theta < 30 deg, below L1, L2/3, L4, L5, L6, deep L5+L6 (relative depth)
  left - right      theta, below L1 and deep L5+L6 (|dx| > 50 um); case - control (the primary-endpoint contrast)
  thickness         animal median pia-to-white-matter distance, all neurons
Orientation tests use the thickness check (1200-2600 um) and drop neurons near a parcel boundary.
Needs /tmp/rel_depth_hemi.pkl (script 6). Run from neurites/:
    uv run python ../analysis-output/regions/40_ssp_subregion_tests.py
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from neurites.conditions import load_conditions
from neurites.config import REPO_ROOT
from neurites.group_stats import bh_adjust

import methods_fig_common as C

HERE = Path(__file__).resolve().parent
NAMES = {423: "SSp-hl", 422: "SSs", 417: "SSp-fl", 420: "SSp-f", 418: "SSp-dz", 425: "SSp-bf", 429: "SSp-tr"}
NEW = ["SSp-fl", "SSp-f", "SSp-dz", "SSp-bf", "SSp-tr"]
REF = ["SSp-hl", "SSs"]
MODELS = ["MIA", "SNL", "BTZ"]
BANDS = {"below L1": (.10, 1.01), "L2/3": (.10, .35), "L4": (.35, .50), "L5": (.50, .75), "L6": (.75, 1.01),
         "deep L5+L6": (.50, 1.01)}
MINN, MID, THICK, NBOOT = 20, 50, (1200, 2600), 3000
RNG = np.random.default_rng(0)


def load() -> pd.DataFrame:
    T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
    R = pd.read_pickle("/tmp/rel_depth_hemi.pkl")
    R = R[R.parcel_id.isin(NAMES)].copy()
    R["region"] = R.parcel_id.map(NAMES)
    R["animal"] = R.section.str.split("_").str[0]
    R["model"] = R.animal.map(lambda a: T[a]["model"])
    R["role"] = R.animal.map(lambda a: T[a]["role"])
    R["near_boundary"] = R.near_boundary.astype(bool)
    R["frac_orth"] = (R.orient_dev_deg < 30).astype(float).where(R.orient_dev_deg.notna())
    return R[R.model.isin(MODELS)]


def perm_p(a: np.ndarray, b: np.ndarray) -> float:
    x = np.r_[a, b]
    idx = np.array(list(combinations(range(len(x)), len(a))))
    tot = x.sum()
    s = x[idx].sum(1)
    diffs = s / len(a) - (tot - s) / len(b)
    return float(np.mean(np.abs(diffs) >= abs(a.mean() - b.mean()) - 1e-12))


def compare(v: pd.DataFrame) -> dict:
    a = v[v.role == "case"].v.to_numpy()
    b = v[v.role == "control"].v.to_numpy()
    if min(len(a), len(b)) < 3:
        return {"n_case": len(a), "n_ctrl": len(b)}
    sp = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    boot = RNG.choice(a, (NBOOT, len(a))).mean(1) - RNG.choice(b, (NBOOT, len(b))).mean(1)
    return {"n_case": len(a), "n_ctrl": len(b), "mean_case": a.mean(), "mean_ctrl": b.mean(),
            "diff": a.mean() - b.mean(), "ci_lo": np.percentile(boot, 2.5), "ci_hi": np.percentile(boot, 97.5),
            "g": (a.mean() - b.mean()) / sp if sp > 0 else np.nan, "p": perm_p(a, b)}


def animal_vals(d: pd.DataFrame, col: str) -> pd.DataFrame:
    g = d.dropna(subset=[col]).groupby(["animal", "role"])[col].agg(["mean", "size"]).reset_index()
    return g[g["size"] >= MINN].rename(columns={"mean": "v"})


def lr_vals(d: pd.DataFrame, col: str) -> pd.DataFrame:
    d = d.dropna(subset=[col, "dx_um"])
    d = d[d.dx_um.abs() > MID].assign(side=lambda x: np.where(x.dx_um < 0, "L", "R"))
    g = d.groupby(["animal", "role", "side"])[col].agg(["mean", "size"]).reset_index()
    w = g[g["size"] >= MINN].pivot_table(index=["animal", "role"], columns="side", values="mean").dropna()
    w = w.reset_index()
    return w.assign(v=w.L - w.R)[["animal", "role", "v"]]


def run(R: pd.DataFrame) -> pd.DataFrame:
    cx = R[R.thick_um.between(*THICK) & R.orient_dev_deg.notna() & ~R.near_boundary]
    rows = []
    for model in MODELS:
        for reg in REF + NEW:
            fam = "SSp subregions" if reg in NEW else "reference (tested before)"
            d = cx[(cx.model == model) & (cx.region == reg)]
            for band, (lo, hi) in BANDS.items():
                db = d[(d.rel_depth >= lo) & (d.rel_depth < hi)]
                for metric in ("orient_dev_deg", "frac_orth"):
                    rows.append({"model": model, "region": reg, "family": f"{fam}: both hemispheres", "band": band,
                                 "metric": metric, **compare(animal_vals(db, metric))})
                if band in ("below L1", "deep L5+L6"):
                    rows.append({"model": model, "region": reg, "family": f"{fam}: left-right (case-ctrl)",
                                 "band": band, "metric": "orient_dev_deg", **compare(lr_vals(db, "orient_dev_deg"))})
            th = R[(R.model == model) & (R.region == reg)].groupby(["animal", "role"]).thick_um.median()
            rows.append({"model": model, "region": reg, "family": f"{fam}: thickness", "band": "all",
                         "metric": "thick_um", **compare(th.rename("v").reset_index())})
    Z = pd.DataFrame(rows)
    new = Z.family.str.startswith("SSp subregions")
    Z["p_bh"] = np.nan
    for idx in Z[new].groupby(["model", "family"]).groups.values():
        Z.loc[idx, "p_bh"] = bh_adjust(Z.loc[idx, "p"].to_numpy())
    return Z


def figure(Z: pd.DataFrame) -> None:
    C.setup()
    order = REF + NEW
    panels = [("both hemispheres", "θ, L5+L6, both hemispheres"), ("left-right", "θ left − right, L5+L6")]
    fig, axs = plt.subplots(2, 3, figsize=(C.FULL_W, 4.6), sharey=True)
    for i, (key, label) in enumerate(panels):
        q = Z[Z.family.str.contains(key) & (Z.band == "deep L5+L6") & (Z.metric == "orient_dev_deg")]
        lim = np.nanmax(np.abs(q[["ci_lo", "ci_hi"]].to_numpy())) * 1.08
        for j, model in enumerate(MODELS):
            ax = axs[i, j]
            ax.axvline(0, color=C.GRID, lw=0.8, zorder=0)
            ax.axhspan(len(REF) - 0.5, -0.5, color="#f3f5f7", zorder=0, lw=0)
            for y, reg in enumerate(order):
                r = q[(q.model == model) & (q.region == reg)]
                if r.empty or pd.isna(r.p.iloc[0]):
                    continue
                r = r.iloc[0]
                col = C.MUTED if reg in REF else C.INK
                ax.plot([r.ci_lo, r.ci_hi], [y, y], color=col, lw=1.4, solid_capstyle="round")
                filled = r.p < 0.05
                ax.plot(r["diff"], y, "o", ms=5.5, color=col, mfc=col if filled else "white", mew=1.3)
                ax.text(lim * 1.3, y, f"{int(r.n_case)}/{int(r.n_ctrl)}", fontsize=5.6, color=C.MUTED,
                        ha="right", va="center")
            ax.axvspan(lim, lim * 1.34, color="white", zorder=0.5, lw=0)
            ax.axvline(lim, color=C.GRID, lw=0.5, zorder=0.6)
            ax.set_xlim(-lim, lim * 1.34)
            ticks = [t for t in (-10, -5, 0, 5, 10) if abs(t) < lim]
            ax.set_xticks(ticks)
            ax.set_yticks(range(len(order)), order)
            ax.set_ylim(len(order) - 0.5, -0.5)
            if i == 0:
                ax.set_title(model, loc="center")
                ax.text(lim * 1.3, -0.95, "n", fontsize=5.6, color=C.MUTED, ha="right", va="bottom")
            if j == 0:
                ax.set_ylabel(label, fontsize=7.2)
            ax.set_xlabel("case − control (°)")
    for ax, k in zip(axs.flat, "abcdef", strict=True):
        C.panel(ax, k, x=-0.08 if k not in "ad" else -0.42)
    fig.text(0.99, 0.005, "Point: difference of animal means; bar: bootstrap 95% CI; filled: raw p < 0.05; "
             "grey band: tested before; n: case/control animals", ha="right", va="bottom", fontsize=5.8,
             color=C.MUTED)
    fig.subplots_adjust(left=0.17, right=0.99, top=0.93, bottom=0.12, hspace=0.42, wspace=0.14)
    out = HERE / "figures" / "fig4_ssp_subregion_tests"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200 if ext == "png" else None)
    plt.close(fig)


def main() -> None:
    R = load()
    Z = run(R)
    Z.to_csv(HERE / "ssp_subregion_tests.csv", index=False)
    figure(Z)
    pd.set_option("display.width", 230)
    cols = ["model", "region", "band", "metric", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "diff", "ci_lo",
            "ci_hi", "g", "p", "p_bh"]
    new = Z[Z.family.str.startswith("SSp subregions") & Z.p.notna()]
    out = ["== new tests per family (raw p < 0.05, smallest raw and BH p) ==",
           new.groupby("family").agg(tests=("p", "size"), raw_lt05=("p", lambda s: int((s < .05).sum())),
                                     min_p=("p", "min"), min_bh=("p_bh", "min")).round(3).to_string(), "",
           "== new tests with raw p < 0.10 ==", new[new.p < .10][cols].round(3).to_string(index=False), ""]
    for key, title in (("both hemispheres", "theta, deep L5+L6, both hemispheres"),
                       ("left-right", "theta left - right, deep L5+L6 (case - control)"),
                       ("thickness", "thickness (um)")):
        q = Z[Z.family.str.contains(key) & Z.band.isin(["deep L5+L6", "all"]) & Z.metric.isin(["orient_dev_deg",
                                                                                             "thick_um"])]
        out += [f"== {title}, all regions (SSp-hl and SSs = reference rows) ==", q[cols].round(3).to_string(index=False),
                ""]
    text = "\n".join(out)
    (HERE / "ssp_subregion_tests.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

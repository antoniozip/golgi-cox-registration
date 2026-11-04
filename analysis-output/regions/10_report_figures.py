"""Figures for the 2026-11-04 region/layer/hemisphere results report.
Run from neurites/:  uv run python ../analysis-output/regions/10_report_figures.py"""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions

OUT = REPO_ROOT / "analysis-output" / "regions" / "figures"
T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
CASE, CTRL = "#D55E00", "#0072B2"          # colour-blind-safe pair
R = pd.read_pickle("/tmp/rel_depth_hemi.pkl")
R["animal"] = R.section.str.split("_").str[0]
R["model"] = R.animal.map(lambda a: T[a]["model"]); R["role"] = R.animal.map(lambda a: T[a]["role"])
q = R[(R.parcel_id == 423) & (R.thick_um >= 1200) & (R.thick_um <= 2600) & R.orient_dev_deg.notna() & ~R.near_boundary.astype(bool)].copy()
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})

# Figure 1: relative-depth profile of arbor deviation, SSp-hl, by arm
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
q["dec"] = np.floor(q.rel_depth * 10).clip(0, 9).astype(int)
for ax, model in zip(axs, ["MIA", "SNL", "BTZ"]):
    d = q[q.model == model]
    a = d.groupby(["animal", "role", "dec"]).orient_dev_deg.agg(["mean", "size"]).reset_index(); a = a[a["size"] >= 20]
    for role, col, lab in [("control", CTRL, "control"), ("case", CASE, "case")]:
        g = a[a.role == role]
        for _, ga in g.groupby("animal"):
            ax.plot((ga.dec + .5) / 10, ga["mean"], color=col, alpha=.15, lw=.8)
        s = g.groupby("dec")["mean"].agg(["mean", "std", "size"]); s = s[s["size"] >= 3]
        ci = stats.t.ppf(.975, s["size"] - 1) * s["std"] / np.sqrt(s["size"])
        n = g.groupby("animal").ngroups
        ax.errorbar((s.index + .5) / 10, s["mean"], ci, color=col, lw=1.8, capsize=2, label=f"{lab} (n={n})")
    ax.set_title(model); ax.set_xlabel("relative depth (0 = pia, 1 = white matter)"); ax.legend(frameon=False, fontsize=8, loc="upper left")
axs[0].set_ylabel("arbor deviation from radial (deg)")
fig.suptitle("SSp-hl: arbor deviation by relative depth (animal means, mean +/- 95% CI over animals, both hemispheres)", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig1_depth_profile_sspHL.png", dpi=170); plt.close(fig)

# Figure 2: primary endpoint, per-animal left-minus-right deviation, SSp-hl L5+L6
deep = q[(q.rel_depth >= .5) & (q.dx_um.abs() > 50)].copy(); deep["side"] = np.where(deep.dx_um < 0, "L", "R")
g = deep.groupby(["model", "role", "animal", "side"]).orient_dev_deg.agg(["mean", "size"]).reset_index(); g = g[g["size"] >= 20]
w = g.pivot_table(index=["model", "role", "animal"], columns="side", values="mean").dropna(); w["D"] = w.L - w.R; w = w.reset_index()
p = {"MIA": 0.636, "SNL": 0.151, "BTZ": None}       # exact permutation p from 7_hemisphere_tests.py / mia_sensitivity.csv
fig, axs = plt.subplots(1, 3, figsize=(7.5, 3.2), sharey=True)
rng = np.random.default_rng(1)
for ax, model in zip(axs, ["MIA", "SNL", "BTZ"]):
    for i, (role, col) in enumerate([("control", CTRL), ("case", CASE)]):
        v = w[(w.model == model) & (w.role == role)].D.to_numpy()
        ax.scatter(i + rng.uniform(-.12, .12, len(v)), v, color=col, s=22, zorder=3)
        ax.hlines(v.mean(), i - .25, i + .25, color=col, lw=2.2)
    ax.axhline(0, color="grey", lw=.7, ls=":"); ax.set_xticks([0, 1]); ax.set_xticklabels(["control", "case"]); ax.set_xlim(-.6, 1.6)
    ax.set_title(f"{model}" + (" (bilateral: null)" if model == "BTZ" else "") + (f"\np = {p[model]}" if p[model] else ""), fontsize=9)
axs[0].set_ylabel("left - right deviation, L5+L6 (deg)")
fig.suptitle("Primary endpoint: SSp-hl L5+L6, left (affected) minus right, per animal", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig2_primary_endpoint.png", dpi=170); plt.close(fig)

# Figure 3: MIA sensitivity to the roles of animals 5 and 12
S = pd.read_csv(REPO_ROOT / "analysis-output" / "regions" / "mia_sensitivity.csv")
keep = {"A PRIMARY SSp-hl L5+L6 left-right (interaction)": "Primary: SSp-hl L5+L6, left - right",
        "B SSp-hl L5+L6 (both hemispheres)": "SSp-hl L5+L6, both hemispheres",
        "B SSp-hl L5 (both hemispheres)": "SSp-hl L5, both hemispheres", "B SSp-hl L6 (both hemispheres)": "SSp-hl L6, both hemispheres",
        "C PL below L1 (both hemispheres)": "PL below L1", "C SSp (all) below L1 (both hemispheres)": "SSp (all) below L1",
        "C ACA below L1 (both hemispheres)": "ACA below L1"}
S = S[S.test.isin(keep) & S["diff"].notna()].copy(); S["label"] = S.test.map(keep)
S["se"] = S.sd * np.sqrt(1 / S.n_case + 1 / S.n_ctrl); S["ci"] = stats.t.ppf(.975, S.n_case + S.n_ctrl - 2) * S.se
cols = {"as assigned": "black", "exclude 5,12": "#009E73", "5,12 as cases": "#CC79A7"}
fig, ax = plt.subplots(figsize=(7, 4)); labels = list(keep.values())
for j, (scn, col) in enumerate(cols.items()):
    s = S[S.scenario == scn].set_index("label").reindex(labels)
    ax.errorbar(s["diff"], np.arange(len(labels)) + (j - 1) * .22, xerr=s.ci, fmt="o", color=col, ms=4, capsize=2, label=scn)
ax.axvline(0, color="grey", lw=.7, ls=":"); ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels); ax.invert_yaxis()
ax.set_xlabel("case - control (deg), +/- 95% t-interval"); ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("MIA: sensitivity to the roles of animals 5 and 12", fontsize=9)
fig.tight_layout(); fig.savefig(OUT / "fig3_mia_sensitivity.png", dpi=170); plt.close(fig)
print("figures written:", sorted(p.name for p in OUT.glob("*.png")))

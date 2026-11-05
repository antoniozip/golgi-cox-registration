"""Validation of the QA-based orientation (17_orientation_from_qa.py) before any group test.
 A. composite estimator vs the pipeline's stored axis (neurons within 2 mm of the pia, which have both);
 B. coverage by arm: share of hippocampal neurons with an arbor axis, stored vs composite;
 C. is the neuropil grain a usable layer reference?  Positive control: SSp-hl (the pia normal is known there);
    hippocampus: grain vs the atlas-shape (lamination) normal and vs the pia axis.
Inputs: /tmp/qa_orient_hip.pkl (17, hippocampal subfields), /tmp/qa_orient_ctl.pkl (17 with GRAIN_IDS=423, GRAIN_EVERY=4),
        /tmp/ext_hip423.pkl (14 with EXT_IDS=98,97,95,96,423: pia_normal_deg, lam_normal_deg, dx_um, near_boundary).
Run from neurites/:  uv run python ../analysis-output/regions/18_orientation_qa_validation.py"""
import numpy as np, pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions

T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
NAMES = {98: "CA1", 97: "CA2", 95: "CA3", 96: "DG", 423: "SSp-hl"}
ax = lambda a, b: np.abs((a - b + 90) % 180 - 90)                       # axial difference, degrees
KEY = ["section", "tile_iy", "tile_ix", "soma_id"]                      # soma_id alone repeats across tiles
E = pd.read_pickle("/tmp/ext_hip423.pkl")[KEY + ["pia_normal_deg", "lam_normal_deg", "lam_coh", "dx_um", "near_boundary", "orient_dev_deg", "rel_depth", "thick_um"]]
parts = []
for f in ("/tmp/qa_orient_hip.pkl", "/tmp/qa_orient_ctl.pkl"):
    try:
        parts.append(pd.read_pickle(f))
    except FileNotFoundError:
        print("missing", f)
Q = pd.concat(parts, ignore_index=True).merge(E, on=KEY, how="left", validate="one_to_one")
Q["animal"] = Q.section.str.split("_").str[0]; Q["model"] = Q.animal.map(lambda a: T[a]["model"]); Q["role"] = Q.animal.map(lambda a: T[a]["role"])
Q["region"] = Q.parcel_id.map(NAMES)
H = Q[Q.parcel_id != 423]
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)

print("== A. composite estimator vs stored axis (hippocampal neurons with both) ==")
v = H[H.stored_axis_deg.notna() & H.axis_deg.notna()]; e = ax(v.stored_axis_deg, v.axis_deg)
print(f"{len(v)} neurons: median {e.median():.2f} deg, 90th pct {e.quantile(.9):.1f}; within 5/10/20 deg: {(e < 5).mean():.3f}/{(e < 10).mean():.3f}/{(e < 20).mean():.3f}")
print("difference by number of stored skeleton pixels (arbor size) tercile:")
print(v.assign(err=e, size=pd.qcut(v.n_px, 3, labels=["small", "mid", "large"])).groupby("size", observed=True).err.agg(["size", "median", lambda s: (s < 10).mean()]).round(3).to_string())

print("\n== B. coverage: share of hippocampal neurons with an arbor axis, by model and arm ==")
cov = H.groupby(["model", "role"]).agg(neurons=("soma_id", "size"), stored=("stored_axis_deg", lambda s: s.notna().mean()), composite=("axis_deg", lambda s: s.notna().mean()),
                                        grain=("grain_deg", lambda s: s.notna().mean()), mean_depth_um=("depth_um", "mean"))
print(cov.round(3).to_string())
print("by subfield:"); print(H.groupby("region").agg(neurons=("soma_id", "size"), stored=("stored_axis_deg", lambda s: s.notna().mean()), composite=("axis_deg", lambda s: s.notna().mean()),
                                                     depth_um=("depth_um", "median")).round(3).to_string())

print("\n== C. neuropil grain: coherence and agreement with a known layer normal ==")
print("grain coherence by region (median, quartiles) and distinct neighbouring neurons:")
print(Q.groupby("region").agg(n=("soma_id", "size"), coh_q25=("grain_coh", lambda s: s.quantile(.25)), coh_med=("grain_coh", "median"), coh_q75=("grain_coh", lambda s: s.quantile(.75)),
                              neighbours=("grain_nn", "median")).round(3).to_string())
bins = [0, .05, .10, .15, .25, .40, 1.01]
ctl = Q[(Q.parcel_id == 423) & Q.grain_deg.notna() & Q.pia_normal_deg.notna() & Q.thick_um.between(1200, 2600)].copy()
ctl["d_grain_pia"] = ax(ctl.grain_deg, ctl.pia_normal_deg); ctl["d_axis_pia"] = ax(ctl.axis_deg, ctl.pia_normal_deg)
ctl["gbin"] = pd.cut(ctl.grain_coh, bins, right=False)
print("\nSSp-hl (positive control; random = 45 deg): grain vs pia normal, and own arbor axis vs pia normal, by grain coherence")
print(ctl.groupby("gbin", observed=True).agg(n=("soma_id", "size"), grain_vs_pia=("d_grain_pia", "mean"), grain_vs_pia_med=("d_grain_pia", "median"), axis_vs_pia=("d_axis_pia", "mean"),
                                              axis_vs_grain=("dev_grain", "mean")).round(1).to_string())
print(f"SSp-hl overall: grain vs pia {ctl.d_grain_pia.mean():.1f}, axis vs pia {ctl.d_axis_pia.mean():.1f}, axis vs grain {ctl.dev_grain.mean():.1f}")
hp = H[H.grain_deg.notna()].copy()
hp["d_grain_lam"] = ax(hp.grain_deg, hp.lam_normal_deg); hp["d_grain_pia"] = ax(hp.grain_deg, hp.pia_normal_deg)
hp["d_axis_lam"] = ax(hp.axis_deg, hp.lam_normal_deg); hp["d_axis_pia"] = ax(hp.axis_deg, hp.pia_normal_deg)
hp["gbin"] = pd.cut(hp.grain_coh, bins, right=False)
print("\nhippocampus (random = 45): grain vs atlas-shape normal / pia normal, own axis vs the same two references, own axis vs grain, by subfield")
print(hp[hp.lam_coh >= 0.5].groupby("region").agg(n=("soma_id", "size"), grain_lam=("d_grain_lam", "mean"), grain_pia=("d_grain_pia", "mean"), axis_lam=("d_axis_lam", "mean"),
                                                   axis_pia=("d_axis_pia", "mean"), axis_grain=("dev_grain", "mean")).round(1).to_string())
print("\nhippocampus by grain coherence (all subfields; lamination coherence >= 0.5): grain vs atlas-shape normal, own axis vs grain")
print(hp[hp.lam_coh >= 0.5].groupby("gbin", observed=True).agg(n=("soma_id", "size"), grain_lam=("d_grain_lam", "mean"), axis_grain=("dev_grain", "mean"), axis_lam=("d_axis_lam", "mean")).round(1).to_string())

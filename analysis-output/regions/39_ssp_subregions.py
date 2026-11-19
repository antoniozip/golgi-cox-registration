"""Arbor deviation (theta) in each somatosensory subregion, and what the blind review covers there.

theta = axial angle between the arbor axis and the pia normal (0 radial, 90 tangential, 45 random).
Per subregion: neurons, animals, pooled median theta overall and per relative-depth band, the spread
of animal medians, and the stored coherence. Within animals: theta in each subregion minus SSp-hl,
per band (animal medians, >= 20 neurons per animal, region and band; exact sign test across animals).
Review: the blind review sampled only SSp-hl among these subregions; its error is shown against the
coherence recomputed on the review labels. Descriptive, pooled over models and arms (anatomy, not a
group test).
Needs /tmp/rel_depth_hemi.pkl (script 6). Run from neurites/:
    uv run python ../analysis-output/regions/39_ssp_subregions.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
NAMES = {423: "SSp-hl", 417: "SSp-fl", 420: "SSp-f", 418: "SSp-dz", 422: "SSs", 425: "SSp-bf", 429: "SSp-tr"}
ORDER = list(NAMES.values())
BANDS = [("L1", 0, .10), ("L2/3", .10, .35), ("L4", .35, .50), ("L5", .50, .75), ("L6", .75, 1.0001)]
THICK = (1200, 2600)
MINN = 20


def load() -> tuple[pd.DataFrame, pd.Series]:
    R = pd.read_pickle("/tmp/rel_depth_hemi.pkl")
    R = R[R.parcel_id.isin(NAMES)].copy()
    R["region"] = R.parcel_id.map(NAMES)
    R["animal"] = R.section.str.split("_").str[0]
    n_all = R.groupby("region").size()
    R = R[R.thick_um.between(*THICK) & R.orient_dev_deg.notna() & ~R.near_boundary.astype(bool)].copy()
    R["band"] = pd.cut(R.rel_depth, [b[1] for b in BANDS] + [BANDS[-1][2]], labels=[b[0] for b in BANDS],
                       right=False)
    return R, n_all


def per_region(R: pd.DataFrame, n_all: pd.Series) -> pd.DataFrame:
    rows = []
    for r in ORDER:
        g = R[R.region == r]
        a = g.groupby("animal").orient_dev_deg.median()
        row = {"region": r, "neurons": len(g), "kept_share": len(g) / n_all[r], "animals": g.animal.nunique(),
               "sections": g.section.nunique(), "median_theta": g.orient_dev_deg.median(),
               "animal_median_q25": a.quantile(.25), "animal_median_q75": a.quantile(.75),
               "share_below_30": (g.orient_dev_deg < 30).mean(), "median_coherence": g.orient_coherence.median()}
        for b, gb in g.groupby("band", observed=True):
            row[f"median_{b}"] = gb.orient_dev_deg.median()
            row[f"n_{b}"] = len(gb)
        rows.append(row)
    return pd.DataFrame(rows)


def within_animal(R: pd.DataFrame) -> pd.DataFrame:
    g = R.groupby(["animal", "region", "band"], observed=True).orient_dev_deg.agg(["median", "size"])
    w = g[g["size"] >= MINN]["median"].unstack("region")
    rows = []
    for b in [x[0] for x in BANDS[1:]]:
        wb = w.xs(b, level="band")
        for r in ORDER[1:]:
            d = (wb[r] - wb["SSp-hl"]).dropna()
            k = int((d > 0).sum())
            p = binomtest(k, len(d)).pvalue if len(d) else np.nan
            rows.append({"band": b, "region": r, "animals": len(d), "median_diff": d.median(), "higher": k,
                         "sign_p": p})
    return pd.DataFrame(rows)


def review() -> list[str]:
    rev = HERE / "axis_review"
    s = pd.DataFrame(json.loads((rev / "axis_review_scores.json").read_text())["items"])
    m = pd.DataFrame(json.loads((rev / "items_meta.json").read_text()))
    D = s.merge(m[["id", "stratum", "parcel_id", "coh"]], on="id")
    out = ["Blind review coverage of the somatosensory subregions (all 240 items):"]
    for pid, name in NAMES.items():
        out.append(f"  {name:7s} {int((D.parcel_id == pid).sum()):3d} items")
    h = D[(D.stratum == "SSp-hl") & (D.status == "axis")]
    out.append(f"SSp-hl, drawn axes n={len(h)}: median axial difference {h.err_deg.median():.2f} deg")
    for lo, hi in [(0, .3), (.3, .5), (.5, 1.01)]:
        q = h[(h.coh >= lo) & (h.coh < hi)]
        out.append(f"  coherence {lo:.1f}-{min(hi, 1):.1f} (recomputed on review labels): n={len(q):2d}, "
                   f"median difference {q.err_deg.median():.1f} deg")
    return out


def main() -> None:
    R, n_all = load()
    T = per_region(R, n_all)
    W = within_animal(R)
    T.to_csv(HERE / "ssp_subregions.csv", index=False)
    W.to_csv(HERE / "ssp_subregions_within_animal.csv", index=False)
    pd.set_option("display.width", 220)
    cols = ["region", "neurons", "kept_share", "animals", "sections", "median_theta", "animal_median_q25",
            "animal_median_q75", "share_below_30", "median_coherence"] + [f"median_{b[0]}" for b in BANDS]
    head1 = (f"theta per somatosensory subregion (thickness {THICK[0]}-{THICK[1]} um, not near a boundary; "
             "pooled over models and arms; medians over neurons)")
    head2 = (f"Within animals: subregion minus SSp-hl, animal medians (>= {MINN} neurons per animal, region "
             "and band); higher = animals where the subregion is less radial; exact sign test")
    lines = [head1, T[cols].round(2).to_string(index=False), "", head2, W.round(3).to_string(index=False), "",
             *review()]
    text = "\n".join(lines)
    (HERE / "ssp_subregions.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

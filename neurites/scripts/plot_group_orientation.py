"""MIA vs Sham orientation figure: deviation histogram, per-section orthogonal fraction, per-parcel difference.

Usage: uv run python scripts/plot_group_orientation.py [--parcel 420] [--min-n 10]
Unit of replication is the section (one animal per group so far).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from neurites.aggregate import animal_group

OUT = Path(__file__).resolve().parents[2] / "v4" / "neurites"
COL = {"MIA": "#c0392b", "Sham": "#2c7fb8"}
ORTHO, PARA = 30.0, 60.0


def load(out_root: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(out_root.glob("*_neurons.csv")):
        df = pd.read_csv(p, usecols=["section", "parcel_id", "orient_dev_deg", "orient_coherence"])
        df["group"] = animal_group(p.name[: -len("_neurons.csv")])[1]
        frames.append(df.dropna(subset=["orient_dev_deg"]))
    return pd.concat(frames, ignore_index=True)


def per_section(df: pd.DataFrame, parcel: int, min_n: int) -> pd.DataFrame:
    d = df[df.parcel_id == parcel]
    g = d.groupby(["group", "section"]).orient_dev_deg
    out = pd.DataFrame({"n": g.size(), "ortho": g.apply(lambda s: (s < ORTHO).mean()),
                        "para": g.apply(lambda s: (s > PARA).mean())}).reset_index()
    return out[out.n >= min_n]


def boot_diff(a: np.ndarray, b: np.ndarray, rng, n: int = 2000) -> tuple[float, float, float]:
    d = [rng.choice(a, a.size).mean() - rng.choice(b, b.size).mean() for _ in range(n)]
    return a.mean() - b.mean(), *np.percentile(d, [2.5, 97.5])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parcel", type=int, default=None, help="default: parcel best covered in both groups")
    ap.add_argument("--min-n", type=int, default=10)
    args = ap.parse_args()
    df = load(OUT)
    if args.parcel is None:
        cnt = df.groupby(["parcel_id", "group"]).size().unstack(fill_value=0)
        cnt = cnt.drop(index=[0, 66, 67], errors="ignore")  # outside / white matter
        args.parcel = int(cnt.min(axis=1).idxmax())
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.1, 0.8, 1.3]})

    # A: deviation histogram in the chosen parcel
    d = df[df.parcel_id == args.parcel]
    bins = np.linspace(0, 90, 10)
    for grp in ("MIA", "Sham"):
        v = d[d.group == grp].orient_dev_deg
        ax[0].hist(v, bins=bins, density=True, histtype="stepfilled", alpha=0.35, color=COL[grp])
        ax[0].hist(v, bins=bins, density=True, histtype="step", lw=2, color=COL[grp],
                   label=f"{grp} (n={len(v)})")
    ax[0].axhline(1 / 90, color="k", ls=":", lw=1, label="uniform")
    ax[0].set(xlabel="deviation from pial normal (deg)  0 = orthogonal to surface",
              ylabel="density", title=f"A  Arbor axis, parcel {args.parcel}")
    ax[0].legend(frameon=False, fontsize=8)

    # B: per-section orthogonal / parallel fractions
    s = per_section(df, args.parcel, args.min_n)
    for i, (key, lab) in enumerate((("ortho", f"orthogonal (<{ORTHO:.0f}°)"), ("para", f"parallel (>{PARA:.0f}°)"))):
        for j, grp in enumerate(("MIA", "Sham")):
            v = s[s.group == grp][key].to_numpy()
            x = i * 3 + j
            ax[1].bar(x, v.mean() if v.size else 0, color=COL[grp], alpha=0.45, width=0.8)
            ax[1].scatter(x + rng.uniform(-0.2, 0.2, v.size), v, color=COL[grp], s=14, zorder=3)
    ax[1].axhline(ORTHO / 90, color="k", ls=":", lw=1)
    ax[1].set_xticks([0.5, 3.5], [f"orthogonal\n(<{ORTHO:.0f}°)", f"parallel\n(>{PARA:.0f}°)"])
    ax[1].set(ylabel="fraction of neurons (per section)", ylim=(0, 1),
              title=f"B  Per section (n≥{args.min_n}/section)")
    ax[1].text(0.02, 0.95, "dotted = 1/3 expected if random", transform=ax[1].transAxes, fontsize=7, va="top")
    for grp, c in COL.items():
        ax[1].scatter([], [], color=c, label=f"{grp} ({(s.group == grp).sum()} sections)")
    ax[1].legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.9))

    # C: per-parcel difference in orthogonal fraction (MIA - Sham), bootstrap over sections
    rows = []
    for pid in df.parcel_id.dropna().unique():
        sp = per_section(df, int(pid), args.min_n)
        a, b = sp[sp.group == "MIA"].ortho.to_numpy(), sp[sp.group == "Sham"].ortho.to_numpy()
        if a.size >= 2 and b.size >= 2:
            rows.append((int(pid), *boot_diff(a, b, rng), a.size, b.size))
    r = pd.DataFrame(rows, columns=["parcel", "diff", "lo", "hi", "nM", "nS"]).sort_values("diff")
    r = pd.concat([r.head(8), r.tail(8)]).drop_duplicates("parcel") if len(r) > 16 else r
    y = np.arange(len(r))
    sig = (r.lo > 0) | (r.hi < 0)
    ax[2].barh(y, r["diff"], color=np.where(r["diff"] > 0, COL["MIA"], COL["Sham"]), alpha=0.6)
    ax[2].errorbar(r["diff"], y, xerr=[r["diff"] - r.lo, r.hi - r["diff"]], fmt="none", ecolor="k", lw=1)
    ax[2].set_yticks(y, [f"{p}{' *' if sg else ''}" for p, sg in zip(r.parcel, sig)])
    ax[2].axvline(0, color="k", lw=0.8)
    ax[2].set(xlabel="Δ fraction orthogonal (MIA − Sham), 95% bootstrap CI over sections",
              ylabel="atlas parcel", title="C  Parcels with largest difference (* CI excludes 0)")
    fig.suptitle("Neurite orientation relative to the pia: MIA vs Sham "
                 "(provisional: one animal per group, sections as replicates)", fontsize=11)
    fig.tight_layout()
    (OUT / "figures").mkdir(exist_ok=True)
    path = OUT / "figures" / f"group_orientation_parcel{args.parcel}.png"
    fig.savefig(path, dpi=160)
    fig.savefig(path.with_suffix(".svg"))
    print(path)
    print(s.groupby("group")[["n", "ortho", "para"]].agg(["count", "mean"]).round(3))


if __name__ == "__main__":
    main()

"""Joint image-based spacing fit + figures for the section-spacing analysis.

For each candidate (AP0, s), score J = sum_i NMI_i(AP0 - s*i), where NMI_i is
section i's scale-consistent gradient-NMI curve (pipeline metric, coverage
>= 80%, linear interpolation on a 0.1 mm grid). s is profiled over AP0.
Uncertainty: section-level bootstrap (B = 2000) and jackknife; a z-scored
variant checks that high-NMI sections do not dominate.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SP = Path(sys.argv[1]); OUT = Path(sys.argv[2])
curves = json.load(open(SP / "ap_curves_fine.json"))
geo = json.load(open(OUT / "spacing_geometry.json"))
names = sorted(curves)
AP = np.array([r["ap"] for r in curves[names[0]]])
N = np.array([[r["nmi"] if r["cov"] >= 0.8 else np.nan for r in curves[n]] for n in names])
Z = (N - np.nanmean(N, 1, keepdims=True)) / np.nanstd(N, 1, keepdims=True)
S = np.round(np.arange(-0.2, 0.601, 0.01), 3)
A0 = np.round(np.arange(1.0, 5.001, 0.02), 3)
idx = np.arange(len(names))


def profile(M, rows):
    """max over AP0 of sum_i M_i(AP0 - s*i) for every s; returns (J(s), argmax AP0)."""
    J = np.full(len(S), -np.inf); best_a = np.zeros(len(S))
    for js, s in enumerate(S):
        tot = np.zeros(len(A0))
        for i in rows:
            ap_i = A0 - s * idx[i]
            v = np.interp(ap_i, AP, np.nan_to_num(M[i], nan=np.nanmin(M[i])),
                          left=np.nan, right=np.nan)
            tot += v
        k = np.nanargmax(np.where(np.isfinite(tot), tot, -np.inf))
        J[js], best_a[js] = tot[k], A0[k]
    return J, best_a


J, a_of_s = profile(N, idx); s_hat = S[np.argmax(J)]; a_hat = a_of_s[np.argmax(J)]
Jz, _ = profile(Z, idx); s_hat_z = S[np.argmax(Jz)]
rng = np.random.default_rng(0)
boot = []
for _ in range(2000):
    rows = rng.choice(idx, size=len(idx), replace=True)
    Jb, _ = profile(N, rows); boot.append(S[np.argmax(Jb)])
boot = np.array(boot)
jack = [S[np.argmax(profile(N, np.delete(idx, k))[0])] for k in idx]
peaks = [AP[np.nanargmax(N[i])] for i in idx]

def J_at(s):
    return J[np.argmin(np.abs(S - s))]

res = {"s_hat": float(s_hat), "ap0_hat": float(a_hat), "s_hat_zscored": float(s_hat_z),
       "boot_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
       "boot_median": float(np.median(boot)), "jackknife": [float(x) for x in jack],
       "per_section_peak_ap": [float(p) for p in peaks],
       "J_rel": {str(s): float(J_at(s) / J.max()) for s in (0.0, 0.1, 0.2, 0.3, 0.35, 0.4)}}
json.dump(res, open(OUT / "spacing_joint_fit.json", "w"), indent=1)
print(json.dumps(res, indent=1))

# ---- Figure 1: per-section curves with the joint fit and the 0.1 mm model ----
fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
for i, ax in enumerate(axes.flat):
    ax.plot(AP, N[i], color="0.2", lw=1.2)
    ax.axvline(a_hat - s_hat * i, color="C0", lw=1.5, label=f"joint fit (s={s_hat:.2f} mm)")
    ax.axvline(a_hat + (s_hat - 0.1) * 2.5 - 0.1 * i, color="C1", ls="--", lw=1.2,
               label="s=0.10 mm, same batch centre")
    ax.plot(peaks[i], np.nanmax(N[i]), "v", color="C3", ms=7, label="per-section peak")
    ax.set_title(names[i]); ax.set_ylabel("gradient NMI" if i % 3 == 0 else "")
    if i >= 3:
        ax.set_xlabel("WHS AP (mm)")
axes.flat[0].legend(fontsize=7, loc="lower right")
fig.suptitle("Scale-consistent gradient-NMI vs AP, per section (coverage >= 80%)")
fig.tight_layout(); fig.savefig(OUT / "figures/figure-01-nmi-curves.png", dpi=130); plt.close(fig)

# ---- Figure 2: spacing evidence side by side ----
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
a1.plot(S, J / J.max(), color="C0", lw=1.5, label="joint NMI profile J(s)/max")
a1.hist(boot, bins=np.arange(-0.2, 0.61, 0.02), weights=np.full(len(boot), 1 / len(boot)) * 3,
        color="C0", alpha=0.25, label="bootstrap s-hat (scaled)")
g = geo["fits"]["3.0"]
a1.axvspan(*g["area_ci"], color="C2", alpha=0.2, label="area-based 95% CI")
a1.axvline(g["area_s"], color="C2", lw=1.5)
for s_ref in (0.1, 0.35):
    a1.axvline(s_ref, color="0.4", ls=":", lw=1)
a1.set_xlabel("section spacing s (mm)"); a1.set_ylabel("relative score")
a1.legend(fontsize=7); a1.set_title("Spacing: image fit vs tissue-area fit")

ap_atl = np.array(geo["atlas_ap"]); lnA = np.array(geo["atlas_lnA"])
area = np.array(geo["hist_area_px"]); rel = area / area[0]
a2.plot(idx, rel, "ko", label="histology tissue area / s000")
for s_ref, c in ((0.1, "C1"), (0.2, "C4"), (0.35, "C3")):
    pred = np.exp(np.interp(3.0 - s_ref * idx, ap_atl, lnA) - np.interp(3.0, ap_atl, lnA))
    a2.plot(idx, pred, "-", color=c, label=f"atlas-predicted, s={s_ref} mm")
a2.set_xticks(idx, [n[-4:] for n in names]); a2.set_ylabel("relative area")
a2.legend(fontsize=7); a2.set_title("Tissue area across sections (s000 at AP +3.0)")
fig.tight_layout(); fig.savefig(OUT / "figures/figure-02-spacing-evidence.png", dpi=130); plt.close(fig)
print("figures written")

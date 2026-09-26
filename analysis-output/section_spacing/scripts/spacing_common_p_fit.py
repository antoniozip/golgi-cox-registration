"""Joint image fit with ONE pixel size for all sections (physical constraint:
same slide, same scanner). Score J(AP0, s, p) = sum_i NMI_i(AP0 - s*i; p),
coverage >= 80%; s profiled over (AP0, p); section-level bootstrap B=1000.
Also: tissue areas predicted by the best (AP0, s, p) vs measured."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SP = Path(sys.argv[1]); OUT = Path(sys.argv[2])
tags = [f"s00{i}" for i in range(6)]
G = [json.load(open(SP / f"ap_p_grid_{t}.json")) for t in tags]
P = np.array(G[0]["p_grid"]); AP = np.array(G[0]["ap_grid"])
N = np.array([np.where(np.array(g["cov"]) >= 0.8, g["nmi"], np.nan) for g in G])  # (6, p, ap)
geo = json.load(open(OUT / "spacing_geometry.json"))
S = np.round(np.arange(-0.1, 0.501, 0.01), 3)
A0 = np.round(np.arange(1.0, 4.401, 0.02), 3)
idx = np.arange(6)


def fit(rows):
    """returns J(s) profiled over (AP0, p) and the argmax (AP0, p) per s."""
    Js, arg = np.full(len(S), -np.inf), [None] * len(S)
    for js, s in enumerate(S):
        for jp, p in enumerate(P):
            tot = np.zeros(len(A0))
            for i in rows:
                y = N[i, jp]
                ok = np.isfinite(y)
                tot += np.interp(A0 - s * i, AP[ok], y[ok], left=np.nan, right=np.nan) \
                    if ok.sum() > 1 else np.nan
            if np.isfinite(tot).any():
                k = np.nanargmax(tot)
                if tot[k] > Js[js]:
                    Js[js], arg[js] = tot[k], (float(A0[k]), float(p))
    return Js, arg


J, arg = fit(idx)
jb = int(np.argmax(J)); s_hat, (ap0_hat, p_hat) = float(S[jb]), arg[jb]
rng = np.random.default_rng(0)
boot = np.array([S[np.argmax(fit(rng.choice(idx, 6, replace=True))[0])] for _ in range(1000)])
jack = [float(S[np.argmax(fit(np.delete(idx, k))[0])]) for k in idx]

# areas predicted by the image optimum (common p) vs measured
ap_atl = np.array(geo["atlas_ap"]); lnA = np.array(geo["atlas_lnA"])
atlas_px_um = 1000 * 0.0390625
pred = np.exp(np.interp(ap0_hat - s_hat * idx, ap_atl, lnA)) * (atlas_px_um / p_hat) ** 2
meas = np.array(geo["hist_area_px"])
res = {"s_hat": s_hat, "ap0_hat": ap0_hat, "p_hat_um": p_hat,
       "boot_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
       "boot_median": float(np.median(boot)), "jackknife": jack,
       "J_rel": {f"{s:.2f}": float(J[np.argmin(np.abs(S - s))] / J.max())
                 for s in (0.0, 0.1, 0.15, 0.2, 0.3, 0.4)},
       "area_pred_over_meas": (pred / meas).round(3).tolist()}
json.dump(res, open(OUT / "spacing_common_p_fit.json", "w"), indent=1)
print(json.dumps(res, indent=1))

fig, ax = plt.subplots(figsize=(7, 4.3))
ax.plot(S, J / J.max(), color="C0", lw=1.6, label="image fit, common pixel size")
ax.hist(boot, bins=np.arange(-0.1, 0.51, 0.02), weights=np.full(len(boot), 3 / len(boot)),
        color="C0", alpha=0.25, label="bootstrap s-hat (scaled)")
g = geo["fits"]["3.0"]
ax.axvspan(*g["area_ci"], color="C2", alpha=0.2, label="tissue-area 95% CI")
fp = json.load(open(OUT / "spacing_joint_fit.json"))
ax.axvline(fp["s_hat"], color="C3", ls="--", lw=1.2, label="per-section-scale fit (invalid)")
ax.axvline(0.1, color="0.4", ls=":", lw=1, label="0.1 mm (100 um consecutive)")
ax.set_xlabel("section spacing s (mm)"); ax.set_ylabel("relative score")
ax.set_title("Section spacing: evidence with one shared pixel size")
ax.legend(fontsize=7); fig.tight_layout()
fig.savefig(OUT / "figures/figure-03-common-pixel-fit.png", dpi=130)
print("figure written")

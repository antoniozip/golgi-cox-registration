"""Summarise an exported axis-review file (from axis_review/axis_review.html) against the hidden fields in axis_review/items_meta.json.
Per stratum (SSp-hl, other cortex, CA1, CA3, DG): rated / skipped counts, share Good / Acceptable / Wrong, share 'no dominant axis', and for the axes you drew the
axial difference from the estimate (median, share within 20 and 35 deg, bootstrap 95% CI over neurons for the median), the failure tags, and the animal spread.
Usage: python 30_axis_review_summary.py path/to/axis_review_scores_*.json   (writes axis_review_summary.txt next to this script)"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).parent


def boot_median(x: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed); m = np.median(rng.choice(x, (n, len(x))), axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main(path: str) -> None:
    S = pd.DataFrame(json.load(open(path))["items"]); M = pd.DataFrame(json.load(open(HERE / "axis_review" / "items_meta.json")))
    D = S.merge(M, on="id"); D = D[D.status.notna() | D.rating.notna()]
    out = [f"{path}\n{len(D)} of {len(S)} neurons scored; modes {D['mode'].value_counts().to_dict()}"]
    rows = []
    for st, g in D.groupby("stratum"):
        d = g[g.status == "axis"]; e = d.err_deg.dropna().to_numpy(); r = g.rating.dropna()
        lo, hi = boot_median(e) if len(e) >= 5 else (np.nan, np.nan)
        rows.append(dict(stratum=st, scored=len(g), skipped=int((g.status == "skip").sum()), no_axis=int((g.status == "none").sum()), drawn=len(e),
                         good=int((r == 1).sum()), acceptable=int((r == 2).sum()), wrong=int((r == 3).sum()),
                         med_err=np.median(e) if len(e) else np.nan, ci_lo=lo, ci_hi=hi, within20=(e <= 20).mean() if len(e) else np.nan, within35=(e <= 35).mean() if len(e) else np.nan))
    T = pd.DataFrame(rows); out.append(T.round(2).to_string(index=False))
    e = D[D.status == "axis"].err_deg.dropna().to_numpy()
    if len(e):
        lo, hi = boot_median(e); out.append(f"\nall strata, drawn axes n={len(e)}: median difference {np.median(e):.1f} deg [{lo:.1f}, {hi:.1f}]; within 20 deg {np.mean(e <= 20):.2f}; within 35 deg {np.mean(e <= 35):.2f}")
        out.append(f"(for scale: two independent random axes differ by 45 deg on average, median 45)")
    c = D.causes.explode().dropna(); out.append("\nfailure tags (any rating):\n" + c.value_counts().to_string() if len(c) else "\nno failure tags")
    w = D[D.rating == 3]
    if len(w):
        out.append("\nwrong ratings by tag and stratum:\n" + w.explode("causes").groupby(["stratum", "causes"], dropna=False).size().unstack(0, fill_value=0).to_string())
    out.append("\nanimals contributing: %d; sections: %d" % (D.animal.nunique(), D.section.nunique()))
    txt = "\n".join(out); print(txt); (HERE / "axis_review_summary.txt").write_text(txt + "\n")


if __name__ == "__main__":
    main(sys.argv[1])

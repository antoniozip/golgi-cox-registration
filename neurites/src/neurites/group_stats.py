# neurites/src/neurites/group_stats.py
"""Case-vs-control comparison with the animal as the replication unit."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def animal_means(parcels: pd.DataFrame, metric: str, min_n: int = 10) -> pd.DataFrame:
    """Per (model, parcel, animal): mean of the section values that have >= min_n oriented neurons."""
    d = parcels[parcels.n_orient >= min_n]
    return d.groupby(["model", "parcel_id", "animal", "role"], as_index=False)[metric].mean()


def compare_arms(means: pd.DataFrame, metric: str, min_animals: int = 3) -> pd.DataFrame:
    rows = []
    for (model, pid), g in means.groupby(["model", "parcel_id"]):
        a = g[g.role == "case"][metric].to_numpy()
        b = g[g.role == "control"][metric].to_numpy()
        p = (stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
             if min(len(a), len(b)) >= min_animals else np.nan)
        rows.append({"model": model, "parcel_id": pid, "n_case": len(a), "n_control": len(b),
                     "mean_case": a.mean() if len(a) else np.nan,
                     "mean_control": b.mean() if len(b) else np.nan, "p": p})
    out = pd.DataFrame(rows)
    out["diff"] = out.mean_case - out.mean_control
    return out


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN entries stay NaN)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    order = np.argsort(q)
    ranked = q[order] * len(q) / (np.arange(len(q)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(q)
    adj[order] = np.minimum(ranked, 1.0)
    out[ok] = adj
    return out


def assert_roles_resolved(conflicts: pd.DataFrame, table: dict) -> None:
    open_ = [a for a in conflicts.animal if a not in table]
    if open_:
        raise ValueError(f"animals with conflicting roles not in config/animals.yaml: {open_}")

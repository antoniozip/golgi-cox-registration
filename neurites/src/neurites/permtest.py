"""Exact two-sided permutation test on animal means, with a bootstrap interval and effect size."""
from __future__ import annotations

from itertools import combinations

import numpy as np

MIN_ANIMALS = 3


def exact_perm_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided p of the difference of means over all ways of relabelling the pooled animals."""
    x = np.r_[a, b]
    idx = np.array(list(combinations(range(len(x)), len(a))))
    s = x[idx].sum(1)
    diffs = s / len(a) - (x.sum() - s) / len(b)
    return float(np.mean(np.abs(diffs) >= abs(a.mean() - b.mean()) - 1e-12))


def compare_arms_exact(case: np.ndarray, ctrl: np.ndarray, nboot: int = 3000, seed: int = 0) -> dict:
    """Case minus control: difference, bootstrap 95 % CI, Hedges-style g (pooled SD) and exact p.

    With fewer than MIN_ANIMALS animals in an arm only the counts are returned."""
    out = {"n_case": len(case), "n_ctrl": len(ctrl)}
    if min(len(case), len(ctrl)) < MIN_ANIMALS:
        return out
    rng = np.random.default_rng(seed)
    sp = np.sqrt(((len(case) - 1) * case.var(ddof=1) + (len(ctrl) - 1) * ctrl.var(ddof=1))
                 / (len(case) + len(ctrl) - 2))
    boot = rng.choice(case, (nboot, len(case))).mean(1) - rng.choice(ctrl, (nboot, len(ctrl))).mean(1)
    diff = case.mean() - ctrl.mean()
    return out | {"mean_case": case.mean(), "mean_ctrl": ctrl.mean(), "diff": diff,
                  "ci_lo": float(np.percentile(boot, 2.5)), "ci_hi": float(np.percentile(boot, 97.5)),
                  "g": diff / sp if sp > 0 else float("nan"), "p": exact_perm_p(case, ctrl)}

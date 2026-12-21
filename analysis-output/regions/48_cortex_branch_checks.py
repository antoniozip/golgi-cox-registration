"""Post hoc checks of the cortex-wide branch tests (script 47).

1. Pia reference in the orbital areas: share of neurons whose pia axis is near horizontal (> 60 deg from the image
   vertical, i.e. the medial wall), and the arbor angle to that axis against its angle to the image vertical.
2. The tests again without the areas that are weakly sampled (most neurons fail the thickness filter) or have a wrong pia
   reference, with BH over the remaining areas.
Writes lateral_branches_cortex_checks.txt. Run from neurites/:
    uv run python ../analysis-output/regions/48_cortex_branch_checks.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from neurites.group_stats import bh_adjust

HERE = Path(__file__).resolve().parent
KEY = ["tile_iy", "tile_ix", "soma_id"]
AXIS_AREAS = ["Cg1", "M1", "orbital medial", "orbital ventral", "orbital ventrolateral", "orbital lateral",
              "orbital dorsolateral", "frontal association"]
THIN = ["RSC granular", "insular agranular posterior", "orbital medial", "orbital ventrolateral"]
WRONG_AXIS = ["orbital ventral", "orbital ventrolateral"]
WEAK = sorted({*THIN, *WRONG_AXIS})


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def from_vertical(deg: pd.Series) -> pd.Series:
    """Axial angle (0-90) to the image vertical; section angles have 0 = vertical, 90 = horizontal."""
    return np.minimum(deg % 180, 180 - deg % 180)


def axis_check(R: pd.DataFrame, neur: Path) -> pd.DataFrame:
    parts = []
    for sec, d in R[R.region.isin(AXIS_AREAS)].groupby("section"):
        n = pd.read_csv(neur / f"{sec}_neurons.csv", usecols=[*KEY, "orient_axis_deg"])
        parts.append(d.merge(n, on=KEY, how="left", validate="1:1"))
    D = pd.concat(parts)
    D = D.assign(pia_horizontal=from_vertical(D.pia_axis_deg) > 60, theta_to_pia=D.theta_stored,
                 arbor_to_vertical=from_vertical(D.orient_axis_deg))
    cols = ["pia_horizontal", "theta_to_pia", "arbor_to_vertical"]
    return D.groupby(["region", "animal"])[cols].mean().groupby("region").mean().reindex(AXIS_AREAS)


def without(Z: pd.DataFrame, drop: list[str]) -> pd.DataFrame:
    """Family counts with BH over the remaining areas."""
    t = Z[Z.p.notna() & ~Z.region.isin(drop)]
    rows = [{"family": f, "model": m, "tests": len(d), "raw_lt05": int((d.p < .05).sum()), "min_p": d.p.min(),
             "min_bh": bh_adjust(d.p.to_numpy()).min()} for (f, m), d in t.groupby(["family", "model"])]
    return pd.DataFrame(rows)


def main() -> None:
    S, X = _load("lateral_branches_41", "41_lateral_branches.py"), _load("cortex_47", "47_lateral_branches_cortex.py")
    R = pd.read_csv(X.NEURONS).assign(region=lambda d: d.parcel_id.map(X.AREAS))
    Z = pd.read_csv(HERE / "lateral_branches_cortex_tests.csv")
    text = "\n".join(["== pia reference (mean of animal means) ==", axis_check(R, S.NEUR).round(2).to_string(), "",
                      f"== tests without {', '.join(WEAK)} ==", without(Z, WEAK).round(3).to_string(index=False)])
    (HERE / "lateral_branches_cortex_checks.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()

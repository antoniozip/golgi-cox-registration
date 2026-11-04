# neurites/src/neurites/coverage.py
"""How far each slide of the archive has come; the only definition of 'covered'."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def section_status(name: str, v4: Path) -> str:
    if not (v4 / "reports" / f"{name}_report.json").exists():
        return "missing"
    manifest = v4 / "neurites" / name / "manifest.json"
    if not manifest.exists():
        return "registered"
    return "complete" if json.load(open(manifest)).get("status") == "complete" else "neurites_partial"


def coverage(inv: pd.DataFrame, groups_dir: Path, slices_dir: Path, v4: Path,
             exclude: set[str], exclude_groups: set[str] = frozenset()) -> pd.DataFrame:
    """One row per slide that is in scope (not in `exclude`, folder not in `exclude_groups`)."""
    rows = []
    for r in inv.itertuples():
        if r.slide in exclude or r.group_dir in exclude_groups:
            continue
        names = sorted(p.stem for p in (groups_dir / r.group_dir / r.slide / "brainreg_input").glob("*.tif"))
        status = [section_status(n, v4) for n in names]
        rows.append({"slide": r.slide, "group_dir": r.group_dir, "n_tiffs": len(names),
                     "n_staged": r.n_staged, "n_registered": sum(s != "missing" for s in status),
                     "n_complete": sum(s == "complete" for s in status),
                     "ok": len(names) > 0 and all(s == "complete" for s in status)})
    return pd.DataFrame(rows)

# neurites/src/neurites/inventory.py
"""Inventory of the slide archive: which slides exist, whose they are, how far along."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_NAME = re.compile(
    r"^(?P<animal>\d+)_(?P<model>[A-Za-z]+?)(?P<flag>veh|sham)?(?:_(?P<flag2>sham))?"
    r"_[Vv]etrino(?P<slide_no>\d+)(?P<suffix>.*)$", re.IGNORECASE)


def parse_slide(stem: str) -> dict:
    """Animal, model, arm role and slide number of a slide stem such as
    '12_MIAveh_vetrino3' or '5_MIA_Sham_Vetrino7'. The role comes from the name only."""
    m = _NAME.match(stem)
    if m is None:
        raise ValueError(f"not a slide name: {stem!r}")
    control = bool(m["flag"] or m["flag2"])
    return {"animal": m["animal"], "model": m["model"].upper(),
            "role": "control" if control else "case",
            "slide_no": int(m["slide_no"]), "suffix": m["suffix"]}


def build_inventory(groups_dir: Path, slices_dir: Path) -> pd.DataFrame:
    """One row per slide CZI under groups_dir/<folder>/ with its parsed name, the number of
    brainreg_input TIFFs and the number already staged under slices_dir/<folder>/."""
    rows = []
    for czi in sorted(groups_dir.glob("*/*.czi")):
        info = parse_slide(czi.stem)
        n_tiffs = len(list((czi.with_suffix("") / "brainreg_input").glob("*.tif")))
        n_staged = len(list(slices_dir.glob(f"*/{czi.stem}_s*.tif")))
        rows.append({"group_dir": czi.parent.name, "slide": czi.stem,
                     "czi_gb": czi.stat().st_size / 1e9, **info,
                     "n_tiffs": n_tiffs, "n_staged": n_staged})
    return pd.DataFrame(rows)


def role_conflicts(inv: pd.DataFrame) -> pd.DataFrame:
    """(animal, model) pairs whose slides disagree on role: filing or naming errors to resolve."""
    roles = inv.groupby(["animal", "model"]).role.agg(lambda r: sorted(set(r)))
    return roles[roles.map(len) > 1].rename("roles").reset_index()

# neurites/src/neurites/conditions.py
"""Which model and arm each animal belongs to (the approved table beats file names)."""
from __future__ import annotations

from pathlib import Path

import yaml

from neurites.inventory import parse_slide

ROLES = ("case", "control")


def load_conditions(path: Path) -> dict[str, dict]:
    with open(path) as f:
        animals = (yaml.safe_load(f) or {}).get("animals") or {}
    for animal, rec in animals.items():
        if rec.get("role") not in ROLES:
            raise ValueError(f"animal {animal}: role must be one of {ROLES}, got {rec.get('role')!r}")
    return {str(a): {"model": r["model"], "role": r["role"]} for a, r in animals.items()}


def section_condition(name: str, table: dict[str, dict]) -> tuple[str, str, str]:
    """(animal, model, role) of a section name '<slide>_sNNN'; the table overrides the name."""
    info = parse_slide(name.rsplit("_s", 1)[0])
    rec = table.get(info["animal"])
    if rec is not None:
        return info["animal"], rec["model"], rec["role"]
    return info["animal"], info["model"], info["role"]


def arm_label(model: str, role: str) -> str:
    if model == "MIA":
        return "MIA" if role == "case" else "Sham"
    return model if role == "case" else f"{model}-ctrl"

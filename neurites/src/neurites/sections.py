"""The registered sections (slices/<group>/<name>.tif minus exclude_slices)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from neurites.config import REPO_ROOT


@dataclass(frozen=True)
class Section:
    name: str
    series: str
    index: int
    group: str
    tiff_path: Path


def series_of(name: str) -> tuple[str, int]:
    """('<series>', section index) of '<series>_sNNN' (a series = one slide)."""
    series, idx = name.rsplit("_s", 1)
    return series, int(idx)


def list_sections(repo_root: Path = REPO_ROOT) -> list[Section]:
    with open(repo_root / "config_v4.yaml") as f:
        drop = set(yaml.safe_load(f).get("exclude_slices") or [])
    out: list[Section] = []
    for p in sorted((repo_root / "slices").glob("*/*.tif")):
        series, idx = series_of(p.stem)
        if p.stem in drop or series in drop:
            continue
        out.append(Section(p.stem, series, idx, p.parent.name, p))
    return out

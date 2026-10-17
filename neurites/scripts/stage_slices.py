# neurites/scripts/stage_slices.py
"""Copy each slide's brainreg_input TIFFs into slices/<arm folder>/ (same names, byte-identical).
Existing files of the same size are left alone; a file of a different size aborts."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from neurites.conditions import load_conditions, section_condition
from neurites.config import REPO_ROOT, load_config
from neurites.inventory import build_inventory

_CONTROL_FOLDER = {"MIA": "Veh_MIA", "BTZ": "BTZ_veh", "SNL": "SNL_sham",
                   "CCI": "CCIsham", "SNI": "SNI_sham"}


def target_folder(model: str, role: str) -> str:
    return model if role == "case" else _CONTROL_FOLDER[model]


def stage(inv, groups_dir: Path, slices_dir: Path, table: dict, exclude: set[str]) -> list[Path]:
    copied: list[Path] = []
    for row in inv.itertuples():
        if row.slide in exclude or row.n_tiffs == 0:
            continue
        for src in sorted((groups_dir / row.group_dir / row.slide / "brainreg_input").glob("*.tif")):
            _, model, role = section_condition(src.stem, table)
            dst = slices_dir / target_folder(model, role) / src.name
            if dst.exists():
                if dst.stat().st_size != src.stat().st_size:
                    raise RuntimeError(f"{dst} differs in size from {src}")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            if dst.stat().st_size != src.stat().st_size:
                raise RuntimeError(f"{dst} differs in size from {src} after copy")
            copied.append(dst)
    return copied


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="only these models, e.g. BTZ SNL")
    args = ap.parse_args()
    cfg = load_config()
    groups, slices = Path(cfg.io.groups_dir), REPO_ROOT / "slices"
    exclude = set(yaml.safe_load(open(REPO_ROOT / "config_v4.yaml")).get("exclude_slices") or [])
    table = load_conditions(REPO_ROOT / "config" / "animals.yaml")
    inv = build_inventory(groups, slices)
    if args.models:
        inv = inv[inv.model.isin([m.upper() for m in args.models])]
    done = stage(inv, groups, slices, table, exclude)
    print(f"staged {len(done)} new TIFFs")


if __name__ == "__main__":
    main()

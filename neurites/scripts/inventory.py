# neurites/scripts/inventory.py
"""Write analysis-output/inventory/archive_inventory.csv and print totals and role conflicts."""
from __future__ import annotations

from pathlib import Path

from neurites.config import REPO_ROOT, load_config
from neurites.inventory import build_inventory, role_conflicts


def main() -> None:
    cfg = load_config()
    inv = build_inventory(Path(cfg.io.groups_dir), REPO_ROOT / "slices")
    out = REPO_ROOT / "analysis-output" / "inventory"
    out.mkdir(parents=True, exist_ok=True)
    inv.to_csv(out / "archive_inventory.csv", index=False)
    print(inv.groupby("group_dir").agg(slides=("slide", "count"), tiffs=("n_tiffs", "sum"),
                                       staged=("n_staged", "sum"), czi_gb=("czi_gb", "sum")).round(1))
    conflicts = role_conflicts(inv)
    print("\nrole conflicts (resolve in config/animals.yaml):")
    print(conflicts.to_string(index=False) if len(conflicts) else "  none")


if __name__ == "__main__":
    main()

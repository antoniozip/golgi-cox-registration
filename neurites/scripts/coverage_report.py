# neurites/scripts/coverage_report.py
"""Print per-folder coverage and exit 1 unless every non-excluded slide is complete.
Slides without TIFFs count as not covered; folders in `exclude_groups` of config_v4.yaml are out of scope."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

from neurites.config import REPO_ROOT, load_config
from neurites.coverage import coverage
from neurites.inventory import build_inventory


def main() -> int:
    groups, slices = Path(load_config().io.groups_dir), REPO_ROOT / "slices"
    conf = yaml.safe_load(open(REPO_ROOT / "config_v4.yaml"))
    exclude = set(conf.get("exclude_slices") or [])
    exclude_groups = set(conf.get("exclude_groups") or [])
    cov = coverage(build_inventory(groups, slices), groups, slices, REPO_ROOT / "v4", exclude,
                   exclude_groups)
    by = cov.groupby("group_dir").agg(slides=("slide", "count"), sections=("n_tiffs", "sum"),
                                      registered=("n_registered", "sum"),
                                      complete=("n_complete", "sum"), slides_ok=("ok", "sum"))
    print(by.to_string())
    todo = cov[~cov.ok]
    print(f"\n{len(todo)} of {len(cov)} slides not complete")
    print(todo[["slide", "n_tiffs", "n_registered", "n_complete"]].head(40).to_string(index=False))
    return 0 if todo.empty else 1


if __name__ == "__main__":
    sys.exit(main())

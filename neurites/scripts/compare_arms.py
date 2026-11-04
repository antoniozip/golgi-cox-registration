"""Case-vs-control comparison per model and parcel, with the animal as the replication unit.

Rebuilds v4/neurites/parcel_stats_all.csv from the *_parcels.csv files (so it carries the model and
role columns), refuses to run while an animal with conflicting slide names is missing from
config/animals.yaml, and writes v4/neurites/arm_comparison.csv. Models with fewer than 3 animals in
an arm get p = NaN and are printed as descriptive only."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from neurites.aggregate import collect_parcel_tables
from neurites.config import REPO_ROOT, load_config
from neurites.conditions import load_conditions
from neurites.group_stats import animal_means, assert_roles_resolved, bh_adjust, compare_arms
from neurites.inventory import build_inventory, role_conflicts

METRICS = ("frac_orthogonal", "frac_parallel")


def main() -> None:
    cfg = load_config()
    table = load_conditions(REPO_ROOT / "config" / "animals.yaml")
    inv = build_inventory(Path(cfg.io.groups_dir), REPO_ROOT / "slices")
    assert_roles_resolved(role_conflicts(inv[inv.model != "SNI"]), table)
    out_root = REPO_ROOT / "v4" / "neurites"
    parcels = collect_parcel_tables(out_root)
    results = []
    for metric in METRICS:
        res = compare_arms(animal_means(parcels, metric), metric)
        res["metric"] = metric
        res["p_bh"] = res.groupby("model").p.transform(lambda s: bh_adjust(s.to_numpy()))
        results.append(res)
    allres = pd.concat(results, ignore_index=True)
    allres.to_csv(out_root / "arm_comparison.csv", index=False)
    arms = allres.groupby("model").agg(case=("n_case", "max"), control=("n_control", "max"))
    print("animals per arm (max over parcels):")
    print(arms.to_string())
    print("\ndescriptive only (fewer than 3 animals in an arm):",
          sorted(arms[(arms.case < 3) | (arms.control < 3)].index.tolist()) or "none")
    sig = allres[allres.p_bh < 0.05]
    print(f"\n{len(sig)} parcel/metric tests with BH-adjusted p < 0.05")
    print(sig.sort_values("p_bh").head(20).to_string(index=False))


if __name__ == "__main__":
    main()

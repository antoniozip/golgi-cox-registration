#!/usr/bin/env python3
"""Level-prior check for the AP of a wave's new slides (Task 5 rule, saved as a script).

Slides 1-3 take the animal-3 level prior only where estimate_series_ap agrees within 0.5 mm;
slides 4-7 take the prior unvalidated (checked later by registration Dice); slide numbers
above 7 and the animals with another cutting scheme are held (added to exclude_slices).

usage: python level_check.py --groups BTZ BTZ_veh [--write-config]
Rows replace same-slide rows in analysis-output/series_ap/level_check.csv.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
TOL_MM = 0.5
OTHER_SCHEME_ANIMALS = {17, 18}   # sectioned differently from animal 3 (wave 1)


def decide(slide_no, est, prior, animal) -> tuple[str, float | None]:
    if animal in OTHER_SCHEME_ANIMALS:
        return "hold_other_cutting_scheme", None
    if prior is None:
        return "hold_no_level_prior", None
    if slide_no >= 4:
        return "accept_prior_posterior_unvalidated", prior
    if est is None:
        return "hold_no_estimate", None
    if abs(prior - est) <= TOL_MM:
        return "accept_prior_est_agrees", prior
    return "hold_est_disagrees", None


def build(groups: list[str]) -> pd.DataFrame:
    cfg = yaml.safe_load(open(ROOT / "config_v4.yaml"))
    excl = set(cfg["exclude_slices"])
    est = json.load(open(ROOT / "analysis-output/series_ap/series_ap.json"))["series"]
    prior = pd.read_csv(ROOT / "analysis-output/series_ap/level_prior.csv").set_index("slide_no").prior_first_ap_mm
    inv = pd.read_csv(ROOT / "analysis-output/inventory/archive_inventory.csv")
    inv = inv[inv.group_dir.isin(groups) & (inv.n_tiffs > 0) & inv.suffix.isna()]
    rows = []
    for r in inv.itertuples():
        if r.slide in excl:
            continue
        e = est.get(r.slide, {})
        p = prior.get(r.slide_no)
        diff = None if p is None or e.get("ap_s000_mm") is None else abs(p - e["ap_s000_mm"])
        dec, wr = decide(int(r.slide_no), e.get("ap_s000_mm"), None if p is None else float(p), int(r.animal))
        rows.append(dict(slide=r.slide, group_dir=r.group_dir, animal=r.animal, slide_no=r.slide_no, n=r.n_tiffs,
                         registered=False, config="", prior=p, est=e.get("ap_s000_mm"), conf=e.get("confidence_ratio"),
                         est_n=e.get("n_sections"), diff=diff, decision=dec, write_ap=wr))
    return pd.DataFrame(rows)


def write_config(df: pd.DataFrame, label: str) -> None:
    p = ROOT / "config_v4.yaml"
    txt = p.read_text()
    acc = df[df.write_ap.notna()].sort_values("slide")
    held = df[df.write_ap.isna()].sort_values("slide")
    ap_block = f"    # {label}: level prior from the animal-3 table (rule in analysis-output/waves/level_check.py)\n" + \
        "".join(f"    {r.slide}: {r.write_ap}\n" for r in acc.itertuples())
    ex_block = f"  # {label} slides without an established AP prior (estimate disagrees > 0.5 mm, slide number > 7):\n" + \
        "".join(f"  - {r.slide}\n" for r in held.itertuples())
    anchor_ap = "  slice_spacing_mm:"
    anchor_ex = "\n# Archive folders (groups/<name>) that are out of scope"
    assert txt.count(anchor_ap) == 1 and txt.count(anchor_ex) == 1
    txt = txt.replace(anchor_ap, ap_block + anchor_ap).replace(anchor_ex, ex_block.rstrip("\n") + "\n" + anchor_ex)
    p.write_text(txt)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", required=True)
    ap.add_argument("--label", default=None)
    ap.add_argument("--write-config", action="store_true")
    a = ap.parse_args()
    df = build(a.groups)
    out = ROOT / "analysis-output/series_ap/level_check.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    old = old[~old.slide.isin(df.slide)] if len(old) else old
    pd.concat([old, df], ignore_index=True).to_csv(out, index=False)
    print(df.decision.value_counts().to_string())
    if a.write_config:
        write_config(df, a.label or "/".join(a.groups))


if __name__ == "__main__":
    main()

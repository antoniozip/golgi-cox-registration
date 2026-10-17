"""Per-parcel statistics of neuron direction relative to the pia.

Two estimators sit side by side: the package's pia-relative vector angle (0-180 deg,
signed toward/away) and the local arbor orientation (axial deviation 0-90 deg from the
pia normal: 0 = orthogonal to the cortical surface, 90 = parallel)."""
from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from neurites.conditions import section_condition
from neurites.config import REPO_ROOT, NeuritesConfig
from neurites.sections import series_of

ORTHOGONAL_DEG = 30.0                   # deviation below this: orthogonal to the surface
PARALLEL_DEG = 60.0                     # deviation above this: parallel to the surface
STAT_COLUMNS = ["parcel_id", "n_neurons", "n_angle", "mean_angle_deg", "sd_angle_deg",
                "mean_cos", "frac_toward", "frac_away", "mean_length_um",
                "median_length_um", "mean_depth_um", "frac_near_boundary",
                "n_orient", "mean_orient_dev_deg", "median_orient_dev_deg",
                "frac_orthogonal", "frac_parallel", "mean_orient_coherence"]


def parcel_stats(neurons: pd.DataFrame, min_n: int) -> pd.DataFrame:
    """One row per parcel_id > 0. n_neurons counts every neuron; the package-angle
    statistics use neurons with a valid angle, the orientation statistics those with a
    valid orient_dev_deg; each block is NaN when its count is below min_n."""
    rows = []
    nan = float("nan")
    for pid, g in neurons[neurons["parcel_id"] > 0].groupby("parcel_id"):
        valid = g[g["rel_angle_deg"].notna()]
        ang = valid["rel_angle_deg"].to_numpy(float)
        ok = ang.size >= min_n
        ov = g[g["orient_dev_deg"].notna()]
        dev = ov["orient_dev_deg"].to_numpy(float)
        ok_o = dev.size >= min_n
        rows.append({
            "parcel_id": int(pid), "n_neurons": int(len(g)), "n_angle": int(ang.size),
            "mean_angle_deg": float(ang.mean()) if ok else nan,
            "sd_angle_deg": float(ang.std(ddof=1)) if ok else nan,
            "mean_cos": float(np.cos(np.deg2rad(ang)).mean()) if ok else nan,
            "frac_toward": float((ang < 45).mean()) if ok else nan,
            "frac_away": float((ang > 135).mean()) if ok else nan,
            "mean_length_um": float(valid["length_um"].mean()) if ok else nan,
            "median_length_um": float(valid["length_um"].median()) if ok else nan,
            "mean_depth_um": float(valid["depth_um"].mean()) if ok else nan,
            "frac_near_boundary": float(g["near_boundary"].astype(bool).mean()),
            "n_orient": int(dev.size),
            "mean_orient_dev_deg": float(dev.mean()) if ok_o else nan,
            "median_orient_dev_deg": float(np.median(dev)) if ok_o else nan,
            "frac_orthogonal": float((dev < ORTHOGONAL_DEG).mean()) if ok_o else nan,
            "frac_parallel": float((dev > PARALLEL_DEG).mean()) if ok_o else nan,
            "mean_orient_coherence": float(ov["orient_coherence"].mean()) if ok_o else nan,
        })
    return pd.DataFrame(rows, columns=STAT_COLUMNS)


def _parcel_names(name: str, repo_root: Path) -> dict[int, str]:
    p = repo_root / "v4" / "parcels" / f"{name}_parcels.csv"
    if not p.exists():
        return {}
    with open(p, newline="") as fh:
        return {int(r["label_id"]): r["name"] for r in csv.DictReader(fh)}


def write_section_tables(name: str, cfg: NeuritesConfig,
                         repo_root: Path = REPO_ROOT) -> Path:
    """<out_dir>/<name>_neurons.csv -> <out_dir>/<name>_parcels.csv (with parcel_name)."""
    out_dir = repo_root / cfg.io.out_dir
    neurons = pd.read_csv(out_dir / f"{name}_neurons.csv")
    stats = parcel_stats(neurons, cfg.stats.min_neurons)
    stats.insert(1, "parcel_name", stats["parcel_id"].map(_parcel_names(name, repo_root)))
    out = out_dir / f"{name}_parcels.csv"
    stats.to_csv(out, index=False)
    return out


@lru_cache(maxsize=1)
def _conditions() -> dict:
    from neurites.conditions import load_conditions
    path = REPO_ROOT / "config" / "animals.yaml"
    return load_conditions(path) if path.exists() else {}


def animal_group(name: str) -> tuple[str, str]:
    """('<animal>', arm label) from a section name; 'MIA'/'Sham' for the MIA batch."""
    from neurites.conditions import arm_label, section_condition
    animal, model, role = section_condition(name, _conditions())
    return animal, arm_label(model, role)


def collect_parcel_tables(out_root: Path) -> pd.DataFrame:
    """Concatenate every *_parcels.csv with section/series/animal/group columns and
    write parcel_stats_all.csv next to them."""
    frames = []
    for p in sorted(out_root.glob("*_parcels.csv")):
        name = p.name[: -len("_parcels.csv")]
        df = pd.read_csv(p)
        animal, group = animal_group(name)
        _, model, role = section_condition(name, _conditions())
        df.insert(0, "section", name)
        df.insert(1, "series", series_of(name)[0])
        df.insert(2, "animal", animal)
        df.insert(3, "group", group)
        df.insert(4, "model", model)
        df.insert(5, "role", role)
        frames.append(df)
    allp = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    allp.to_csv(out_root / "parcel_stats_all.csv", index=False)
    return allp

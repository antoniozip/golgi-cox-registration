"""Typed configuration of the neurite pipeline (config_v4.yaml, key ``neurites``)."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class IoCfg:
    groups_dir: str = ("/media/antonio/b65e2f77-6df8-48ef-b1e2-ba6ea4b4fbfb/"
                       "slides_prin_pnrr2022_Golgi/groups")
    scale: float = 0.5                      # read scale (0.5 -> 0.694 um/px)
    z_workers: int = 4                      # threads reading z planes
    out_dir: str = "v4/neurites"
    registration_px_um: float = 6.75870407905835   # pinned registration pixel
    thumb_width: int = 2048                 # scene thumbnail width for mapping
    tiff_downsample: float = 20.0           # registration TIFF = scene / this
    match_min: float = 0.8                  # scene/TIFF footprint IoU below this is flagged


@dataclass(frozen=True)
class TileCfg:
    core_um: float = 1000.0
    halo_um: float = 300.0
    max_somata: int = 500                   # more -> tile flagged


@dataclass(frozen=True)
class SomaCfg:
    min_diam_um: float = 8.0
    max_diam_um: float = 20.0
    dark_thresh: float = 0.55               # darkness above this is stained
    min_planes: int = 2
    max_axis_ratio: float = 3.0


@dataclass(frozen=True)
class NeuriteCfg:
    sigmas_um: tuple[float, ...] = (0.8, 1.6)
    rel_thresh: float = 0.25                # of the 99.5th percentile response
    min_response: float = 0.03              # absolute floor of the ridge response
    min_dark: float = 0.12
    min_component_um: float = 20.0


@dataclass(frozen=True)
class AssignCfg:
    method: str = "geodesic"                # geodesic | flat
    max_arbor_um: float = 300.0


@dataclass(frozen=True)
class PiaCfg:
    atlas_tolerance_um: float = 200.0       # tissue edge counts as pia within this of the atlas surface
    interhemispheric: bool = True           # the medial wall (mirror axis of the labels, fissure walls) is pia too
    max_distance_um: float = 2000.0         # farther from the pia -> angle NaN


@dataclass(frozen=True)
class StatsCfg:
    min_neurons: int = 10
    boundary_um: float = 78.0
    min_area_px: int = 30
    centre_offset_flag_um: float = 15.0
    orient_radius_um: float = 100.0         # local arbor orientation: skeleton within this of the soma
    orient_min_skel_px: int = 20            # fewer skeleton pixels -> orientation NaN


@dataclass(frozen=True)
class NeuritesConfig:
    io: IoCfg = field(default_factory=IoCfg)
    tile: TileCfg = field(default_factory=TileCfg)
    soma: SomaCfg = field(default_factory=SomaCfg)
    neurite: NeuriteCfg = field(default_factory=NeuriteCfg)
    assign: AssignCfg = field(default_factory=AssignCfg)
    pia: PiaCfg = field(default_factory=PiaCfg)
    stats: StatsCfg = field(default_factory=StatsCfg)


def _build(cls: type, data: dict[str, Any] | None) -> Any:
    data = dict(data or {})
    hints = typing.get_type_hints(cls)
    unknown = set(data) - set(hints)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for key, value in data.items():
        hint = hints[key]
        if hint is bool and not isinstance(value, bool):
            raise ValueError(f"{cls.__name__}.{key} must be true or false, got {value!r}")
        if dataclasses.is_dataclass(hint):
            kwargs[key] = _build(hint, value)
        elif isinstance(value, list):
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: Path | None = None) -> NeuritesConfig:
    """Load the ``neurites`` section of config_v4.yaml (defaults if absent)."""
    path = path or REPO_ROOT / "config_v4.yaml"
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    return _build(NeuritesConfig, raw.get("neurites"))


def config_fingerprint(cfg: NeuritesConfig) -> str:
    """Short hash of every setting and the pia algorithm version; stored in the manifest so a resumed run can tell that its
    finished sections were made with other settings."""
    from neurites import pia            # the pia code is part of what a run was made with
    blob = json.dumps({"cfg": dataclasses.asdict(cfg), "pia": pia.ALGORITHM}, sort_keys=True,
                      default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]

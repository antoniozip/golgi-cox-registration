# Neurite directionality per atlas parcel — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** For each of the 68 registered MIA / Sham sections, segment individual Golgi-Cox neurons on the full-resolution CZI scans, measure each neuron's arbor direction relative to the pial surface with `directionality-quantification`, and report per-parcel averages.

**Architecture:** A new package `neurites/` with its own `uv` environment. Per section it streams the CZI scene tile by tile (1 mm core + 300 µm halo, 0.5x downsampled), detects somata in 3D, segments neurites per plane with a ridge filter, assigns neurite voxels to somata by geodesic distance through the 3D mask, flattens non-overlapping neurons into 2D label "layers", runs the package's per-neuron analysis against a section-level pia distance map, and looks up each soma's WHS parcel in the registration's `v4/parcels/<name>_labels.tif`. Everything is resumable per tile and per section.

**Tech Stack:** Python 3.12 (uv), `directionality-quantification==0.5.1` (pins numpy 2.1.3, scikit-image 0.24.0, pandas 2.2.3), `aicspylibczi` 3.3.1, scipy, tifffile, pyyaml, matplotlib, pytest.

**Spec:** `plan/2026-10-12-neurite-directionality-design.md` (see its "Amendments" section: they supersede the spec text where they differ).

## Global Constraints

- Python 3.12 in `neurites/.venv` (`uv`); the registration environment is never modified and the two share data only through files.
- `directionality-quantification` pinned to `==0.5.1`.
- CZI reads: `aicspylibczi` `read_mosaic(region=..., scale_factor=0.5, C=0, Z=z)`; never pass `S` to `read_mosaic` (raises). Region coordinates are absolute (scene bounding box origin + offset).
- Working resolution 0.5x of the 0.347 µm/px scan (0.694 µm/px); z step 5 µm, 20 planes.
- Tiles: core 1000 µm, halo 300 µm; a neuron belongs to the tile whose core contains its soma.
- Somata 8-20 µm across; neuron arbor cap 300 µm geodesic; boundary band 78 µm (`boundary_um` from the registration); parcels with fewer than 10 valid angles report NaN statistics; tiles with more than 500 somata are flagged; sections with more than 2 % failed tiles are flagged.
- Angles: package "Relative angle" = unsigned 0-180°, 0° = arbor toward the pia, 90° tangential, 180° toward the white matter; neurons without a vector (package length 0) get NaN angle but still count.
- Outputs under `v4/neurites/` (git-tracked data directory: add new files with `git add -f`); raw label volumes are never written.
- Code style (user rules): type hints on every function, `@dataclass(frozen=True)` config, `logging` (no `print`), specific exceptions, files 200-400 lines (never > 800), `__all__` in `__init__.py`, Conventional Commits with scope in {data, model, config, trainer, utils, workflow}. Every commit message ends with these two trailer lines: `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_018qaWQvSbhdSnNumgcVFqCy`.
- TDD: write the failing test, watch it fail, implement, watch it pass, commit.
- Tests needing the CZI archive carry `@pytest.mark.data` and run only with `NEURITES_DATA=1`.
- Work happens on branch `feature/neurite-directionality`; do not push or merge without the user's word.

## Review Focus

Failure modes the spec implies but no happy-path test exercises (each is pinned by a test in the task named):

1. A tile whose label image holds exactly one neuron: the package's own CLI loader would treat it as a binary mask and re-label by connected components. We call `regionprops` directly (Task 10).
2. A neuron with symmetric arbors (no net direction): the package reports length 0 and angle 0; this must become NaN and be excluded from angle statistics while still counting toward `n_neurons` (Tasks 10, 12).
3. A tile or section with no somata / no tissue: empty result, no crash, the tile is marked done (Task 11).
4. A section whose pial surface cannot be found (empty target) or whose CZI scene matches its TIFF poorly: clear error, manifest status `failed`, never silent zeros (Tasks 9, 11, 13).
5. A parcel with fewer than 10 neurons with a valid angle: NaN statistics, not a mean of two points (Task 12).
6. A soma exactly on a tile core boundary is counted once (Task 11).

## File Structure

```
neurites/
  pyproject.toml               uv project (own environment)
  README.md                    usage (Task 14)
  src/neurites/
    __init__.py                public API (__all__)
    config.py                  frozen dataclasses + loader for config_v4.yaml `neurites:`
    sections.py                list of registered sections (excludes config_v4 exclude_slices)
    czi_io.py                  CZI slide lookup, scene metadata, gray z-stack reads
    grid.py                    dihedral ops, scene<->TIFF<->working-grid mapping, scene/TIFF fit
    soma.py                    darkness, disk opening, 3D soma detection
    neurite.py                 per-plane ridge segmentation of neurites
    assign.py                  geodesic neurite->soma assignment + flattened-watershed baseline
    layers.py                  flatten 3D neuron labels into non-overlapping 2D layers
    pia.py                     pial surface and distance map on the working grid
    direction.py               directionality-quantification per neuron
    tiling.py                  tile plan, ownership rule, tissue filter
    inputs.py                  per-section inputs (masks, labels, boundary, gridmap, pia map)
    tile.py                    analyse_stack (pure) and process_tile (CZI I/O)
    run_section.py             one section: tiles, manifest, neurons CSV; CLI
    aggregate.py               per-parcel statistics, batch table
    batch.py                   resumable batch runner; CLI
    qa.py                      crop rendering for review (Tasks 6, 8, 14)
  scripts/
    map_scenes.py              scene<->section matching (writes v4/neurites/scene_map.json)
    bench_czi.py               read-speed benchmark
    qa_crops.py                QA crops for checkpoints 2 and 3
    render_review.py           per-section review PNGs (Task 14)
  tests/                       pytest suite
review_gui.py                  modified (Task 14): `--kind neurites`
config_v4.yaml                 modified (Task 1): `neurites:` section
.gitignore                     modified (Task 1)
```

---

## Milestone 1 — environment, CZI access, scene mapping, speed

### Task 1: Scaffold, environment and configuration

**Files:**
- Create: `neurites/pyproject.toml`, `neurites/src/neurites/__init__.py`, `neurites/src/neurites/config.py`, `neurites/tests/conftest.py`, `neurites/tests/test_config.py`
- Modify: `config_v4.yaml` (append section), `.gitignore`

**Interfaces:**
- Produces: `neurites.config.REPO_ROOT: Path`; frozen dataclasses `IoCfg, TileCfg, SomaCfg, NeuriteCfg, AssignCfg, PiaCfg, StatsCfg, NeuritesConfig`; `load_config(path: Path | None = None) -> NeuritesConfig`. Field names are used verbatim by later tasks (see the code below).

- [ ] **Step 1: Create the project files**

`neurites/pyproject.toml`:

```toml
[project]
name = "neurites"
version = "0.1.0"
description = "Neurite directionality per atlas parcel for Golgi-Cox sections"
requires-python = ">=3.12"
dependencies = [
    "directionality-quantification==0.5.1",
    "aicspylibczi>=3.3.1",
    "scipy>=1.14",
    "tifffile",
    "pyyaml",
]

[dependency-groups]
dev = ["pytest>=8"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/neurites"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["data: needs the CZI archive (run with NEURITES_DATA=1)"]
```

`neurites/tests/conftest.py`:

```python
import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("NEURITES_DATA") == "1":
        return
    skip = pytest.mark.skip(reason="needs the CZI archive: set NEURITES_DATA=1")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
```

`.gitignore` — append:

```
# --- neurites ---
neurites/.venv/
.pytest_cache/
*.egg-info/
```

- [ ] **Step 2: Create the environment and check the imports**

Run: `cd neurites && uv sync && uv run python -c "import aicspylibczi, directionality_quantification.process, skimage, scipy, tifffile, yaml; print('ok')"`
Expected: `ok`. If `aicspylibczi` fails to import against numpy 2.1.3, STOP and report to the user (fallback would be another CZI reader; do not downgrade numpy, the package pins it).

- [ ] **Step 3: Write the failing test**

`neurites/tests/test_config.py`:

```python
from pathlib import Path

import pytest

from neurites.config import NeuritesConfig, load_config


def test_defaults_when_section_absent(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text("random_seed: 42\n")
    cfg = load_config(p)
    assert isinstance(cfg, NeuritesConfig)
    assert cfg.io.scale == 0.5
    assert cfg.tile.core_um == 1000.0 and cfg.tile.halo_um == 300.0
    assert cfg.soma.min_diam_um == 8.0 and cfg.soma.max_diam_um == 20.0
    assert cfg.stats.min_neurons == 10


def test_override_and_tuple(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text("neurites:\n  io: {scale: 0.25}\n  neurite: {sigmas_um: [1.0, 2.0]}\n")
    cfg = load_config(p)
    assert cfg.io.scale == 0.25
    assert cfg.neurite.sigmas_um == (1.0, 2.0)
    assert cfg.tile.core_um == 1000.0          # untouched default


def test_unknown_key_rejected(tmp_path: Path):
    p = tmp_path / "c.yaml"
    p.write_text("neurites:\n  soma: {min_diameter: 8}\n")
    with pytest.raises(ValueError, match="min_diameter"):
        load_config(p)


def test_repo_config_has_section():
    cfg = load_config()
    assert cfg.assign.method in ("geodesic", "flat")
```

- [ ] **Step 4: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.config'`.

- [ ] **Step 5: Implement**

`neurites/src/neurites/__init__.py`:

```python
"""Neurite directionality per atlas parcel for Golgi-Cox sections."""
from neurites.config import NeuritesConfig, load_config

__all__ = ["NeuritesConfig", "load_config"]
```

`neurites/src/neurites/config.py`:

```python
"""Typed configuration of the neurite pipeline (config_v4.yaml, key ``neurites``)."""
from __future__ import annotations

import dataclasses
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
    ncc_min: float = 0.6                    # scene/TIFF match below this is flagged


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
    max_distance_um: float = 2000.0         # farther from the pia -> angle NaN


@dataclass(frozen=True)
class StatsCfg:
    min_neurons: int = 10
    boundary_um: float = 78.0
    min_area_px: int = 30
    centre_offset_flag_um: float = 15.0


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
```

`config_v4.yaml` — append at the end:

```yaml

# ── Neurite directionality (neurites/ package, own environment) ──────
# Defaults live in neurites/src/neurites/config.py; keys listed here override.
neurites:
  io:
    scale: 0.5                 # CZI read scale (0.694 um/px)
  tile:
    core_um: 1000.0
    halo_um: 300.0
  assign:
    method: geodesic           # geodesic | flat (flattened-watershed baseline)
    max_arbor_um: 300.0
```

- [ ] **Step 6: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_config.py -v`
Expected: 4 passed. Also run `python3 -c "import yaml; yaml.safe_load(open('config_v4.yaml'))"` from the repo root: no error (the registration pipeline reads this file).

- [ ] **Step 7: Commit**

```bash
git add neurites/pyproject.toml neurites/uv.lock neurites/src neurites/tests config_v4.yaml .gitignore
git commit -m "feat(config): neurites package scaffold and typed config"
```

---

### Task 2: Section list and CZI access

**Files:**
- Create: `neurites/src/neurites/sections.py`, `neurites/src/neurites/czi_io.py`, `neurites/tests/test_sections.py`, `neurites/tests/test_czi_io.py`

**Interfaces:**
- Consumes: `config.REPO_ROOT`, `config.IoCfg`.
- Produces:
  - `Section(name: str, series: str, index: int, group: str, tiff_path: Path)`; `series_of(name: str) -> tuple[str, int]`; `list_sections(repo_root: Path = REPO_ROOT) -> list[Section]`
  - `SceneRef(czi_path: Path, scene: int, x0: int, y0: int, w: int, h: int, um_per_px: float, z_um: float, n_z: int)`
  - `find_slide_czi(groups_dir: Path, series: str) -> Path`; `parse_scaling(root) -> dict[str, float]` (µm per axis id); `scene_ref(czi: CziFile, czi_path: Path, scene: int) -> SceneRef`; `read_gray_stack(czi: CziFile, ref: SceneRef, y0: int, x0: int, h: int, w: int, scale: float, workers: int = 4) -> np.ndarray` (uint8, shape `(z, h', w')`; `y0, x0, h, w` in full-resolution scene pixels relative to the scene origin).

- [ ] **Step 1: Write the failing tests**

`neurites/tests/test_sections.py`:

```python
from pathlib import Path

from neurites.sections import list_sections, series_of


def test_series_of():
    assert series_of("3_MIA_vetrino3_s005") == ("3_MIA_vetrino3", 5)
    assert series_of("5_MIA_Sham_Vetrino7_s000") == ("5_MIA_Sham_Vetrino7", 0)


def test_list_sections_excludes(tmp_path: Path):
    for g, n in (("MIA", "3_MIA_vetrino1_s000"), ("MIA", "3_MIA_vetrino8_s000"),
                 ("Veh_MIA", "5_MIA_Sham_Vetrino1_s001")):
        (tmp_path / "slices" / g).mkdir(parents=True, exist_ok=True)
        (tmp_path / "slices" / g / f"{n}.tif").write_bytes(b"")
    (tmp_path / "config_v4.yaml").write_text("exclude_slices: [3_MIA_vetrino8]\n")
    secs = list_sections(tmp_path)
    assert [s.name for s in secs] == ["3_MIA_vetrino1_s000", "5_MIA_Sham_Vetrino1_s001"] or \
           sorted(s.name for s in secs) == ["3_MIA_vetrino1_s000", "5_MIA_Sham_Vetrino1_s001"]
    assert {s.group for s in secs} == {"MIA", "Veh_MIA"}


def test_repo_has_68_sections():
    from neurites.config import REPO_ROOT
    if not (REPO_ROOT / "slices").exists():
        import pytest
        pytest.skip("no slices/")
    assert len(list_sections()) == 68
```

`neurites/tests/test_czi_io.py`:

```python
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from neurites.config import load_config
from neurites.czi_io import find_slide_czi, parse_scaling


def _touch(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"")


def test_find_slide_czi_prefers_exact_stem(tmp_path: Path):
    _touch(tmp_path / "MIA" / "3_MIA_vetrino4.czi")
    _touch(tmp_path / "MIA" / "3_MIA_vetrino4-001.czi")
    _touch(tmp_path / "MIA" / "5_MIA_Sham_Vetrino1.czi")
    assert find_slide_czi(tmp_path, "3_MIA_vetrino4").name == "3_MIA_vetrino4.czi"
    # case-insensitive
    assert find_slide_czi(tmp_path, "5_MIA_Sham_vetrino1").name == "5_MIA_Sham_Vetrino1.czi"


def test_find_slide_czi_missing_and_ambiguous(tmp_path: Path):
    _touch(tmp_path / "MIA" / "a_b.czi")
    _touch(tmp_path / "MIA_veh" / "a_b.czi")
    with pytest.raises(FileNotFoundError):
        find_slide_czi(tmp_path, "nope")
    with pytest.raises(FileNotFoundError, match="ambiguous"):
        find_slide_czi(tmp_path, "a_b")


def test_parse_scaling():
    xml = ("<ImageDocument><Metadata><Scaling><Items>"
           "<Distance><Value>0.0037</Value></Distance>"
           "<Distance Id='X'><Value>3.47e-07</Value></Distance>"
           "<Distance Id='Z'><Value>5e-06</Value></Distance>"
           "</Items></Scaling></Metadata></ImageDocument>")
    s = parse_scaling(ET.fromstring(xml))
    assert s == pytest.approx({"X": 0.347, "Z": 5.0})


@pytest.mark.data
def test_read_gray_stack_real():
    from aicspylibczi import CziFile
    from neurites.czi_io import read_gray_stack, scene_ref
    cfg = load_config()
    path = find_slide_czi(Path(cfg.io.groups_dir), "3_MIA_vetrino3")
    czi = CziFile(path)
    ref = scene_ref(czi, path, 0)
    assert ref.n_z == 20 and ref.um_per_px == pytest.approx(0.347, abs=0.001)
    st = read_gray_stack(czi, ref, 15000, 15000, 400, 400, 0.5)
    assert st.dtype.name == "uint8" and st.shape[0] == 20
    assert abs(st.shape[1] - 200) <= 1 and abs(st.shape[2] - 200) <= 1
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_sections.py tests/test_czi_io.py -v`
Expected: FAIL with `ModuleNotFoundError` (`neurites.sections`).

- [ ] **Step 3: Implement**

`neurites/src/neurites/sections.py`:

```python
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
```

`neurites/src/neurites/czi_io.py`:

```python
"""CZI access: slide lookup, scene metadata, gray z-stack reads."""
from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from xml.etree.ElementTree import Element

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SceneRef:
    czi_path: Path
    scene: int
    x0: int
    y0: int
    w: int
    h: int
    um_per_px: float
    z_um: float
    n_z: int


def find_slide_czi(groups_dir: Path, series: str) -> Path:
    """The slide's CZI under groups_dir/<group>/: exact stem, case-insensitive
    (3_MIA_vetrino4-001.czi is a different file and never matches)."""
    cands = [p for p in groups_dir.glob("*/*.czi")
             if p.stem.lower() == series.lower()]
    if not cands:
        raise FileNotFoundError(f"no CZI for slide {series} under {groups_dir}")
    if len(cands) > 1:
        raise FileNotFoundError(f"ambiguous CZI for slide {series}: {cands}")
    return cands[0]


def parse_scaling(root: Element) -> dict[str, float]:
    """um per pixel (X, Y) and per plane (Z) from the CZI metadata."""
    out: dict[str, float] = {}
    for d in root.iter("Distance"):
        axis, val = d.get("Id"), d.find("Value")
        if axis and val is not None and val.text:
            out[axis] = float(val.text) * 1e6
    return out


def scene_ref(czi, czi_path: Path, scene: int) -> SceneRef:
    bb = czi.get_all_scene_bounding_boxes()[scene]
    dims = czi.get_dims_shape()[scene]
    sc = parse_scaling(czi.meta)
    return SceneRef(czi_path, scene, int(bb.x), int(bb.y), int(bb.w), int(bb.h),
                    sc["X"], sc["Z"], int(dims["Z"][1]))


def _read_plane(czi, ref: SceneRef, y0: int, x0: int, h: int, w: int,
                scale: float, z: int) -> np.ndarray:
    a = czi.read_mosaic(region=(ref.x0 + x0, ref.y0 + y0, w, h),
                        scale_factor=scale, C=0, Z=z)
    rgb = np.asarray(a).reshape(a.shape[-3:])[..., :3]
    return rgb.mean(axis=-1).astype(np.uint8)


def read_gray_stack(czi, ref: SceneRef, y0: int, x0: int, h: int, w: int,
                    scale: float, workers: int = 4) -> np.ndarray:
    """uint8 gray stack (z, h', w') of a scene region (full-res px, relative
    to the scene origin), downsampled by `scale`."""
    with ThreadPoolExecutor(workers) as ex:
        planes = list(ex.map(
            lambda z: _read_plane(czi, ref, y0, x0, h, w, scale, z),
            range(ref.n_z)))
    return np.stack(planes)
```

- [ ] **Step 4: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_sections.py tests/test_czi_io.py -v` then `NEURITES_DATA=1 uv run pytest tests/test_czi_io.py -v -m data`
Expected: all pass (the data test takes about a minute; the real read decodes ~20 planes).

- [ ] **Step 5: Commit**

```bash
git add neurites/src/neurites/sections.py neurites/src/neurites/czi_io.py neurites/tests/test_sections.py neurites/tests/test_czi_io.py
git commit -m "feat(data): section list and CZI scene/stack access"
```

---

### Task 3: Scene-to-section mapping, grid mapping and read-speed benchmark (Checkpoint 1)

**Files:**
- Create: `neurites/src/neurites/grid.py`, `neurites/tests/test_grid.py`, `neurites/scripts/map_scenes.py`, `neurites/scripts/bench_czi.py`
- Output (data, committed with `git add -f`): `v4/neurites/scene_map.json`, `v4/neurites/bench_czi.json`

**Interfaces:**
- Consumes: `czi_io.SceneRef`, `czi_io.scene_ref`, `czi_io.find_slide_czi`, `sections.list_sections`, `config.IoCfg`.
- Produces (`neurites.grid`):
  - `DIHEDRAL_OPS: tuple[str, ...]` = `("id","r90","r180","r270","fx","fy","tr","atr")`, `INVERSE_OP: dict[str, str]`
  - `apply_op(a: np.ndarray, op: str) -> np.ndarray`; `op_shape(op: str, h: int, w: int) -> tuple[int, int]`; `op_point(op, y, x, h, w) -> tuple[ndarray, ndarray]`
  - `SceneFit(op: str, shift_yx: tuple[float, float], ncc: float)`; `fit_scene_to_tiff(thumb: np.ndarray, tiff: np.ndarray) -> SceneFit`
  - `GridMap(scene_hw, thumb_hw, tiff_hw, work_hw, op, shift_yx, ref_um)` with methods `scene_to_tiff(y, x)`, `tiff_to_scene(ty, tx)`, `tiff_to_work(ty, tx)`, `work_to_tiff(wy, wx)`, `scene_to_work(y, x)`, property `um_per_tiff_px`; all coordinate methods take scalars or broadcastable arrays and return `(row, col)` float arrays
  - `gridmap_from_record(rec: dict, work_hw: tuple[int, int], ref_um: float) -> GridMap`
- `scene_map.json` record per section name: `{"scene": int, "op": str, "shift_yx": [float, float], "ncc": float, "scene_hw": [h, w], "thumb_hw": [h, w], "tiff_hw": [h, w], "czi": str}`.

- [ ] **Step 1: Write the failing tests**

`neurites/tests/test_grid.py`:

```python
import numpy as np
import pytest
from scipy import ndimage

from neurites.grid import (DIHEDRAL_OPS, INVERSE_OP, GridMap, apply_op,
                           fit_scene_to_tiff, op_point, op_shape)


@pytest.mark.parametrize("op", DIHEDRAL_OPS)
def test_op_point_matches_apply_op(op):
    rng = np.random.default_rng(0)
    a = rng.random((7, 11))
    out = apply_op(a, op)
    assert out.shape == op_shape(op, 7, 11)
    for _ in range(20):
        y, x = int(rng.integers(0, 7)), int(rng.integers(0, 11))
        oy, ox = op_point(op, y, x, 7, 11)
        assert out[int(oy), int(ox)] == a[y, x]


@pytest.mark.parametrize("op", DIHEDRAL_OPS)
def test_inverse_op(op):
    a = np.random.default_rng(1).random((5, 9))
    assert np.array_equal(apply_op(apply_op(a, op), INVERSE_OP[op]), a)


def _smooth(shape, seed=3):
    rng = np.random.default_rng(seed)
    return ndimage.gaussian_filter(rng.random(shape), 6)


@pytest.mark.parametrize("op", DIHEDRAL_OPS)
def test_fit_finds_op(op):
    base = _smooth((200, 300))
    thumb = apply_op(base, INVERSE_OP[op])
    thumb = ndimage.zoom(thumb, 0.7, order=1)           # different scale
    fit = fit_scene_to_tiff(thumb, base)
    assert fit.op == op and fit.ncc > 0.9


def test_fit_estimates_shift():
    base = _smooth((200, 300))
    thumb = np.roll(base, (5, -3), axis=(0, 1))
    fit = fit_scene_to_tiff(thumb, base)
    assert fit.op == "id"
    assert np.allclose(fit.shift_yx, (-5, 3), atol=1.5)


@pytest.mark.parametrize("op", DIHEDRAL_OPS)
def test_gridmap_round_trip(op):
    th, tw = 100, 150
    oh, ow = op_shape(op, th, tw)
    g = GridMap(scene_hw=(2000, 3000), thumb_hw=(th, tw), tiff_hw=(oh * 2, ow * 2),
                work_hw=(oh, ow), op=op, shift_yx=(3.0, -2.0), ref_um=0.347)
    rng = np.random.default_rng(2)
    y, x = rng.uniform(0, 1999, 50), rng.uniform(0, 2999, 50)
    ty, tx = g.scene_to_tiff(y, x)
    y2, x2 = g.tiff_to_scene(ty, tx)
    assert np.allclose(y, y2, atol=1e-6) and np.allclose(x, x2, atol=1e-6)
    wy, wx = g.scene_to_work(y, x)
    ty2, tx2 = g.work_to_tiff(wy, wx)
    assert np.allclose(ty, ty2, atol=1e-6)


def test_um_per_tiff_px():
    g = GridMap((2000, 3000), (100, 150), (200, 300), (100, 150), "id", (0, 0), 0.347)
    assert g.um_per_tiff_px == pytest.approx(0.347 * 2000 / 200)
    gt = GridMap((2000, 3000), (100, 150), (300, 200), (150, 100), "r90", (0, 0), 0.347)
    assert gt.um_per_tiff_px == pytest.approx(0.347 * 3000 / 300)
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_grid.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.grid'`.

- [ ] **Step 3: Implement `grid.py`**

```python
"""Coordinate mapping between the CZI scene, the registration TIFF and the
registration working grid (v4/parcels/<name>_labels.tif).

All maps use corner-aligned pixel coordinates (p * (n_out - 1) / (n_in - 1)),
the convention of scipy.ndimage.zoom that the registration used to build the
working grid from the TIFF."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation

DIHEDRAL_OPS: tuple[str, ...] = ("id", "r90", "r180", "r270", "fx", "fy", "tr", "atr")
INVERSE_OP = {"id": "id", "r90": "r270", "r270": "r90", "r180": "r180",
              "fx": "fx", "fy": "fy", "tr": "tr", "atr": "atr"}
_TRANSPOSING = {"r90", "r270", "tr", "atr"}


def apply_op(a: np.ndarray, op: str) -> np.ndarray:
    return {"id": lambda: a, "r90": lambda: np.rot90(a, 1),
            "r180": lambda: np.rot90(a, 2), "r270": lambda: np.rot90(a, 3),
            "fx": lambda: a[::-1], "fy": lambda: a[:, ::-1],
            "tr": lambda: a.T, "atr": lambda: a[::-1, ::-1].T}[op]()


def op_shape(op: str, h: int, w: int) -> tuple[int, int]:
    return (w, h) if op in _TRANSPOSING else (h, w)


def op_point(op: str, y, x, h: int, w: int):
    """Where pixel (y, x) of an (h, w) array lands in apply_op(a, op)."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    return {"id": lambda: (y, x), "r90": lambda: (w - 1 - x, y),
            "r180": lambda: (h - 1 - y, w - 1 - x), "r270": lambda: (x, h - 1 - y),
            "fx": lambda: (h - 1 - y, x), "fy": lambda: (y, w - 1 - x),
            "tr": lambda: (x, y), "atr": lambda: (w - 1 - x, h - 1 - y)}[op]()


@dataclass(frozen=True)
class SceneFit:
    op: str
    shift_yx: tuple[float, float]
    ncc: float


def _standardise(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.float32)
    a = a - a.mean()
    s = a.std()
    return a / (s if s > 0 else 1.0)


def _fit_shape(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, a.dtype)
    h, w = min(shape[0], a.shape[0]), min(shape[1], a.shape[1])
    out[:h, :w] = a[:h, :w]
    return out


def fit_scene_to_tiff(thumb: np.ndarray, tiff: np.ndarray) -> SceneFit:
    """Dihedral op (and residual translation) that registers a scene thumbnail
    onto the registration TIFF; ncc = normalised cross-correlation after it."""
    ref = _standardise(ndimage.gaussian_filter(tiff.astype(np.float32), 2))
    best: tuple[float, str, np.ndarray] | None = None
    for op in DIHEDRAL_OPS:
        t = apply_op(thumb.astype(np.float32), op)
        t = ndimage.zoom(t, (tiff.shape[0] / t.shape[0], tiff.shape[1] / t.shape[1]),
                         order=1)
        t = _standardise(ndimage.gaussian_filter(_fit_shape(t, tiff.shape), 2))
        ncc = float((t * ref).mean())
        if best is None or ncc > best[0]:
            best = (ncc, op, t)
    assert best is not None
    ncc, op, t = best
    shift, _, _ = phase_cross_correlation(ref, t, upsample_factor=1)
    ncc2 = float((ndimage.shift(t, shift, order=1) * ref).mean())
    if ncc2 > ncc:
        return SceneFit(op, (float(shift[0]), float(shift[1])), ncc2)
    return SceneFit(op, (0.0, 0.0), ncc)


def _scale(p, n_in: int, n_out: int):
    return np.asarray(p, float) * (n_out - 1) / (n_in - 1)


@dataclass(frozen=True)
class GridMap:
    scene_hw: tuple[int, int]
    thumb_hw: tuple[int, int]
    tiff_hw: tuple[int, int]
    work_hw: tuple[int, int]
    op: str
    shift_yx: tuple[float, float]
    ref_um: float                      # scene um per pixel (CZI metadata)

    def scene_to_tiff(self, y, x):
        (sh, sw), (th, tw), (H, W) = self.scene_hw, self.thumb_hw, self.tiff_hw
        oy, ox = op_point(self.op, _scale(y, sh, th), _scale(x, sw, tw), th, tw)
        oh, ow = op_shape(self.op, th, tw)
        return (_scale(oy, oh, H) + self.shift_yx[0],
                _scale(ox, ow, W) + self.shift_yx[1])

    def tiff_to_scene(self, ty, tx):
        (sh, sw), (th, tw), (H, W) = self.scene_hw, self.thumb_hw, self.tiff_hw
        oh, ow = op_shape(self.op, th, tw)
        oy = _scale(np.asarray(ty, float) - self.shift_yx[0], H, oh)
        ox = _scale(np.asarray(tx, float) - self.shift_yx[1], W, ow)
        y, x = op_point(INVERSE_OP[self.op], oy, ox, oh, ow)
        return _scale(y, th, sh), _scale(x, tw, sw)

    def tiff_to_work(self, ty, tx):
        (H, W), (wh, ww) = self.tiff_hw, self.work_hw
        return _scale(ty, H, wh), _scale(tx, W, ww)

    def work_to_tiff(self, wy, wx):
        (H, W), (wh, ww) = self.tiff_hw, self.work_hw
        return _scale(wy, wh, H), _scale(wx, ww, W)

    def scene_to_work(self, y, x):
        return self.tiff_to_work(*self.scene_to_tiff(y, x))

    @property
    def um_per_tiff_px(self) -> float:
        """Physical size of a TIFF pixel (rows), from the scene geometry."""
        extent = self.scene_hw[1] if self.op in _TRANSPOSING else self.scene_hw[0]
        return self.ref_um * extent / self.tiff_hw[0]


def gridmap_from_record(rec: dict, work_hw: tuple[int, int], ref_um: float) -> GridMap:
    return GridMap(tuple(rec["scene_hw"]), tuple(rec["thumb_hw"]),
                   tuple(rec["tiff_hw"]), tuple(work_hw), rec["op"],
                   tuple(rec["shift_yx"]), ref_um)
```

- [ ] **Step 4: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_grid.py -v`
Expected: all pass. If `test_fit_finds_op` fails for one op, print the per-op ncc values; the test image is smooth random noise, so a failure means a wrong op formula, not a threshold problem.

- [ ] **Step 5: Write the scripts**

`neurites/scripts/map_scenes.py`:

```python
"""Match every CZI scene to its registered section (scene <-> TIFF, dihedral op,
shift) and write v4/neurites/scene_map.json. Resumable per slide; slides run in
parallel processes. A one-time cost of ~25 min per slide (one plane decoded)."""
from __future__ import annotations

import argparse
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from aicspylibczi import CziFile
from scipy.optimize import linear_sum_assignment

from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import find_slide_czi, scene_ref
from neurites.grid import fit_scene_to_tiff
from neurites.sections import list_sections

logger = logging.getLogger("map_scenes")


def read_thumb(czi, ref, out_w: int) -> np.ndarray:
    a = czi.read_mosaic(region=(ref.x0, ref.y0, ref.w, ref.h),
                        scale_factor=out_w / ref.w, C=0, Z=ref.n_z // 2)
    return np.asarray(a).reshape(a.shape[-3:])[..., :3].mean(-1).astype(np.float32)


def map_slide(series: str, names: list[str], tiffs: dict[str, str]) -> dict:
    cfg = load_config()
    path = find_slide_czi(Path(cfg.io.groups_dir), series)
    czi = CziFile(path)
    n_scenes = len(czi.get_dims_shape())
    refs = [scene_ref(czi, path, s) for s in range(n_scenes)]
    thumbs = [read_thumb(czi, r, cfg.io.thumb_width) for r in refs]
    tiff_imgs = {n: tifffile.imread(tiffs[n]).astype(np.float32) for n in names}
    fits = {(s, n): fit_scene_to_tiff(thumbs[s], tiff_imgs[n])
            for s in range(n_scenes) for n in names}
    cost = np.array([[-fits[(s, n)].ncc for n in names] for s in range(n_scenes)])
    rows, cols = linear_sum_assignment(cost)
    out = {}
    for s, c in zip(rows, cols):
        n, f = names[c], fits[(s, names[c])]
        out[n] = {"scene": int(s), "op": f.op, "shift_yx": list(f.shift_yx),
                  "ncc": f.ncc, "scene_hw": [refs[s].h, refs[s].w],
                  "thumb_hw": list(thumbs[s].shape), "tiff_hw": list(tiff_imgs[n].shape),
                  "czi": str(path)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    out_path = REPO_ROOT / cfg.io.out_dir / "scene_map.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = json.load(open(out_path)) if out_path.exists() else {}
    by_series: dict[str, list] = {}
    for s in list_sections():
        by_series.setdefault(s.series, []).append(s)
    todo = {k: v for k, v in by_series.items() if not all(s.name in done for s in v)}
    logger.info("%d slides to map (%d done)", len(todo), len(by_series) - len(todo))
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(map_slide, ser, [s.name for s in secs],
                          {s.name: str(s.tiff_path) for s in secs}): ser
                for ser, secs in todo.items()}
        for fut, ser in futs.items():
            try:
                done.update(fut.result())
            except Exception:                    # noqa: BLE001 - report and go on
                logger.exception("slide %s failed", ser)
                continue
            tmp = out_path.with_suffix(".tmp")
            json.dump(done, open(tmp, "w"), indent=1)
            os.replace(tmp, out_path)
            logger.info("mapped %s", ser)
    low = {n: r["ncc"] for n, r in done.items() if r["ncc"] < load_config().io.ncc_min}
    logger.info("%d sections mapped; %d below ncc_min: %s", len(done), len(low), low)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

`neurites/scripts/bench_czi.py`:

```python
"""Time CZI region reads: seconds per z plane and per full tile (20 planes, core
+ halo) for 1 and N reader threads. Writes v4/neurites/bench_czi.json."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from aicspylibczi import CziFile

from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import find_slide_czi, read_gray_stack, scene_ref

logger = logging.getLogger("bench_czi")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    path = find_slide_czi(Path(cfg.io.groups_dir), "3_MIA_vetrino3")
    czi = CziFile(path)
    ref = scene_ref(czi, path, 0)
    side = int((cfg.tile.core_um + 2 * cfg.tile.halo_um) / ref.um_per_px)
    y0, x0 = ref.h // 2 - side // 2, ref.w // 2 - side // 2
    res = {"region_px": side, "scale": cfg.io.scale}
    for workers in (1, 4):
        t = time.time()
        st = read_gray_stack(czi, ref, y0, x0, side, side, cfg.io.scale, workers)
        res[f"s_per_tile_{workers}_workers"] = round(time.time() - t, 1)
        res["stack_shape"] = list(st.shape)
        logger.info("workers %d: %.1f s per tile", workers, res[f"s_per_tile_{workers}_workers"])
    out = REPO_ROOT / cfg.io.out_dir / "bench_czi.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 6: Run the benchmark and the mapping on real data**

Run: `cd neurites && uv run python scripts/bench_czi.py` (about 2-4 minutes).
Run (background, about 1-2 h): `cd neurites && uv run python scripts/map_scenes.py --workers 4`
Expected: `bench_czi.json` with seconds per tile (expectation from the exploration: ~50 s with 1 worker for a 4600 px region at scale 0.5; the throughput target is ≤ ~50 s per tile); `scene_map.json` with 68 records, ncc well above 0.6, ops consistent within a slide.

- [ ] **Step 7: Commit code (data after the checkpoint)**

```bash
git add neurites/src/neurites/grid.py neurites/tests/test_grid.py neurites/scripts/map_scenes.py neurites/scripts/bench_czi.py
git commit -m "feat(data): scene/TIFF/working-grid mapping, mapping and benchmark scripts"
```

- [ ] **Step 8: CHECKPOINT 1 — stop and report to the user**

Report: per-slide table of `ncc` (min / mean), the dihedral op per slide, the largest `|shift_yx|`, `um_per_tiff_px` against the registration's pinned 6.759 µm (expected ~6.9, ~2 % different: informational), the benchmark seconds per tile and the projected hours per section. Then:

```bash
git add -f v4/neurites/scene_map.json v4/neurites/bench_czi.json
git commit -m "docs(data): scene map of the 68 sections and CZI read benchmark"
```

Do not start Milestone 2 until the user has seen the numbers. If the projected time per section exceeds ~1.3 h, propose the 1.4 µm/px fallback (`io.scale: 0.25`) and check dendrite width on two crops first.

---

## Milestone 2 — soma and neurite segmentation

### Task 4: Darkness, disk opening and 3D soma detection

**Files:**
- Create: `neurites/src/neurites/soma.py`, `neurites/tests/test_soma.py`

**Interfaces:**
- Consumes: `config.SomaCfg`.
- Produces (`neurites.soma`):
  - `Soma(label: int, z: int, y: float, x: float, radius_um: float, n_planes: int)` (frozen dataclass; `y, x` in stack pixels)
  - `background_level(stack: np.ndarray) -> float`; `darkness(plane: np.ndarray, bg: float) -> np.ndarray` (float32 in [0, 1], 1 = stained); `disk_opening(mask: np.ndarray, radius_px: float) -> np.ndarray`
  - `detect_somata(stack: np.ndarray, px_um: float, cfg: SomaCfg) -> tuple[list[Soma], np.ndarray]` — the second value is an int32 volume with each accepted soma's voxels labelled `1..n` (same `label` as `Soma.label`).

- [ ] **Step 1: Write the failing tests**

`neurites/tests/test_soma.py`:

```python
import numpy as np
from skimage.draw import disk

from neurites.config import SomaCfg
from neurites.soma import darkness, detect_somata, disk_opening

PX = 0.7


def _stack(shape=(8, 120, 120), seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(200 + rng.normal(0, 3, shape), 0, 255).astype(np.uint8)


def _add_disk(st, planes, cy, cx, r, value=20):
    rr, cc = disk((cy, cx), r, shape=st.shape[1:])
    for z in planes:
        st[z][rr, cc] = value


def _add_hline(st, planes, y, x0, x1, width=2, value=30):
    for z in planes:
        st[z][y:y + width, x0:x1] = value


def test_darkness_range():
    d = darkness(np.array([[0, 100, 200, 255]], np.uint8), 200.0)
    assert d.dtype == np.float32
    assert d[0, 0] == 1.0 and d[0, 3] == 0.0 and 0.49 < d[0, 1] < 0.51


def test_disk_opening_removes_thin_keeps_thick():
    m = np.zeros((80, 80), bool)
    m[10:40, 10:40] = True            # 30 x 30 square
    m[60:62, 5:75] = True             # 2 px line
    o = disk_opening(m, 5)
    assert o[25, 25] and not o[60:62, 5:75].any()
    assert disk_opening(np.zeros((5, 5), bool), 3).sum() == 0


def test_detects_soma_not_dendrite():
    st = _stack()
    _add_disk(st, (3, 4, 5), 60, 60, 8)
    _add_hline(st, (3, 4, 5), 59, 20, 110)          # dendrite through the soma
    somas, labels = detect_somata(st, PX, SomaCfg())
    assert len(somas) == 1
    s = somas[0]
    assert abs(s.y - 60) < 3 and abs(s.x - 60) < 3 and s.z in (3, 4, 5)
    assert 4.5 < s.radius_um < 7.0 and s.n_planes == 3
    assert labels.dtype == np.int32 and set(np.unique(labels)) == {0, 1}


def test_line_only_has_no_soma():
    st = _stack()
    _add_hline(st, (3, 4, 5), 59, 20, 110)
    somas, labels = detect_somata(st, PX, SomaCfg())
    assert somas == [] and labels.max() == 0


def test_too_large_or_single_plane_rejected():
    st = _stack()
    _add_disk(st, (3, 4, 5), 60, 60, 20)            # 28 um across > 20
    assert detect_somata(st, PX, SomaCfg())[0] == []
    st = _stack()
    _add_disk(st, (4,), 60, 60, 8)                  # one plane only
    assert detect_somata(st, PX, SomaCfg())[0] == []
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_soma.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.soma'`.

- [ ] **Step 3: Implement**

`neurites/src/neurites/soma.py`:

```python
"""Soma detection: dark blobs that survive a disk opening, in 3D."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from neurites.config import SomaCfg

_STRUCT_3D = ndimage.generate_binary_structure(3, 1)


@dataclass(frozen=True)
class Soma:
    label: int
    z: int
    y: float
    x: float
    radius_um: float
    n_planes: int


def background_level(stack: np.ndarray) -> float:
    """Bright (unstained) background: 90th percentile of a subsampled stack."""
    return float(np.percentile(stack[:, ::4, ::4], 90))


def darkness(plane: np.ndarray, bg: float) -> np.ndarray:
    """Stain density in [0, 1]: 0 = background, 1 = black."""
    d = (bg - plane.astype(np.float32)) / max(bg, 1.0)
    return np.clip(d, 0.0, 1.0)


def disk_opening(mask: np.ndarray, radius_px: float) -> np.ndarray:
    """Morphological opening by a disk, via distance transforms (fast on large
    planes): erode = interior farther than r from the background, dilate back."""
    eroded = ndimage.distance_transform_edt(mask) > radius_px
    if not eroded.any():
        return eroded
    return ndimage.distance_transform_edt(~eroded) <= radius_px


def detect_somata(stack: np.ndarray, px_um: float,
                  cfg: SomaCfg) -> tuple[list[Soma], np.ndarray]:
    bg = background_level(stack)
    r_px = 0.5 * cfg.min_diam_um / px_um
    mask = np.zeros(stack.shape, dtype=bool)
    for z in range(stack.shape[0]):
        mask[z] = disk_opening(darkness(stack[z], bg) > cfg.dark_thresh, r_px)
    comp, _ = ndimage.label(mask, structure=_STRUCT_3D)
    labels = np.zeros(stack.shape, dtype=np.int32)
    somas: list[Soma] = []
    for i, sl in enumerate(ndimage.find_objects(comp), start=1):
        if sl is None:
            continue
        sub = comp[sl] == i
        areas = sub.sum(axis=(1, 2))
        planes = np.flatnonzero(areas)
        if planes.size < cfg.min_planes:
            continue
        zi = int(planes[np.argmax(areas[planes])])
        eq_diam = 2.0 * np.sqrt(areas[zi] / np.pi) * px_um
        if eq_diam > cfg.max_diam_um:
            continue
        yy, xx = np.nonzero(sub[zi])
        if yy.size >= 3:
            ev = np.linalg.eigvalsh(np.cov(np.vstack([yy, xx])))
            if np.sqrt(ev[1] / max(ev[0], 1e-6)) > cfg.max_axis_ratio:
                continue
        lab = len(somas) + 1
        labels[sl][sub] = lab
        somas.append(Soma(lab, sl[0].start + zi, float(yy.mean() + sl[1].start),
                          float(xx.mean() + sl[2].start), eq_diam / 2.0,
                          int(planes.size)))
    return somas, labels
```

- [ ] **Step 4: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_soma.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add neurites/src/neurites/soma.py neurites/tests/test_soma.py
git commit -m "feat(data): 3D soma detection by disk opening"
```

---

### Task 5: Neurite segmentation

**Files:**
- Create: `neurites/src/neurites/neurite.py`, `neurites/tests/test_neurite.py`

**Interfaces:**
- Consumes: `soma.background_level`, `soma.darkness`, `config.NeuriteCfg`.
- Produces: `neurite.segment_neurites(stack: np.ndarray, px_um: float, cfg: NeuriteCfg) -> np.ndarray` (bool, same shape as `stack`).

- [ ] **Step 1: Write the failing test**

`neurites/tests/test_neurite.py`:

```python
import numpy as np

from neurites.config import NeuriteCfg
from neurites.neurite import segment_neurites

PX = 0.7


def _stack():
    rng = np.random.default_rng(0)
    st = np.clip(200 + rng.normal(0, 4, (3, 100, 100)), 0, 255).astype(np.uint8)
    for z in range(3):
        st[z, 49:52, 10:90] = 60            # 3 px wide dendrite
        st[z, 20:23, 20:23] = 60            # 3 x 3 speck
    return st


def test_line_found_noise_and_speck_not():
    m = segment_neurites(_stack(), PX, NeuriteCfg())
    assert m.shape == (3, 100, 100) and m.dtype == bool
    assert m[:, 50, 20:80].mean() > 0.9                      # the line's centre row
    assert not m[:, 18:25, 18:25].any()                      # speck removed
    far = m.copy()
    far[:, 44:57, :] = False                                 # ignore the line's neighbourhood
    assert far.mean() < 0.02


def test_empty_stack_gives_empty_mask():
    st = np.full((2, 60, 60), 200, np.uint8)
    assert not segment_neurites(st, PX, NeuriteCfg()).any()
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_neurite.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.neurite'`.

- [ ] **Step 3: Implement**

`neurites/src/neurites/neurite.py`:

```python
"""Neurite segmentation: per-plane ridge filter on the stain density."""
from __future__ import annotations

import numpy as np
from skimage.filters import sato
from skimage.morphology import remove_small_objects

from neurites.config import NeuriteCfg
from neurites.soma import background_level, darkness


def segment_neurites(stack: np.ndarray, px_um: float, cfg: NeuriteCfg) -> np.ndarray:
    """Bool mask of stained ridges (dendrites, axons, terminals) per plane.

    A pixel is neurite when its ridge response exceeds both a fraction of the
    plane's 99.5th-percentile response and an absolute floor, it is stained
    (darkness > min_dark), and its 2D component is long enough."""
    bg = background_level(stack)
    sigmas = [s / px_um for s in cfg.sigmas_um]
    min_size = max(4, int(round(cfg.min_component_um / px_um * 2)))
    out = np.zeros(stack.shape, dtype=bool)
    for z in range(stack.shape[0]):
        d = darkness(stack[z], bg)
        r = sato(d, sigmas=sigmas, black_ridges=False)
        thr = max(cfg.rel_thresh * float(np.percentile(r, 99.5)), cfg.min_response)
        m = (r > thr) & (d > cfg.min_dark)
        out[z] = remove_small_objects(m, min_size=min_size)
    return out
```

- [ ] **Step 4: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_neurite.py -v`
Expected: 2 passed. If the first test fails, print `np.percentile(r, [50, 99, 99.5])` for one plane inside `segment_neurites` (temporarily) and adjust the *defaults* `min_response` / `rel_thresh` in `config.NeuriteCfg`; do not loosen the test assertions.

- [ ] **Step 5: Commit**

```bash
git add neurites/src/neurites/neurite.py neurites/tests/test_neurite.py
git commit -m "feat(data): per-plane ridge segmentation of neurites"
```

---

### Task 6: QA crops for soma and neurite segmentation (Checkpoint 2)

**Files:**
- Create: `neurites/src/neurites/qa.py`, `neurites/scripts/qa_crops.py`, `neurites/tests/test_qa.py`
- Output: `v4/neurites/qa_crops/*.png` (untracked until the checkpoint is approved)

**Interfaces:**
- Consumes: `soma.detect_somata`, `neurite.segment_neurites`, `grid.GridMap`, `grid.gridmap_from_record`, `czi_io.*`, `sections.list_sections`.
- Produces (`neurites.qa`):
  - `crop_panels(stack, somas, neurite_mask, px_um, extra=None) -> matplotlib.figure.Figure` — panel 1: minimum projection; panel 2: min projection + red circles at somata + cyan neurite overlay; `extra` is an optional `list[tuple[str, np.ndarray]]` of `(title, int label image)` panels drawn as coloured labels over the minimum projection.
  - `load_gridmap(name: str, cfg: NeuritesConfig) -> GridMap` — from `scene_map.json` and the section's `labels.tif` shape.

- [ ] **Step 1: Write the failing test**

`neurites/tests/test_qa.py`:

```python
import numpy as np

from neurites.qa import crop_panels
from neurites.soma import Soma


def test_crop_panels_runs_and_counts_axes():
    stack = np.full((4, 60, 60), 200, np.uint8)
    stack[:, 30, 10:50] = 40
    nm = stack < 100
    somas = [Soma(1, 2, 30.0, 30.0, 5.0, 3)]
    fig = crop_panels(stack, somas, nm, 0.7)
    assert len(fig.axes) == 2
    lab = np.zeros((60, 60), np.int32)
    lab[28:33, 10:50] = 1
    fig2 = crop_panels(stack, somas, nm, 0.7, extra=[("labels", lab)])
    assert len(fig2.axes) == 3
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_qa.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.qa'`.

- [ ] **Step 3: Implement `qa.py`**

```python
"""Review/QA rendering helpers."""
from __future__ import annotations

import json
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
import numpy as np                                   # noqa: E402
import tifffile                                      # noqa: E402

from neurites.config import REPO_ROOT, NeuritesConfig          # noqa: E402
from neurites.grid import GridMap, gridmap_from_record         # noqa: E402
from neurites.soma import Soma                                  # noqa: E402


def load_gridmap(name: str, cfg: NeuritesConfig) -> GridMap:
    recs = json.load(open(REPO_ROOT / cfg.io.out_dir / "scene_map.json"))
    labels = tifffile.imread(REPO_ROOT / "v4" / "parcels" / f"{name}_labels.tif")
    from neurites.czi_io import parse_scaling
    from aicspylibczi import CziFile
    rec = recs[name]
    ref_um = parse_scaling(CziFile(rec["czi"]).meta)["X"]
    return gridmap_from_record(rec, labels.shape, ref_um)


def _show(ax, img: np.ndarray, title: str) -> None:
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def crop_panels(stack: np.ndarray, somas: Sequence[Soma], neurite_mask: np.ndarray,
                px_um: float, extra: Sequence[tuple[str, np.ndarray]] | None = None):
    proj = stack.min(axis=0)
    n = 2 + len(extra or [])
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    _show(axes[0], proj, f"min projection ({px_um:.2f} um/px)")
    _show(axes[1], proj, f"{len(somas)} somata, neurites (cyan)")
    ov = np.zeros(proj.shape + (4,), np.float32)
    ov[neurite_mask.any(axis=0)] = (0.0, 1.0, 1.0, 0.45)
    axes[1].imshow(ov)
    for s in somas:
        axes[1].add_patch(plt.Circle((s.x, s.y), max(s.radius_um / px_um, 3), fill=False,
                                     color="red", lw=1.2))
    for ax, (title, lab) in zip(axes[2:], extra or []):
        _show(ax, proj, title)
        rng = np.random.default_rng(1)
        lut = np.vstack([[0, 0, 0, 0], np.column_stack(
            [rng.random((int(lab.max()), 3)), np.full(int(lab.max()), 0.55)])])
        ax.imshow(lut[lab])
    fig.tight_layout()
    return fig
```

`neurites/scripts/qa_crops.py`:

```python
"""Render soma/neurite segmentation crops of one section for visual review.

  uv run python scripts/qa_crops.py --section 3_MIA_vetrino3_s000 --top-parcels 5
  uv run python scripts/qa_crops.py --section NAME --at-tiff 700 900 --size-um 400
"""
from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import numpy as np
import tifffile
from aicspylibczi import CziFile

from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import read_gray_stack, scene_ref
from neurites.neurite import segment_neurites
from neurites.qa import crop_panels, load_gridmap
from neurites.soma import detect_somata

logger = logging.getLogger("qa_crops")


def top_parcel_points(name: str, n: int) -> list[tuple[str, float, float]]:
    """(label, TIFF row, TIFF col) of the median pixel of the n largest parcels."""
    labels = tifffile.imread(REPO_ROOT / "v4" / "parcels" / f"{name}_labels.tif")
    rows = list(csv.DictReader(open(REPO_ROOT / "v4" / "parcels" / f"{name}_parcels.csv")))
    pts = []
    for r in rows:
        if r["minor"] == "True" or len(pts) == n:
            continue
        ys, xs = np.nonzero(labels == int(r["label_id"]))
        pts.append((r["label_id"], float(np.median(ys)), float(np.median(xs))))
    return pts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", required=True)
    ap.add_argument("--top-parcels", type=int, default=0)
    ap.add_argument("--at-tiff", type=float, nargs=2, metavar=("ROW", "COL"))
    ap.add_argument("--size-um", type=float, default=400.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    gm = load_gridmap(args.section, cfg)
    rec_czi = Path(__import__("json").load(open(
        REPO_ROOT / cfg.io.out_dir / "scene_map.json"))[args.section]["czi"])
    scene = __import__("json").load(open(
        REPO_ROOT / cfg.io.out_dir / "scene_map.json"))[args.section]["scene"]
    czi = CziFile(rec_czi)
    ref = scene_ref(czi, rec_czi, scene)
    points = []
    if args.at_tiff:
        points.append(("at", args.at_tiff[0], args.at_tiff[1]))
    if args.top_parcels:
        for lab, wy, wx in top_parcel_points(args.section, args.top_parcels):
            ty, tx = gm.work_to_tiff(wy, wx)
            points.append((f"parcel{lab}", float(ty), float(tx)))
    out_dir = REPO_ROOT / cfg.io.out_dir / "qa_crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    size = int(args.size_um / ref.um_per_px)
    for tag, ty, tx in points:
        sy, sx = gm.tiff_to_scene(ty, tx)
        y0 = int(np.clip(sy - size // 2, 0, ref.h - size))
        x0 = int(np.clip(sx - size // 2, 0, ref.w - size))
        stack = read_gray_stack(czi, ref, y0, x0, size, size, cfg.io.scale, cfg.io.z_workers)
        px_um = ref.um_per_px / cfg.io.scale
        somas, _ = detect_somata(stack, px_um, cfg.soma)
        nm = segment_neurites(stack, px_um, cfg.neurite)
        fig = crop_panels(stack, somas, nm, px_um)
        out = out_dir / f"{args.section}_{tag}.png"
        fig.savefig(out, dpi=110)
        logger.info("%s: %d somata, neurite fraction %.3f -> %s",
                    tag, len(somas), nm.mean(), out.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run to verify pass, then run on real data**

Run: `cd neurites && uv run pytest tests/test_qa.py -v` (pass), then
`uv run python scripts/qa_crops.py --section 3_MIA_vetrino3_s000 --top-parcels 5` (about 1-2 min per crop; also time `segment_neurites` — the log shows it indirectly through the elapsed time; if a 560x560x20 crop takes > 20 s for neurites, note it for the checkpoint).

- [ ] **Step 5: Commit code**

```bash
git add neurites/src/neurites/qa.py neurites/scripts/qa_crops.py neurites/tests/test_qa.py
git commit -m "feat(utils): QA crops for soma and neurite segmentation"
```

- [ ] **Step 6: CHECKPOINT 2 — stop and show the user**

Show the 5 crop PNGs (`v4/neurites/qa_crops/`) with: somata found per crop, neurite fraction, runtime. Ask the user to judge: are the red circles on real somata (missed somata, glia, debris)? Does the cyan mask follow dendrites without filling background? Tune only `soma.dark_thresh / min_diam_um / max_diam_um` and `neurite.rel_thresh / min_response / min_dark` in the `neurites:` section of `config_v4.yaml` (no code changes), re-render, and repeat until the user approves. Commit the tuned config: `git commit -m "feat(config): tuned soma and neurite thresholds"`.

---

## Milestone 3 — neuron assignment

### Task 7: Depth-aware geodesic assignment

**Files:**
- Create: `neurites/src/neurites/assign.py`, `neurites/tests/test_assign.py`

**Interfaces:**
- Consumes: `soma.detect_somata` output (`soma_labels`: int32 volume), `neurite.segment_neurites` output (bool volume).
- Produces: `assign.assign_geodesic(neurite_mask: np.ndarray, soma_labels: np.ndarray, px_um: float, z_um: float, max_arbor_um: float) -> np.ndarray` — int32 volume; each voxel of `neurite_mask | soma_labels > 0` reachable within `max_arbor_um` (geodesic, through that mask only, 26-connectivity, edge length in µm) of a soma gets that soma's label, everything else 0.

- [ ] **Step 1: Write the failing tests**

`neurites/tests/test_assign.py`:

```python
import numpy as np

from neurites.assign import assign_geodesic

PX, ZUM = 1.0, 5.0


def _two_neurons():
    shape = (10, 80, 120)
    soma = np.zeros(shape, np.int32)
    neu = np.zeros(shape, bool)
    soma[2, 38:43, 20:25] = 1                    # neuron A, plane 2
    neu[2, 40, 25:110] = True                    # A's dendrite along x
    soma[8, 10:15, 60:65] = 2                    # neuron B, plane 8
    neu[8, 15:70, 62] = True                     # B's dendrite along y
    return neu, soma


def test_crossing_neurons_in_different_planes_stay_separate():
    neu, soma = _two_neurons()
    lab = assign_geodesic(neu, soma, PX, ZUM, max_arbor_um=500.0)
    assert lab.dtype == np.int32
    assert lab[2, 40, 100] == 1 and lab[8, 60, 62] == 2
    assert set(np.unique(lab[2][lab[2] > 0])) == {1}
    assert set(np.unique(lab[8][lab[8] > 0])) == {2}
    assert lab[2, 40, 62] == 1 and lab[8, 40, 62] == 2      # same xy, different planes


def test_arbor_cap():
    neu, soma = _two_neurons()
    lab = assign_geodesic(neu, soma, PX, ZUM, max_arbor_um=40.0)
    assert lab[2, 40, 45] == 1                  # ~20 um from the soma edge
    assert lab[2, 40, 100] == 0                 # ~75 um away


def test_nearest_soma_wins_in_one_plane():
    soma = np.zeros((3, 40, 100), np.int32)
    neu = np.zeros((3, 40, 100), bool)
    soma[1, 18:22, 5:9] = 1
    soma[1, 18:22, 90:94] = 2
    neu[1, 19:21, 9:90] = True
    lab = assign_geodesic(neu, soma, PX, ZUM, max_arbor_um=500.0)
    assert lab[1, 20, 30] == 1 and lab[1, 20, 70] == 2


def test_no_somata_gives_empty():
    neu = np.ones((2, 5, 5), bool)
    lab = assign_geodesic(neu, np.zeros((2, 5, 5), np.int32), PX, ZUM, 100.0)
    assert not lab.any()
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_assign.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.assign'`.

- [ ] **Step 3: Implement**

`neurites/src/neurites/assign.py`:

```python
"""Neurite -> soma assignment (geodesic, depth-aware)."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

_OFFSETS = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1)
            for dx in (-1, 0, 1) if (dz, dy, dx) > (0, 0, 0)]       # 13 of 26


def _slices(shape: tuple[int, ...], d: tuple[int, ...]):
    src = tuple(slice(max(0, -k), s - max(0, k)) for k, s in zip(d, shape))
    dst = tuple(slice(max(0, k), s - max(0, -k)) for k, s in zip(d, shape))
    return src, dst


def _graph(mask: np.ndarray, px_um: float, z_um: float):
    idx = np.full(mask.shape, -1, dtype=np.int64)
    n = int(mask.sum())
    idx[mask] = np.arange(n)
    rows, cols, wts = [], [], []
    for d in _OFFSETS:
        src, dst = _slices(mask.shape, d)
        both = mask[src] & mask[dst]
        if not both.any():
            continue
        rows.append(idx[src][both])
        cols.append(idx[dst][both])
        length = np.sqrt((d[0] * z_um) ** 2 + (d[1] * px_um) ** 2 + (d[2] * px_um) ** 2)
        wts.append(np.full(int(both.sum()), length))
    if not rows:
        return sparse.csr_matrix((n, n)), idx
    g = sparse.coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, n)).tocsr()
    return g, idx


def assign_geodesic(neurite_mask: np.ndarray, soma_labels: np.ndarray, px_um: float,
                    z_um: float, max_arbor_um: float) -> np.ndarray:
    """Label every neurite voxel with the soma it is geodesically nearest to,
    walking only through stained voxels (so neurons overlapping in xy but
    separated in depth stay separate); farther than max_arbor_um -> 0."""
    is_soma = soma_labels > 0
    out = np.zeros(soma_labels.shape, dtype=np.int32)
    if not is_soma.any():
        return out
    mask = neurite_mask | is_soma
    g, idx = _graph(mask, px_um, z_um)
    seeds = idx[is_soma]                         # C order, aligned with the labels below
    seed_label = soma_labels[is_soma]
    dist, _, src = dijkstra(g, directed=False, indices=seeds, min_only=True,
                            return_predecessors=True)
    lookup = np.zeros(g.shape[0], dtype=np.int32)
    lookup[seeds] = seed_label
    reached = np.isfinite(dist) & (dist <= max_arbor_um) & (src >= 0)
    node_label = np.zeros(g.shape[0], dtype=np.int32)
    node_label[reached] = lookup[src[reached]]
    out[mask] = node_label
    return out
```

- [ ] **Step 4: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_assign.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```bash
git add neurites/src/neurites/assign.py neurites/tests/test_assign.py
git commit -m "feat(data): geodesic depth-aware neurite-to-soma assignment"
```

---

### Task 8: Layers, flattened baseline, method dispatch and comparison crops (Checkpoint 3)

**Files:**
- Create: `neurites/src/neurites/layers.py`, `neurites/tests/test_layers.py`
- Modify: `neurites/src/neurites/assign.py` (append baseline + dispatch), `neurites/tests/test_assign.py` (append), `neurites/scripts/qa_crops.py` (add comparison panels)

**Interfaces:**
- Consumes: `assign.assign_geodesic`, `config.AssignCfg`.
- Produces:
  - `layers.flatten_layers(labels3d: np.ndarray) -> list[np.ndarray]` — int32 2D label images; neurons whose xy projections overlap are placed in different layers; every neuron appears intact in exactly one layer.
  - `assign.assign_flat_watershed(neurite_mask, soma_labels, px_um, max_arbor_um) -> list[np.ndarray]` — the baseline: geodesic-by-hops watershed on the minimum projection; returns a single 2D label layer.
  - `assign.assign_neurites(neurite_mask, soma_labels, px_um, z_um, cfg: AssignCfg) -> list[np.ndarray]` — `cfg.method == "geodesic"` → `flatten_layers(assign_geodesic(...))`; `"flat"` → the baseline; anything else raises `ValueError`.

- [ ] **Step 1: Write the failing tests**

`neurites/tests/test_layers.py`:

```python
import numpy as np

from neurites.layers import flatten_layers


def test_overlapping_projections_need_two_layers():
    lab = np.zeros((10, 50, 50), np.int32)
    lab[2, 25, 5:45] = 1                     # neuron 1, plane 2, horizontal
    lab[8, 5:45, 25] = 2                     # neuron 2, plane 8, vertical (crosses in xy)
    layers = flatten_layers(lab)
    assert len(layers) == 2
    for l in layers:
        assert l.dtype == np.int32 and l.shape == (50, 50)
    assert {int(l.max()) for l in layers} == {1, 2}
    assert (layers[0] > 0).sum() + (layers[1] > 0).sum() == 40 + 40


def test_separate_neurons_share_one_layer():
    lab = np.zeros((4, 50, 50), np.int32)
    lab[1, 10, 5:20] = 1
    lab[2, 40, 30:45] = 2
    layers = flatten_layers(lab)
    assert len(layers) == 1 and set(np.unique(layers[0])) == {0, 1, 2}


def test_empty_volume():
    assert flatten_layers(np.zeros((3, 8, 8), np.int32)) == []
```

Append to `neurites/tests/test_assign.py`:

```python
from neurites.assign import assign_flat_watershed, assign_neurites
from neurites.config import AssignCfg
import pytest


def _crossing():
    shape = (10, 80, 120)
    soma = np.zeros(shape, np.int32)
    neu = np.zeros(shape, bool)
    soma[2, 38:43, 20:25] = 1                    # A: soma end x=25, crosses at x=62 (37 px)
    neu[2, 40, 25:110] = True
    soma[8, 10:15, 60:65] = 2                    # B: soma end y=15, crosses at y=40 (25 px)
    neu[8, 15:70, 62] = True
    return neu, soma


def test_flat_baseline_merges_across_depth_geodesic_does_not():
    neu, soma = _crossing()
    flat = assign_flat_watershed(neu, soma, PX, max_arbor_um=500.0)
    assert len(flat) == 1
    assert flat[0][40, 100] == 2          # characterisation: B's flood runs through
                                          # the crossing and steals A's far dendrite
    geo = assign_neurites(neu, soma, PX, ZUM, AssignCfg(method="geodesic", max_arbor_um=500.0))
    owners = {int(l[40, 100]) for l in geo}
    assert owners == {0, 1}               # neuron A keeps it (in its own layer)


def test_dispatch_unknown_method():
    neu, soma = _crossing()
    with pytest.raises(ValueError, match="nope"):
        assign_neurites(neu, soma, PX, ZUM, AssignCfg(method="nope"))
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_layers.py tests/test_assign.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.layers'` (and ImportError for the new assign names).

- [ ] **Step 3: Implement**

`neurites/src/neurites/layers.py`:

```python
"""Flatten 3D neuron labels into non-overlapping 2D label images ("layers")."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def flatten_layers(labels3d: np.ndarray) -> list[np.ndarray]:
    """Each neuron's xy projection goes into the first layer where it overlaps no
    other neuron's projection (largest first), so the 2D analysis sees every
    neuron intact even when neurons overlap in xy but not in depth."""
    objs = ndimage.find_objects(labels3d)
    projections = {}
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        m = (labels3d[sl] == i).any(axis=0)
        projections[i] = (sl[1], sl[2], m)
    order = sorted(projections, key=lambda l: -int(projections[l][2].sum()))
    h, w = labels3d.shape[1:]
    occupied: list[np.ndarray] = []
    layers: list[np.ndarray] = []
    for lab in order:
        ys, xs, m = projections[lab]
        for occ, img in zip(occupied, layers):
            if not (occ[ys, xs] & m).any():
                break
        else:
            occ, img = np.zeros((h, w), bool), np.zeros((h, w), np.int32)
            occupied.append(occ)
            layers.append(img)
        occ[ys, xs] |= m
        img[ys, xs][m] = lab
    return layers
```

Append to `neurites/src/neurites/assign.py`:

```python
from scipy import ndimage as _ndi
from skimage.segmentation import watershed

from neurites.config import AssignCfg
from neurites.layers import flatten_layers


def assign_flat_watershed(neurite_mask: np.ndarray, soma_labels: np.ndarray,
                          px_um: float, max_arbor_um: float) -> list[np.ndarray]:
    """Baseline: flood from the somata over the stack's minimum projection (all
    depths collapsed). Neurons overlapping in xy but not in depth get merged or
    stolen from; kept to compare against assign_geodesic."""
    soma2d = soma_labels.max(axis=0)
    mask2d = neurite_mask.any(axis=0) | (soma2d > 0)
    if not (soma2d > 0).any():
        return []
    lab = watershed(np.zeros(mask2d.shape, np.float32), markers=soma2d, mask=mask2d,
                    connectivity=2).astype(np.int32)
    far = _ndi.distance_transform_edt(soma2d == 0) * px_um > max_arbor_um
    lab[far] = 0
    return [lab]


def assign_neurites(neurite_mask: np.ndarray, soma_labels: np.ndarray, px_um: float,
                    z_um: float, cfg: AssignCfg) -> list[np.ndarray]:
    """Neuron label layers (2D int32 images, labels = soma labels)."""
    if cfg.method == "geodesic":
        lab3d = assign_geodesic(neurite_mask, soma_labels, px_um, z_um, cfg.max_arbor_um)
        return flatten_layers(lab3d)
    if cfg.method == "flat":
        return assign_flat_watershed(neurite_mask, soma_labels, px_um, cfg.max_arbor_um)
    raise ValueError(f"unknown assign method: {cfg.method!r}")
```

(Place the new imports at the top of `assign.py` with the others when committing; the append above shows them with the new code only for clarity.)

- [ ] **Step 4: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_layers.py tests/test_assign.py -v`
Expected: all pass. If `test_flat_baseline_...` fails on `== 2`, print `flat[0][40, 55:70]`: the watershed tie-break may differ; then re-pick `soma` positions so B's soma is clearly nearer to the crossing than A's (the point of the test is that the baseline's hop-count flood claims A's far side through the crossing).

- [ ] **Step 5: Add comparison panels to the QA script**

In `neurites/scripts/qa_crops.py`, after `nm = segment_neurites(...)`, replace the `crop_panels` call with:

```python
        somas, soma_labels = detect_somata(stack, px_um, cfg.soma)
        nm = segment_neurites(stack, px_um, cfg.neurite)
        extra = []
        for method in ("geodesic", "flat"):
            acfg = dataclasses.replace(cfg.assign, method=method)
            layers = assign_neurites(nm, soma_labels, px_um, ref.z_um, acfg)
            comp = np.zeros(stack.shape[1:], np.int32)
            for lay in layers:                       # later layers fill the gaps
                comp = np.where(comp == 0, lay, comp)
            extra.append((f"{method}: {len(layers)} layer(s)", comp))
        fig = crop_panels(stack, somas, nm, px_um, extra=extra)
```

and add `import dataclasses` plus `from neurites.assign import assign_neurites` at the top (remove the earlier duplicate `detect_somata` call).

- [ ] **Step 6: Run on real data, commit, CHECKPOINT 3**

Run: `cd neurites && uv run python scripts/qa_crops.py --section 3_MIA_vetrino3_s000 --top-parcels 5`

```bash
git add neurites/src/neurites/layers.py neurites/src/neurites/assign.py neurites/tests/test_layers.py neurites/tests/test_assign.py neurites/scripts/qa_crops.py
git commit -m "feat(data): neuron layers, flat baseline and method dispatch"
```

STOP and show the user the 5 comparison PNGs (min projection, soma/neurite, geodesic labels, flat labels). Ask which looks more like real single neurons, and whether `assign.max_arbor_um` (300 µm) is sensible. The user's choice sets `neurites.assign.method` in `config_v4.yaml` (default geodesic). Commit any change: `git commit -m "feat(config): neuron assignment method and arbor cap"`. Do not start Milestone 4 before the user approves.

---

## Milestone 4 — directions relative to the pia, tile pipeline, one full section

### Task 9: Pial surface and distance map

**Files:**
- Create: `neurites/src/neurites/pia.py`, `neurites/tests/test_pia.py`

**Interfaces:**
- Produces:
  - `pia.pial_surface(tissue: np.ndarray, labels: np.ndarray, px_um: float, tol_um: float) -> np.ndarray` — bool image (working grid): the tissue contour pixels lying within `tol_um` of the atlas brain surface (`labels > 0` boundary). The frame border never counts as an edge. Raises `ValueError("no pial surface")` when empty.
  - `pia.pia_distance_um(tissue, labels, px_um, tol_um) -> np.ndarray` — float32 distance (µm) to the nearest pial-surface pixel.

- [ ] **Step 1: Write the failing tests**

`neurites/tests/test_pia.py`:

```python
import numpy as np
import pytest

from neurites.pia import pia_distance_um, pial_surface


def _case():
    tissue = np.zeros((200, 200), bool)
    tissue[20:180, 50:180] = True            # hemisection: cut edge at col 50
    labels = np.zeros((200, 200), np.uint16)
    labels[20:180, 0:180] = 1                # atlas spans both hemispheres
    return tissue, labels


def test_cut_edge_is_not_pia():
    tissue, labels = _case()
    d = pia_distance_um(tissue, labels, 10.0, 100.0)
    assert d.dtype == np.float32
    assert d[22, 100] <= 30.0                 # next to the dorsal surface
    assert d[100, 52] > 700.0                 # next to the cut edge: pia is ~80 px away


def test_pia_pixels_lie_on_the_outer_surface():
    tissue, labels = _case()
    pia = pial_surface(tissue, labels, 10.0, 100.0)
    assert pia[20, 100] and pia[179, 100] and pia[100, 179]
    assert not pia[100, 50]


def test_no_pia_raises():
    tissue, _ = _case()
    with pytest.raises(ValueError, match="no pial surface"):
        pial_surface(tissue, np.zeros((200, 200), np.uint16), 10.0, 100.0)
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_pia.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.pia'`.

- [ ] **Step 3: Implement**

`neurites/src/neurites/pia.py`:

```python
"""Pial surface of a registered section and the distance map to it."""
from __future__ import annotations

import numpy as np
from scipy import ndimage


def _edge(mask: np.ndarray) -> np.ndarray:
    return mask & ~ndimage.binary_erosion(mask, border_value=1)


def pial_surface(tissue: np.ndarray, labels: np.ndarray, px_um: float,
                 tol_um: float) -> np.ndarray:
    """Tissue contour pixels that coincide (within tol_um) with the atlas brain
    surface. Cut edges (the hemisection midline), tears, ventricular holes and
    ventral truncation are tissue contours far from the atlas surface and drop out."""
    atlas_edge = _edge(labels > 0)
    near = ndimage.distance_transform_edt(~atlas_edge) * px_um <= tol_um
    pia = _edge(tissue) & near
    if not pia.any():
        raise ValueError("no pial surface")
    return pia


def pia_distance_um(tissue: np.ndarray, labels: np.ndarray, px_um: float,
                    tol_um: float) -> np.ndarray:
    pia = pial_surface(tissue, labels, px_um, tol_um)
    return (ndimage.distance_transform_edt(~pia) * px_um).astype(np.float32)
```

- [ ] **Step 4: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_pia.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```bash
git add neurites/src/neurites/pia.py neurites/tests/test_pia.py
git commit -m "feat(data): pial surface and distance map from tissue mask and atlas surface"
```

---

### Task 10: Per-neuron direction with the package

**Files:**
- Create: `neurites/src/neurites/direction.py`, `neurites/tests/test_direction.py`

**Interfaces:**
- Consumes: `directionality_quantification.process.analyze_segments` (signature `analyze_segments(regions, image_target, pixel_in_micron, raw_image=None, extract_thumbnails=False) -> DataFrame`; `image_target` is a distance-to-target map in **pixel units**).
- Produces: `direction.neuron_vectors(layers: list[np.ndarray], dist_px: np.ndarray, px_um: float, min_area_px: int) -> pd.DataFrame` with columns `soma_id, layer, area_px, centre_x_px, centre_y_px, has_vector, length_px, length_um, abs_angle_deg, rel_angle_deg, depth_um`; angle and length are NaN where `has_vector` is False.

- [ ] **Step 1: Write the failing tests**

`neurites/tests/test_direction.py`:

```python
import numpy as np
import pytest
from skimage.draw import disk

from neurites.direction import neuron_vectors

PX = 0.7


def _dist(h=260, w=200):
    return np.arange(h, dtype=np.float64)[:, None] * np.ones((1, w))   # pia = top edge


def _neuron(img, label, cy, cx, arms, r=6, width=3, length=80):
    rr, cc = disk((cy, cx), r, shape=img.shape)
    img[rr, cc] = label
    for dy, dx in arms:
        for t in range(length):
            y, x = cy + dy * t, cx + dx * t
            img[y - width // 2:y + width // 2 + 1, x - width // 2:x + width // 2 + 1] = label


def test_arbor_toward_pia_has_small_angle():
    img = np.zeros((260, 200), np.int32)
    _neuron(img, 1, 150, 100, [(-1, 0)])                 # extends up, pia is at the top
    df = neuron_vectors([img], _dist(), PX, 30)
    assert len(df) == 1 and bool(df.loc[0, "has_vector"])
    assert df.loc[0, "rel_angle_deg"] < 20
    assert df.loc[0, "depth_um"] == pytest.approx(150 * PX, rel=0.05)
    assert df.loc[0, "length_um"] > 40


def test_arbor_away_from_pia_has_large_angle():
    img = np.zeros((260, 200), np.int32)
    _neuron(img, 1, 60, 100, [(1, 0)])                   # extends down, away from the pia
    df = neuron_vectors([img], _dist(), PX, 30)
    assert df.loc[0, "rel_angle_deg"] > 160


def test_symmetric_neuron_has_no_vector_nan_angle():
    img = np.zeros((260, 200), np.int32)
    _neuron(img, 1, 130, 100, [(-1, 0), (1, 0), (0, -1), (0, 1)], length=50)
    df = neuron_vectors([img], _dist(), PX, 30)
    assert len(df) == 1 and not bool(df.loc[0, "has_vector"])
    assert np.isnan(df.loc[0, "rel_angle_deg"]) and np.isnan(df.loc[0, "length_um"])


def test_single_label_image_is_one_neuron_not_relabelled():
    img = np.zeros((260, 200), np.int32)
    _neuron(img, 7, 150, 100, [(-1, 0)])
    img[10:14, 10:14] = 7                                # a disconnected piece, same label
    df = neuron_vectors([img], _dist(), PX, 30)
    assert list(df["soma_id"]) == [7]                    # not split by connected components


def test_two_layers_and_small_regions_dropped():
    a = np.zeros((260, 200), np.int32)
    b = np.zeros((260, 200), np.int32)
    _neuron(a, 1, 150, 100, [(-1, 0)])
    _neuron(b, 2, 150, 100, [(1, 0)], length=60)
    b[5:7, 5:7] = 3                                      # 4 px speck < min_area_px
    df = neuron_vectors([a, b], _dist(), PX, 30)
    assert sorted(df["soma_id"]) == [1, 2] and sorted(df["layer"]) == [0, 1]


def test_no_regions_gives_empty_table_with_columns():
    df = neuron_vectors([np.zeros((10, 10), np.int32)], np.zeros((10, 10)), PX, 30)
    assert len(df) == 0 and "rel_angle_deg" in df.columns
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_direction.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.direction'`.

- [ ] **Step 3: Implement**

`neurites/src/neurites/direction.py`:

```python
"""Per-neuron arbor direction with directionality-quantification.

The package finds each region's centre (largest inscribed circle = soma), the
mean direction of its skeleton from that centre (a coherence-weighted vector)
and, given a distance-to-target map, the unsigned angle (0-180 deg) between that
vector and the direction toward the target (gradient of the distance map)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from directionality_quantification.process import analyze_segments
from skimage.measure import regionprops

COLUMNS = ["soma_id", "layer", "area_px", "centre_x_px", "centre_y_px", "has_vector",
           "length_px", "length_um", "abs_angle_deg", "rel_angle_deg", "depth_um"]


def neuron_vectors(layers: list[np.ndarray], dist_px: np.ndarray, px_um: float,
                   min_area_px: int) -> pd.DataFrame:
    """One row per neuron over all label layers. dist_px: distance to the pia in
    pixels of the layers' grid. Regions are built with regionprops directly (the
    package CLI would re-label a single-label image by connected components)."""
    frames = []
    for li, layer in enumerate(layers):
        regions = [r for r in regionprops(layer, intensity_image=(layer > 0))
                   if r.area >= min_area_px]
        if not regions:
            continue
        df = analyze_segments(regions, dist_px, px_um, raw_image=None,
                              extract_thumbnails=False)
        df["layer"] = li
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    raw = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({
        "soma_id": raw["Label"].astype(int),
        "layer": raw["layer"].astype(int),
        "area_px": raw["Area in px²"],
        "centre_x_px": raw["XC"],
        "centre_y_px": raw["YC"],
        "has_vector": raw["Length cell vector"] > 0,
        "length_px": raw["Length cell vector"],
        "length_um": raw["Length cell vector (um)"],
        "abs_angle_deg": raw["Absolute angle"],
        "rel_angle_deg": raw["Relative angle"],
        "depth_um": raw["Distance to target (um)"],
    })
    no_vec = ~out["has_vector"]
    out.loc[no_vec, ["length_px", "length_um", "abs_angle_deg", "rel_angle_deg"]] = np.nan
    return out[COLUMNS]
```

- [ ] **Step 4: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_direction.py -v`
Expected: 6 passed. If the symmetric-neuron test reports `has_vector` True, print `raw[["Length cell vector", "Radius biggest circle"]]`: the package only reports a vector when its length exceeds the inscribed radius, so a clearly non-zero length means the synthetic arms are not symmetric (check `_neuron` arm coordinates), not that the filter should change.

- [ ] **Step 5: Commit**

```bash
git add neurites/src/neurites/direction.py neurites/tests/test_direction.py
git commit -m "feat(model): per-neuron pia-relative direction via directionality-quantification"
```

---

### Task 11: Tiles, per-section inputs, tile analysis and one-section run (Checkpoint 4)

**Files:**
- Create: `neurites/src/neurites/tiling.py`, `neurites/src/neurites/inputs.py`, `neurites/src/neurites/tile.py`, `neurites/src/neurites/run_section.py`, `neurites/tests/test_tiling.py`, `neurites/tests/test_tile.py`

**Interfaces:**
- Consumes: everything above (`grid.GridMap`, `pia.pia_distance_um`, `soma.detect_somata`, `neurite.segment_neurites`, `assign.assign_neurites`, `direction.neuron_vectors`, `czi_io.*`, `config.*`).
- Produces:
  - `tiling.Tile(iy: int, ix: int, core: tuple[int,int,int,int], read: tuple[int,int,int,int])` (scene full-res px, `(y0, x0, y1, x1)`, half-open); `plan_tiles(scene_h, scene_w, core_px, halo_px) -> list[Tile]`; `tile_owns(tile, y, x) -> bool`; `tiles_with_tissue(tiles, tissue_tiff, gridmap, min_frac=0.01) -> list[Tile]`.
  - `inputs.SectionInputs(tissue_tiff, tissue_work, labels, boundary_um, gridmap, dist_work_um)` and `inputs.load_section_inputs(name, cfg) -> SectionInputs`.
  - `tile.StackResult(somas, layers, table)` and `tile.analyse_stack(stack, px_um, z_um, dist_px, cfg) -> StackResult` — pure; `table` = `direction.neuron_vectors` output plus `soma_y_px, soma_x_px, z_plane, soma_radius_um, centre_offset_um`.
  - `tile.process_tile(czi, ref, tile, inputs, cfg) -> pd.DataFrame` — neuron rows for the somata owned by the tile, columns: `section, tile_iy, tile_ix, soma_id, scene_y, scene_x, z_plane, soma_radius_um, parcel_id, boundary_um, near_boundary, has_vector, rel_angle_deg, abs_angle_deg, length_um, depth_um, centre_offset_um, area_px, layer`.
  - `run_section.run_section(section, cfg, *, tiles_filter=None, force=False, save_qa=True) -> dict` (the manifest) and a CLI.

- [ ] **Step 1: Write the failing tests (tiling and analyse_stack)**

`neurites/tests/test_tiling.py`:

```python
import numpy as np

from neurites.grid import GridMap
from neurites.tiling import plan_tiles, tile_owns, tiles_with_tissue


def test_tiles_cover_scene_and_cores_partition():
    tiles = plan_tiles(1000, 1700, core_px=400, halo_px=100)
    assert tiles[0].core[:2] == (0, 0)
    assert max(t.core[2] for t in tiles) == 1000 and max(t.core[3] for t in tiles) == 1700
    for t in tiles:
        y0, x0, y1, x1 = t.read
        assert y0 >= 0 and x0 >= 0 and y1 <= 1000 and x1 <= 1700
        assert y0 <= t.core[0] and y1 >= t.core[2]


def test_every_point_is_owned_by_exactly_one_tile():
    tiles = plan_tiles(1000, 1700, core_px=400, halo_px=100)
    rng = np.random.default_rng(0)
    pts = list(rng.integers(0, [1000, 1700], size=(300, 2)))
    pts += [np.array([399, 400]), np.array([400, 399]), np.array([400, 400]),
            np.array([0, 0]), np.array([999, 1699])]
    for y, x in pts:
        assert sum(tile_owns(t, y, x) for t in tiles) == 1


def test_tiles_with_tissue():
    tiles = plan_tiles(2000, 2000, core_px=1000, halo_px=200)
    tissue = np.zeros((100, 100), bool)
    tissue[:50, :50] = True                       # only the top-left core
    gm = GridMap((2000, 2000), (100, 100), (100, 100), (50, 50), "id", (0, 0), 0.347)
    keep = tiles_with_tissue(tiles, tissue, gm)
    assert [(t.iy, t.ix) for t in keep] == [(0, 0)]
```

`neurites/tests/test_tile.py`:

```python
import numpy as np
from skimage.draw import disk

from neurites.config import NeuritesConfig
from neurites.tile import analyse_stack

PX, ZUM = 0.7, 5.0


def _stack_with_neuron():
    rng = np.random.default_rng(0)
    st = np.clip(200 + rng.normal(0, 3, (8, 200, 200)), 0, 255).astype(np.uint8)
    rr, cc = disk((120, 100), 9, shape=(200, 200))
    for z in (3, 4, 5):
        st[z][rr, cc] = 20
        st[z, 25:120, 99:102] = 40               # dendrite going up (toward the pia at the top)
    return st


def test_analyse_stack_finds_neuron_pointing_to_pia():
    dist_px = np.arange(200, dtype=np.float64)[:, None] * np.ones((1, 200))
    res = analyse_stack(_stack_with_neuron(), PX, ZUM, dist_px, NeuritesConfig())
    assert len(res.somas) == 1
    assert len(res.table) == 1
    row = res.table.iloc[0]
    assert bool(row["has_vector"]) and row["rel_angle_deg"] < 30
    assert abs(row["soma_x_px"] - 100) < 3 and abs(row["soma_y_px"] - 120) < 3
    assert row["centre_offset_um"] < 15


def test_empty_stack_gives_empty_result():
    st = np.full((4, 60, 60), 200, np.uint8)
    res = analyse_stack(st, PX, ZUM, np.zeros((60, 60)), NeuritesConfig())
    assert res.somas == [] and len(res.table) == 0 and res.layers == []
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_tiling.py tests/test_tile.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.tiling'`.

- [ ] **Step 3: Implement `tiling.py`**

```python
"""Tile plan on the CZI scene grid: core + halo, ownership by soma position."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neurites.grid import GridMap


@dataclass(frozen=True)
class Tile:
    iy: int
    ix: int
    core: tuple[int, int, int, int]        # y0, x0, y1, x1 (scene px, half-open)
    read: tuple[int, int, int, int]        # core grown by the halo, clipped to the scene


def plan_tiles(scene_h: int, scene_w: int, core_px: int, halo_px: int) -> list[Tile]:
    tiles = []
    for iy, y0 in enumerate(range(0, scene_h, core_px)):
        for ix, x0 in enumerate(range(0, scene_w, core_px)):
            y1, x1 = min(y0 + core_px, scene_h), min(x0 + core_px, scene_w)
            read = (max(0, y0 - halo_px), max(0, x0 - halo_px),
                    min(scene_h, y1 + halo_px), min(scene_w, x1 + halo_px))
            tiles.append(Tile(iy, ix, (y0, x0, y1, x1), read))
    return tiles


def tile_owns(tile: Tile, y: float, x: float) -> bool:
    y0, x0, y1, x1 = tile.core
    return y0 <= y < y1 and x0 <= x < x1


def tiles_with_tissue(tiles: list[Tile], tissue_tiff: np.ndarray, gridmap: GridMap,
                      min_frac: float = 0.01) -> list[Tile]:
    """Tiles whose core footprint holds at least min_frac tissue (sampled on a
    16 x 16 grid of scene points mapped into the TIFF)."""
    keep = []
    H, W = tissue_tiff.shape
    for t in tiles:
        y0, x0, y1, x1 = t.core
        ys = np.linspace(y0, y1 - 1, 16)[:, None] * np.ones((1, 16))
        xs = np.linspace(x0, x1 - 1, 16)[None, :] * np.ones((16, 1))
        ty, tx = gridmap.scene_to_tiff(ys, xs)
        ok = (ty >= 0) & (ty <= H - 1) & (tx >= 0) & (tx <= W - 1)
        iy = np.clip(np.rint(ty).astype(int), 0, H - 1)
        ix = np.clip(np.rint(tx).astype(int), 0, W - 1)
        frac = float((tissue_tiff[iy, ix] & ok).mean())
        if frac >= min_frac:
            keep.append(t)
    return keep
```

- [ ] **Step 4: Implement `tile.py` (pure part first) and `inputs.py`**

`neurites/src/neurites/tile.py`:

```python
"""Analysis of one tile: segmentation, assignment, direction, parcel lookup."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage

from neurites.assign import assign_neurites
from neurites.config import NeuritesConfig
from neurites.czi_io import SceneRef, read_gray_stack
from neurites.direction import neuron_vectors
from neurites.inputs import SectionInputs
from neurites.neurite import segment_neurites
from neurites.soma import Soma, detect_somata
from neurites.tiling import Tile, tile_owns

logger = logging.getLogger(__name__)

NEURON_COLUMNS = ["section", "tile_iy", "tile_ix", "soma_id", "scene_y", "scene_x",
                  "z_plane", "soma_radius_um", "parcel_id", "boundary_um",
                  "near_boundary", "has_vector", "rel_angle_deg", "abs_angle_deg",
                  "length_um", "depth_um", "centre_offset_um", "area_px", "layer"]


@dataclass(frozen=True)
class StackResult:
    somas: list[Soma]
    layers: list[np.ndarray]
    table: pd.DataFrame


def analyse_stack(stack: np.ndarray, px_um: float, z_um: float,
                  dist_px: np.ndarray, cfg: NeuritesConfig) -> StackResult:
    """Pure analysis of a gray stack (z, y, x): somata, neurites, neuron label
    layers and one table row per neuron (stack-pixel coordinates)."""
    somas, soma_labels = detect_somata(stack, px_um, cfg.soma)
    if not somas:
        return StackResult([], [], pd.DataFrame())
    neurite = segment_neurites(stack, px_um, cfg.neurite)
    layers = assign_neurites(neurite, soma_labels, px_um, z_um, cfg.assign)
    vec = neuron_vectors(layers, dist_px, px_um, cfg.stats.min_area_px)
    if vec.empty:
        return StackResult(somas, layers, vec)
    info = pd.DataFrame([{"soma_id": s.label, "soma_y_px": s.y, "soma_x_px": s.x,
                          "z_plane": s.z, "soma_radius_um": s.radius_um} for s in somas])
    table = vec.merge(info, on="soma_id", how="left")
    table["centre_offset_um"] = px_um * np.hypot(table["centre_x_px"] - table["soma_x_px"],
                                                 table["centre_y_px"] - table["soma_y_px"])
    return StackResult(somas, layers, table)


def _dist_for_tile(inputs: SectionInputs, tile: Tile, shape_hw: tuple[int, int],
                   scale: float, px_um: float) -> np.ndarray:
    """Distance to the pia (pixels of the tile grid) by sampling the working-grid map."""
    ys = tile.read[0] + np.arange(shape_hw[0]) / scale
    xs = tile.read[1] + np.arange(shape_hw[1]) / scale
    wy, wx = inputs.gridmap.scene_to_work(ys[:, None], xs[None, :])
    coords = np.stack([np.broadcast_to(wy, shape_hw), np.broadcast_to(wx, shape_hw)])
    d_um = ndimage.map_coordinates(inputs.dist_work_um, coords, order=1, mode="nearest")
    return d_um.astype(np.float64) / px_um


def process_tile(czi, ref: SceneRef, tile: Tile, inputs: SectionInputs, section: str,
                 cfg: NeuritesConfig) -> pd.DataFrame:
    scale = cfg.io.scale
    y0, x0, y1, x1 = tile.read
    stack = read_gray_stack(czi, ref, y0, x0, y1 - y0, x1 - x0, scale, cfg.io.z_workers)
    px_um = ref.um_per_px / scale
    dist_px = _dist_for_tile(inputs, tile, stack.shape[1:], scale, px_um)
    res = analyse_stack(stack, px_um, ref.z_um, dist_px, cfg)
    if len(res.somas) > cfg.tile.max_somata:
        logger.warning("tile %d,%d: %d somata (> %d), flagged", tile.iy, tile.ix,
                       len(res.somas), cfg.tile.max_somata)
    t = res.table
    if t.empty:
        return pd.DataFrame(columns=NEURON_COLUMNS)
    t = t.copy()
    t["scene_y"] = y0 + t["soma_y_px"] / scale
    t["scene_x"] = x0 + t["soma_x_px"] / scale
    t = t[[tile_owns(tile, y, x) for y, x in zip(t["scene_y"], t["scene_x"])]].copy()
    if t.empty:
        return pd.DataFrame(columns=NEURON_COLUMNS)
    wy, wx = inputs.gridmap.scene_to_work(t["scene_y"].to_numpy(), t["scene_x"].to_numpy())
    iy = np.clip(np.rint(wy).astype(int), 0, inputs.labels.shape[0] - 1)
    ix = np.clip(np.rint(wx).astype(int), 0, inputs.labels.shape[1] - 1)
    t["parcel_id"] = inputs.labels[iy, ix].astype(int)
    t["boundary_um"] = inputs.boundary_um[iy, ix]
    t["near_boundary"] = t["boundary_um"] < cfg.stats.boundary_um
    far = t["depth_um"] > cfg.pia.max_distance_um
    t.loc[far, ["rel_angle_deg", "abs_angle_deg"]] = np.nan
    t["section"], t["tile_iy"], t["tile_ix"] = section, tile.iy, tile.ix
    return t[NEURON_COLUMNS].reset_index(drop=True)
```

`neurites/src/neurites/inputs.py`:

```python
"""Registration outputs a section's analysis needs (read from disk)."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import tifffile
from skimage.transform import resize

from neurites.config import REPO_ROOT, NeuritesConfig
from neurites.grid import GridMap, gridmap_from_record
from neurites.pia import pia_distance_um


@dataclass(frozen=True)
class SectionInputs:
    tissue_tiff: np.ndarray       # bool, TIFF grid (masks_v2)
    tissue_work: np.ndarray       # bool, working grid
    labels: np.ndarray            # uint16 WHS labels, working grid
    boundary_um: np.ndarray       # float32 distance to the nearest parcel boundary
    gridmap: GridMap
    dist_work_um: np.ndarray      # float32 distance to the pia (um), working grid


def load_section_inputs(name: str, cfg: NeuritesConfig, scene_rec: dict,
                        ref_um: float) -> SectionInputs:
    parcels = REPO_ROOT / "v4" / "parcels"
    labels = tifffile.imread(parcels / f"{name}_labels.tif")
    boundary = tifffile.imread(parcels / f"{name}_boundary_um.tif").astype(np.float32)
    tissue_tiff = tifffile.imread(REPO_ROOT / "masks_v2" / f"{name}_mask.tif") > 0
    tissue_work = resize(tissue_tiff.astype(np.float32), labels.shape, order=1,
                         anti_aliasing=True) > 0.5
    gm = gridmap_from_record(scene_rec, labels.shape, ref_um)
    work_px_um = gm.um_per_tiff_px * tissue_tiff.shape[0] / labels.shape[0]
    dist = pia_distance_um(tissue_work, labels, work_px_um, cfg.pia.atlas_tolerance_um)
    return SectionInputs(tissue_tiff, tissue_work, labels, boundary, gm, dist)
```

- [ ] **Step 5: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_tiling.py tests/test_tile.py -v`
Expected: all pass. If `test_analyse_stack_finds_neuron_pointing_to_pia` finds 0 somata, the Task 4/5 defaults were tuned at Checkpoint 2 to real data: relax the synthetic soma (radius, darkness) rather than the thresholds, unless the user's tuned thresholds are visibly wrong for a clean disk of 12 µm.

- [ ] **Step 6: Implement `run_section.py`**

```python
"""Run one section: tiles -> neuron rows -> manifest -> <name>_neurons.csv."""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from aicspylibczi import CziFile

from neurites.config import REPO_ROOT, NeuritesConfig, load_config
from neurites.czi_io import scene_ref
from neurites.inputs import SectionInputs, load_section_inputs
from neurites.sections import Section, list_sections
from neurites.tile import NEURON_COLUMNS, process_tile
from neurites.tiling import plan_tiles, tiles_with_tissue

logger = logging.getLogger(__name__)


def _atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def run_section(section: Section, cfg: NeuritesConfig, *, tiles_filter=None,
                force: bool = False, save_qa: bool = True) -> dict:
    out = REPO_ROOT / cfg.io.out_dir / section.name
    tiles_dir = out / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"section": section.name, "status": "failed", "failed_tiles": [],
                      "n_tiles": 0, "n_neurons": 0, "flags": []}
    t_start = time.time()
    try:
        recs = json.load(open(REPO_ROOT / cfg.io.out_dir / "scene_map.json"))
        rec = recs[section.name]
        if rec["ncc"] < cfg.io.ncc_min:
            manifest["flags"].append(f"low scene match ncc={rec['ncc']:.2f}")
        czi = CziFile(rec["czi"])
        ref = scene_ref(czi, Path(rec["czi"]), rec["scene"])
        inputs = load_section_inputs(section.name, cfg, rec, ref.um_per_px)
        core_px = int(cfg.tile.core_um / ref.um_per_px)
        halo_px = int(cfg.tile.halo_um / ref.um_per_px)
        tiles = tiles_with_tissue(plan_tiles(ref.h, ref.w, core_px, halo_px),
                                  inputs.tissue_tiff, inputs.gridmap)
        if tiles_filter:
            tiles = [t for t in tiles if (t.iy, t.ix) in tiles_filter]
        manifest["n_tiles"] = len(tiles)
        for tile in tiles:
            csv = tiles_dir / f"tile_{tile.iy:02d}_{tile.ix:02d}.csv"
            if csv.exists() and not force:
                continue
            for attempt in (1, 2):
                try:
                    df = process_tile(czi, ref, tile, inputs, section.name, cfg)
                    df.to_csv(csv, index=False)
                    break
                except Exception:                            # noqa: BLE001 - retry once
                    logger.exception("tile %d,%d attempt %d failed", tile.iy, tile.ix, attempt)
                    if attempt == 2:
                        manifest["failed_tiles"].append([tile.iy, tile.ix])
        frames = [pd.read_csv(p) for p in sorted(tiles_dir.glob("tile_*.csv"))
                  if p.stat().st_size > 0]
        neurons = pd.concat(frames, ignore_index=True) if frames else \
            pd.DataFrame(columns=NEURON_COLUMNS)
        neurons.to_csv(out.parent / f"{section.name}_neurons.csv", index=False)
        manifest["n_neurons"] = int(len(neurons))
        if manifest["n_tiles"] and len(manifest["failed_tiles"]) / manifest["n_tiles"] > 0.02:
            manifest["flags"].append("more than 2% of tiles failed")
        manifest["status"] = "complete" if not manifest["failed_tiles"] else "partial"
    except Exception as exc:                                 # noqa: BLE001 - recorded, not hidden
        logger.exception("section %s failed", section.name)
        manifest["error"] = f"{type(exc).__name__}: {exc}"
    manifest["seconds"] = round(time.time() - t_start, 1)
    _atomic_json(out / "manifest.json", manifest)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", required=True)
    ap.add_argument("--tile", type=int, nargs=2, action="append", metavar=("IY", "IX"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    sec = next(s for s in list_sections() if s.name == args.section)
    flt = {tuple(t) for t in args.tile} if args.tile else None
    m = run_section(sec, cfg, tiles_filter=flt, force=args.force)
    logger.info("%s", json.dumps(m))
    return 0 if m["status"] in ("complete", "partial") else 1


if __name__ == "__main__":
    raise SystemExit(main())
```

(`save_qa` is accepted for the review task and wired in Task 14, where `process_tile` additionally returns the tile's minimum projection and label composite; until then it is unused.)

- [ ] **Step 7: Run on real data — one tile, then the section**

Run: `cd neurites && uv run python -m neurites.run_section --section 3_MIA_vetrino3_s000 --tile 2 3` (pick a tissue tile; the log lists the tile grid when the first run starts — if `--tile` matches nothing the manifest shows `n_tiles: 0`).
Check `v4/neurites/3_MIA_vetrino3_s000/tiles/tile_02_03.csv`: neurons with plausible `parcel_id`, `rel_angle_deg` in 0-180, `centre_offset_um` mostly < 15.
Then the whole section in the background: `uv run python -m neurites.run_section --section 3_MIA_vetrino3_s000` and read `manifest.json` (`seconds`, `n_neurons`, `failed_tiles`, `flags`).

- [ ] **Step 8: Commit code**

```bash
git add neurites/src/neurites/tiling.py neurites/src/neurites/inputs.py neurites/src/neurites/tile.py neurites/src/neurites/run_section.py neurites/tests/test_tiling.py neurites/tests/test_tile.py
git commit -m "feat(workflow): tile pipeline and single-section runner"
```

- [ ] **Step 9: CHECKPOINT 4 — stop and report to the user**

Report for `3_MIA_vetrino3_s000`: wall-clock time, tiles processed/failed, neurons found, fraction with a valid vector, the median `centre_offset_um`, histogram of `rel_angle_deg` in S1 (parcels 417-429) — expectation: most pyramidal arbors point toward the pia (angle near 0° or the apical-dendrite direction), basal arbors spread. Show 2-3 crops with arrows (use `scripts/qa_crops.py` extended by the user's request if wanted). Commit outputs: `git add -f v4/neurites/3_MIA_vetrino3_s000_neurons.csv v4/neurites/3_MIA_vetrino3_s000/manifest.json && git commit -m "docs(data): neurite vectors of one reference section"`. Do not start the batch before the user approves.

---

## Milestone 5 — parcel statistics, batch run, review page

### Task 12: Per-parcel statistics

**Files:**
- Create: `neurites/src/neurites/aggregate.py`, `neurites/tests/test_aggregate.py`

**Interfaces:**
- Consumes: the neurons CSV columns of Task 11 (`parcel_id, has_vector, rel_angle_deg, length_um, depth_um, near_boundary`).
- Produces:
  - `aggregate.parcel_stats(neurons: pd.DataFrame, min_n: int) -> pd.DataFrame` — one row per `parcel_id > 0`: `parcel_id, n_neurons, n_angle, mean_angle_deg, sd_angle_deg, mean_cos, frac_toward, frac_away, mean_length_um, median_length_um, mean_depth_um, frac_near_boundary`. `n_neurons` counts every neuron in the parcel; all angle, length and depth statistics use only neurons with a valid angle and are NaN when `n_angle < min_n`. `mean_cos` = mean of cos(angle) (+1: all toward the pia, -1: all away, 0: tangential or random); `frac_toward` = share with angle < 45°, `frac_away` = share with angle > 135°.
  - `aggregate.write_section_tables(name: str, cfg: NeuritesConfig, repo_root: Path = REPO_ROOT) -> Path` — reads `<out_dir>/<name>_neurons.csv`, writes `<out_dir>/<name>_parcels.csv` with a `parcel_name` column from `v4/parcels/<name>_parcels.csv`.
  - `aggregate.animal_group(name: str) -> tuple[str, str]` — `("3", "MIA")` for `3_MIA_vetrino3_s000`, `("5", "Sham")` for `5_MIA_Sham_Vetrino7_s002`.
  - `aggregate.collect_parcel_tables(out_root: Path) -> pd.DataFrame` — concatenates every `*_parcels.csv` with `section, series, animal, group` columns and writes `parcel_stats_all.csv` next to them.

- [ ] **Step 1: Write the failing tests**

`neurites/tests/test_aggregate.py`:

```python
import numpy as np
import pandas as pd
import pytest

from neurites.aggregate import animal_group, collect_parcel_tables, parcel_stats


def _df(angles, parcel=5, length=50.0):
    return pd.DataFrame({
        "parcel_id": parcel, "has_vector": ~pd.isna(angles),
        "rel_angle_deg": angles, "length_um": np.where(pd.isna(angles), np.nan, length),
        "depth_um": 300.0, "near_boundary": False})


def test_polarity_extremes():
    toward = parcel_stats(_df([0.0] * 12), 10).iloc[0]
    away = parcel_stats(_df([180.0] * 12), 10).iloc[0]
    tang = parcel_stats(_df([90.0] * 12), 10).iloc[0]
    assert toward.mean_cos == pytest.approx(1.0) and toward.frac_toward == 1.0
    assert away.mean_cos == pytest.approx(-1.0) and away.frac_away == 1.0
    assert tang.mean_cos == pytest.approx(0.0, abs=1e-9)
    assert toward.mean_angle_deg == 0.0 and toward.n_angle == 12


def test_few_valid_angles_give_nan_but_count_neurons():
    ang = [10.0] * 4 + [np.nan] * 20                     # 24 neurons, 4 valid angles
    r = parcel_stats(_df(ang), 10).iloc[0]
    assert r.n_neurons == 24 and r.n_angle == 4
    assert np.isnan(r.mean_angle_deg) and np.isnan(r.mean_cos) and np.isnan(r.mean_length_um)


def test_parcel_zero_excluded_and_groups_separate():
    df = pd.concat([_df([0.0] * 12, parcel=5), _df([180.0] * 12, parcel=7),
                    _df([90.0] * 12, parcel=0)])
    out = parcel_stats(df, 10)
    assert sorted(out.parcel_id) == [5, 7]


def test_animal_group():
    assert animal_group("3_MIA_vetrino3_s000") == ("3", "MIA")
    assert animal_group("5_MIA_Sham_Vetrino7_s002") == ("5", "Sham")


def test_collect_parcel_tables(tmp_path):
    for n in ("3_MIA_vetrino3_s000", "5_MIA_Sham_Vetrino1_s001"):
        pd.DataFrame({"parcel_id": [5], "n_neurons": [30]}).to_csv(
            tmp_path / f"{n}_parcels.csv", index=False)
    allp = collect_parcel_tables(tmp_path)
    assert set(allp["group"]) == {"MIA", "Sham"}
    assert set(allp["series"]) == {"3_MIA_vetrino3", "5_MIA_Sham_Vetrino1"}
    assert (tmp_path / "parcel_stats_all.csv").exists()
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_aggregate.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.aggregate'`.

- [ ] **Step 3: Implement**

`neurites/src/neurites/aggregate.py`:

```python
"""Per-parcel statistics of neuron direction relative to the pia."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from neurites.config import REPO_ROOT, NeuritesConfig
from neurites.sections import series_of

STAT_COLUMNS = ["parcel_id", "n_neurons", "n_angle", "mean_angle_deg", "sd_angle_deg",
                "mean_cos", "frac_toward", "frac_away", "mean_length_um",
                "median_length_um", "mean_depth_um", "frac_near_boundary"]


def parcel_stats(neurons: pd.DataFrame, min_n: int) -> pd.DataFrame:
    rows = []
    for pid, g in neurons[neurons["parcel_id"] > 0].groupby("parcel_id"):
        valid = g[g["rel_angle_deg"].notna()]
        ang = valid["rel_angle_deg"].to_numpy(float)
        ok = ang.size >= min_n
        nan = float("nan")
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
        })
    return pd.DataFrame(rows, columns=STAT_COLUMNS)


def _parcel_names(name: str, repo_root: Path) -> dict[int, str]:
    p = repo_root / "v4" / "parcels" / f"{name}_parcels.csv"
    if not p.exists():
        return {}
    return {int(r["label_id"]): r["name"] for r in csv.DictReader(open(p))}


def write_section_tables(name: str, cfg: NeuritesConfig,
                         repo_root: Path = REPO_ROOT) -> Path:
    out_dir = repo_root / cfg.io.out_dir
    neurons = pd.read_csv(out_dir / f"{name}_neurons.csv")
    stats = parcel_stats(neurons, cfg.stats.min_neurons)
    stats.insert(1, "parcel_name", stats["parcel_id"].map(_parcel_names(name, repo_root)))
    out = out_dir / f"{name}_parcels.csv"
    stats.to_csv(out, index=False)
    return out


def animal_group(name: str) -> tuple[str, str]:
    return name.split("_")[0], ("Sham" if "_sham_" in name.lower() else "MIA")


def collect_parcel_tables(out_root: Path) -> pd.DataFrame:
    frames = []
    for p in sorted(out_root.glob("*_parcels.csv")):
        name = p.name[: -len("_parcels.csv")]
        df = pd.read_csv(p)
        animal, group = animal_group(name)
        df.insert(0, "section", name)
        df.insert(1, "series", series_of(name)[0])
        df.insert(2, "animal", animal)
        df.insert(3, "group", group)
        frames.append(df)
    allp = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    allp.to_csv(out_root / "parcel_stats_all.csv", index=False)
    return allp
```

- [ ] **Step 4: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_aggregate.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```bash
git add neurites/src/neurites/aggregate.py neurites/tests/test_aggregate.py
git commit -m "feat(workflow): per-parcel pia-relative direction statistics"
```

---

### Task 13: Resumable batch runner

**Files:**
- Create: `neurites/src/neurites/batch.py`, `neurites/tests/test_batch.py`

**Interfaces:**
- Consumes: `run_section.run_section`, `aggregate.write_section_tables`, `aggregate.collect_parcel_tables`, `sections.list_sections`.
- Produces: `batch.pending_sections(sections: list[Section], out_root: Path, force: bool = False) -> list[Section]` (sections without a `complete` manifest; `partial`/`failed` ones are re-run, and their existing tile CSVs are reused); `batch.run_batch(names: list[str], workers: int, force: bool) -> dict[str, dict]` (manifests by section) and a CLI `python -m neurites.batch [--workers N] [--force] [--only NAME ...]`.

- [ ] **Step 1: Write the failing test**

`neurites/tests/test_batch.py`:

```python
import json
from pathlib import Path

from neurites.batch import pending_sections
from neurites.sections import Section


def _sec(name):
    return Section(name, name.rsplit("_s", 1)[0], 0, "MIA", Path(f"{name}.tif"))


def test_pending_skips_only_complete(tmp_path):
    secs = [_sec(f"3_MIA_vetrino1_s00{i}") for i in range(4)]
    for s, status in zip(secs[:3], ("complete", "partial", "failed")):
        (tmp_path / s.name).mkdir()
        (tmp_path / s.name / "manifest.json").write_text(json.dumps({"status": status}))
    todo = pending_sections(secs, tmp_path)
    assert [s.name for s in todo] == [secs[1].name, secs[2].name, secs[3].name]
    assert len(pending_sections(secs, tmp_path, force=True)) == 4
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_batch.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.batch'`.

- [ ] **Step 3: Implement**

`neurites/src/neurites/batch.py`:

```python
"""Batch over all registered sections; resumable, per-section failure isolated."""
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from neurites.aggregate import collect_parcel_tables, write_section_tables
from neurites.config import REPO_ROOT, load_config
from neurites.run_section import run_section
from neurites.sections import Section, list_sections

logger = logging.getLogger(__name__)


def pending_sections(sections: list[Section], out_root: Path,
                     force: bool = False) -> list[Section]:
    todo = []
    for s in sections:
        m = out_root / s.name / "manifest.json"
        if not force and m.exists() and json.load(open(m)).get("status") == "complete":
            continue
        todo.append(s)
    return todo


def _run_one(name: str, force: bool) -> dict:
    cfg = load_config()
    sec = next(s for s in list_sections() if s.name == name)
    m = run_section(sec, cfg, force=force)
    if m["status"] in ("complete", "partial"):
        write_section_tables(name, cfg)
    return m


def run_batch(names: list[str], workers: int, force: bool) -> dict[str, dict]:
    results: dict[str, dict] = {}
    with ProcessPoolExecutor(workers) as ex:
        futs = {n: ex.submit(_run_one, n, force) for n in names}
        for n, fut in futs.items():
            try:
                results[n] = fut.result()
            except Exception as exc:                          # noqa: BLE001 - isolate sections
                logger.exception("section %s crashed", n)
                results[n] = {"section": n, "status": "failed", "error": repr(exc)}
            logger.info("%s: %s", n, results[n].get("status"))
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    out_root = REPO_ROOT / cfg.io.out_dir
    sections = [s for s in list_sections() if not args.only or s.name in args.only]
    todo = pending_sections(sections, out_root, args.force)
    logger.info("%d of %d sections to run", len(todo), len(sections))
    results = run_batch([s.name for s in todo], args.workers, args.force)
    collect_parcel_tables(out_root)
    bad = {n: (m.get("status"), m.get("error"), m.get("flags")) for n, m in results.items()
           if m.get("status") != "complete" or m.get("flags")}
    logger.info("done: %d complete, attention needed for %d: %s",
                sum(m.get("status") == "complete" for m in results.values()), len(bad), bad)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_batch.py -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```bash
git add neurites/src/neurites/batch.py neurites/tests/test_batch.py
git commit -m "feat(workflow): resumable batch runner with per-section isolation"
```

---

### Task 14: Review page, QA bundles, batch run and documentation

**Files:**
- Create: `neurites/scripts/render_review.py`, `neurites/tests/test_review_kind.py`, `neurites/tests/test_layers.py` (append), `neurites/README.md`
- Modify: `neurites/src/neurites/layers.py` (add `composite_layers`), `neurites/src/neurites/tile.py` (`process_tile` writes the QA bundle), `neurites/src/neurites/run_section.py` (pass `qa_path`), `review_gui.py` (`--kind neurites`)

**Interfaces:**
- Produces:
  - `layers.composite_layers(layers: list[np.ndarray]) -> np.ndarray` — int32 image, first layer wins, later layers fill empty pixels (empty list → shape `(0, 0)`).
  - `tile.process_tile(czi, ref, tile, inputs, section, cfg, qa_path: Path | None = None)` — when `qa_path` is given, saves `np.savez_compressed(qa_path, gray_min=<uint8 min projection>, labels=<composite int32>, origin=[y0, x0], scale=scale)`; the QA bundle holds the tile's *read* region (core + halo).
  - `review_gui.py`: new module constants/functions `KIND`, `COMMIT_PATH`, `use_kind(kind)`, `neurite_metrics()`, `overlay_metrics()` (the former `slice_metrics`), `image_path(name)`; CLI `--kind {overlay,neurites}`; scores for the neurite kind go to `reviews/neurite_scores.json`, images from `v4/neurites/review/<name>.png`.
  - `scripts/render_review.py --section NAME` / `--all` — a 2x2 PNG of the four densest 333 µm cells (distinct parcels), with neuron outlines coloured by relative angle (green = toward the pia, yellow = tangential, red = away) and an arrow per neuron from its soma along its vector.

- [ ] **Step 1: Write the failing tests**

Append to `neurites/tests/test_layers.py`:

```python
from neurites.layers import composite_layers


def test_composite_first_layer_wins():
    a = np.zeros((6, 6), np.int32); a[1:3, 1:3] = 1
    b = np.zeros((6, 6), np.int32); b[2:5, 2:5] = 2
    c = composite_layers([a, b])
    assert c[1, 1] == 1 and c[2, 2] == 1 and c[4, 4] == 2 and c[0, 0] == 0
    assert composite_layers([]).shape == (0, 0)
```

`neurites/tests/test_review_kind.py`:

```python
import json
import sys

import pytest

from neurites.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT))
import review_gui as R                                   # noqa: E402  (stdlib-only module)


@pytest.fixture
def neurite_kind(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "V4", tmp_path)
    base = tmp_path / "neurites"
    (base / "3_MIA_vetrino3_s000").mkdir(parents=True)
    (base / "review").mkdir()
    (base / "3_MIA_vetrino3_s000" / "manifest.json").write_text(json.dumps(
        {"section": "3_MIA_vetrino3_s000", "status": "complete", "n_neurons": 12,
         "failed_tiles": [[1, 2]]}))
    (base / "3_MIA_vetrino3_s000_neurons.csv").write_text("a\n1\n")
    (base / "review" / "3_MIA_vetrino3_s000.png").write_bytes(b"png")
    R.use_kind("neurites")
    yield base
    R.use_kind("overlay")


def test_neurite_metrics(neurite_kind):
    m = R.slice_metrics()
    assert list(m) == ["3_MIA_vetrino3_s000"]
    assert m["3_MIA_vetrino3_s000"]["n_neurons"] == 12
    assert m["3_MIA_vetrino3_s000"]["failed_tiles"] == 1
    assert m["3_MIA_vetrino3_s000"]["transform_sha"]
    assert R.image_path("3_MIA_vetrino3_s000").name == "3_MIA_vetrino3_s000.png"
    assert R.SCORES.name == "neurite_scores.json" and R.COMMIT_PATH == "v4/neurites"


def test_incomplete_sections_not_listed(neurite_kind):
    (neurite_kind / "3_MIA_vetrino3_s000" / "manifest.json").write_text(
        json.dumps({"section": "3_MIA_vetrino3_s000", "status": "failed"}))
    assert R.slice_metrics() == {}
```

- [ ] **Step 2: Run to verify failure**

Run: `cd neurites && uv run pytest tests/test_layers.py tests/test_review_kind.py -v`
Expected: FAIL (`ImportError: cannot import name 'composite_layers'`; `AttributeError: module 'review_gui' has no attribute 'use_kind'`).

- [ ] **Step 3: Implement layers and the tile QA bundle**

Append to `neurites/src/neurites/layers.py`:

```python
def composite_layers(layers: list[np.ndarray]) -> np.ndarray:
    """One label image from the layers: the first layer wins, later ones fill gaps."""
    if not layers:
        return np.zeros((0, 0), np.int32)
    out = layers[0].copy()
    for lay in layers[1:]:
        out = np.where(out == 0, lay, out)
    return out
```

In `neurites/src/neurites/tile.py`: change the signature and add the QA save just before the ownership filtering:

```python
def process_tile(czi, ref: SceneRef, tile: Tile, inputs: SectionInputs, section: str,
                 cfg: NeuritesConfig, qa_path: Path | None = None) -> pd.DataFrame:
    ...
    res = analyse_stack(stack, px_um, ref.z_um, dist_px, cfg)
    if qa_path is not None and res.layers:
        qa_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(qa_path, gray_min=stack.min(axis=0),
                            labels=composite_layers(res.layers),
                            origin=np.array([y0, x0]), scale=scale)
```

with `from pathlib import Path` and `from neurites.layers import composite_layers` added to the imports.

In `neurites/src/neurites/run_section.py`, inside the retry loop, call:

```python
                    qa = (out / "qa" / f"tile_{tile.iy:02d}_{tile.ix:02d}.npz") if save_qa else None
                    df = process_tile(czi, ref, tile, inputs, section.name, cfg, qa)
```

- [ ] **Step 4: Implement the review kind in `review_gui.py`**

Edit `review_gui.py` (standard library only; keep the overlay behaviour unchanged):

1. After `PAGE = ROOT / "review_gui.html"` add:

```python
KIND = "overlay"                     # "overlay" (registration) or "neurites"
COMMIT_PATH = "v4/reports"           # whose last commit tags a review


def use_kind(kind: str) -> None:
    """Switch the app to another review kind (call before serving)."""
    global KIND, SCORES, COMMIT_PATH
    KIND = kind
    if kind == "neurites":
        SCORES = ROOT / "reviews" / "neurite_scores.json"
        COMMIT_PATH = "v4/neurites"
    else:
        SCORES = ROOT / "reviews" / "overlay_scores.json"
        COMMIT_PATH = "v4/reports"
```

2. In `outputs_commit()` replace both `"v4/reports"` literals by `COMMIT_PATH`.

3. Rename the existing `def slice_metrics()` to `def overlay_metrics()` and add below it:

```python
def neurite_metrics() -> Dict[str, Dict[str, Any]]:
    """Per-section metrics of the neurite outputs (sections with a review image).
    transform_sha is the neurons CSV fingerprint: the score is kept while the
    section's neuron table is unchanged."""
    out: Dict[str, Dict[str, Any]] = {}
    base = V4 / "neurites"
    for p in sorted(base.glob("*/manifest.json")):
        m = json.load(open(p))
        name = m["section"]
        if m.get("status") not in ("complete", "partial"):
            continue
        if not (base / "review" / f"{name}.png").exists():
            continue
        csv = base / f"{name}_neurons.csv"
        out[name] = {"n_neurons": m["n_neurons"],
                     "failed_tiles": len(m["failed_tiles"]),
                     "final_stage": "neurites", "final_nmi": None, "tissue_dice": None,
                     "transform_sha": (hashlib.sha1(csv.read_bytes()).hexdigest()
                                       if csv.exists() else None)}
    return out


def slice_metrics() -> Dict[str, Dict[str, Any]]:
    return neurite_metrics() if KIND == "neurites" else overlay_metrics()


def image_path(name: str) -> Path:
    if KIND == "neurites":
        return V4 / "neurites" / "review" / f"{name}.png"
    return V4 / "qa" / f"{name}_overlay.png"
```

4. In `Handler.do_GET`, replace `png = V4 / "qa" / f"{name}_overlay.png"` by `png = image_path(name)`.

5. In `main()`: add `ap.add_argument("--kind", choices=("overlay", "neurites"), default="overlay")` and call `use_kind(args.kind)` right after `args = ap.parse_args()`.

- [ ] **Step 5: Run to verify pass**

Run: `cd neurites && uv run pytest tests/test_layers.py tests/test_review_kind.py -v` then the whole suite: `uv run pytest -q`
Expected: all pass. Also check the overlay mode is untouched: `python3 review_gui.py --no-browser --port 8799 & sleep 2; curl -s localhost:8799/api/slices | head -c 200; kill %1` shows the 68 registration slices.

- [ ] **Step 6: Write `render_review.py` and the README**

`neurites/scripts/render_review.py`:

```python
"""Per-section review PNG: the four densest 333 um cells (distinct parcels), neuron
outlines coloured by angle to the pia (green toward, yellow tangential, red away)
and one arrow per neuron.   uv run python scripts/render_review.py --all
Needs the QA bundles written by run_section (save_qa)."""
from __future__ import annotations

import argparse
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from matplotlib import cm                # noqa: E402
from skimage.segmentation import find_boundaries   # noqa: E402

from neurites.config import REPO_ROOT, load_config   # noqa: E402

logger = logging.getLogger("render_review")


def pick_cells(neurons: pd.DataFrame, cell_px: int, n: int = 4) -> list[tuple[int, int]]:
    v = neurons[neurons["has_vector"].astype(bool)]
    if v.empty:
        return []
    cy, cx = (v["scene_y"] // cell_px).astype(int), (v["scene_x"] // cell_px).astype(int)
    grp = v.assign(cy=cy, cx=cx).groupby(["cy", "cx"])
    counts = grp.size().sort_values(ascending=False)
    parcel = grp["parcel_id"].agg(lambda s: s.mode().iat[0])
    chosen, used = [], set()
    for (y, x), _ in counts.items():
        if parcel[(y, x)] in used:
            continue
        chosen.append((int(y), int(x)))
        used.add(parcel[(y, x)])
        if len(chosen) == n:
            break
    return chosen


def render_section(name: str) -> bool:
    cfg = load_config()
    base = REPO_ROOT / cfg.io.out_dir
    neurons = pd.read_csv(base / f"{name}_neurons.csv")
    manifest_core = None
    import json
    from aicspylibczi import CziFile
    from neurites.czi_io import parse_scaling
    rec = json.load(open(base / "scene_map.json"))[name]
    um = parse_scaling(CziFile(rec["czi"]).meta)["X"]
    core_px = int(cfg.tile.core_um / um)
    cell_px = core_px // 3
    cells = pick_cells(neurons, cell_px)
    if not cells:
        logger.warning("%s: no neurons with a vector", name)
        return False
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    scale = cfg.io.scale
    for ax, (cy, cx) in zip(axes.ravel(), cells):
        sy0, sx0 = cy * cell_px, cx * cell_px
        iy, ix = sy0 // core_px, sx0 // core_px
        qa = np.load(base / name / "qa" / f"tile_{iy:02d}_{ix:02d}.npz")
        oy, ox = qa["origin"]
        y0, x0 = int((sy0 - oy) * scale), int((sx0 - ox) * scale)
        n = int(cell_px * scale)
        gray = qa["gray_min"][y0:y0 + n, x0:x0 + n]
        lab = qa["labels"][y0:y0 + n, x0:x0 + n]
        ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
        rows = neurons[(neurons.tile_iy == iy) & (neurons.tile_ix == ix)].set_index("soma_id")
        edge = find_boundaries(lab, mode="inner")
        rgba = np.zeros(lab.shape + (4,), np.float32)
        for sid in np.unique(lab[lab > 0]):
            if sid not in rows.index or not np.isfinite(rows.at[sid, "rel_angle_deg"]):
                continue
            col = cm.RdYlGn_r(rows.at[sid, "rel_angle_deg"] / 180.0)
            rgba[(lab == sid) & edge] = col
        ax.imshow(rgba)
        for sid, r in rows.iterrows():
            if not r["has_vector"]:
                continue
            x = (r["scene_x"] - sx0) * scale
            y = (r["scene_y"] - sy0) * scale
            if 0 <= x < n and 0 <= y < n:
                a = np.deg2rad(r["abs_angle_deg"])
                L = r["length_um"] / (um / scale)
                ax.arrow(x, y, L * np.sin(a), -L * np.cos(a), color="cyan", width=0.6,
                         head_width=6, length_includes_head=True)
        ax.set_title(f"cell ({cy},{cx}) parcel {int(rows['parcel_id'].mode().iat[0])}", fontsize=10)
        ax.axis("off")
    fig.suptitle(f"{name}: {len(neurons)} neurons, {int(neurons['has_vector'].sum())} with a vector "
                 "(green = toward pia, red = away)", fontsize=12)
    fig.tight_layout()
    out = base / "review"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=90)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    base = REPO_ROOT / cfg.io.out_dir
    names = ([p.name[: -len("_neurons.csv")] for p in sorted(base.glob("*_neurons.csv"))]
             if args.all else [args.section])
    done = sum(render_section(n) for n in names)
    logger.info("rendered %d of %d sections", done, len(names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

`neurites/README.md` (write these sections): purpose (one paragraph); environment (`cd neurites && uv sync`); the run order (`scripts/map_scenes.py` once, then `python -m neurites.run_section --section NAME`, `python -m neurites.batch --workers 4`, `scripts/render_review.py --all`, `python3 ../review_gui.py --kind neurites --no-browser`); the output files (`v4/neurites/scene_map.json`, `<name>_neurons.csv`, `<name>_parcels.csv`, `parcel_stats_all.csv`, `<name>/manifest.json`, `review/<name>.png`) with their columns; the angle convention (0° toward the pia, 90° tangential, 180° toward the white matter; `mean_cos` = polarity); the flags and what to do (low NCC, partial/failed tiles, > 500 somata); and the known limits (2D direction in the section plane; glia stained by Golgi-Cox are not distinguished; neurons whose soma is not in the section are missed).

- [ ] **Step 7: Run on real data (reference section), then the batch (user-gated)**

Run: `cd neurites && uv run python -m neurites.run_section --section 3_MIA_vetrino3_s000 --force` (regenerates with QA bundles), then `uv run python scripts/render_review.py --section 3_MIA_vetrino3_s000` and look at `v4/neurites/review/3_MIA_vetrino3_s000.png`.
Show it to the user. Only after the user approves the batch: `uv run python -m neurites.batch --workers 4` (several hours to days; resumable — rerun the same command after an interruption), then `uv run python scripts/render_review.py --all`, then `cd .. && python3 review_gui.py --kind neurites --no-browser` for the user's 1-5 scoring.

- [ ] **Step 8: Commit**

```bash
git add neurites/src neurites/tests neurites/scripts/render_review.py neurites/README.md review_gui.py
git commit -m "feat(utils): neurite review page, QA bundles and documentation"
git add -f v4/neurites/*_neurons.csv v4/neurites/*_parcels.csv v4/neurites/parcel_stats_all.csv v4/neurites/*/manifest.json v4/neurites/review
git commit -m "docs(data): neurite directionality per parcel for the 68 sections"
```

(The `v4/neurites/<name>/tiles` and `qa` folders stay untracked: add them to `.gitignore` as `v4/neurites/*/tiles/` and `v4/neurites/*/qa/` before the first data commit.)

---

## Self-Review

**Spec coverage** (spec section → task):
- Goal / decisions (pia angle, 68 sections, visual review, geodesic + flat baseline) → Tasks 7-8 (both methods behind `assign.method`), 9-10 (pia angle), 14 (visual review).
- Data (CZI scenes, scale, TIFF relation, speed) → Tasks 2-3.
- Architecture modules 1-7 → `czi_io`/`grid` (T2-3), `soma` (T4), `neurite` (T5), `assign`+`layers` (T7-8), `direction` (T10), `aggregate` (T12), review (T14). Tiling → T11. Config → T1.
- Coordinates → T3 (`GridMap`) and T11 (`inputs`, `process_tile`); amended (see below).
- Angles → T9-10; statistics → T12; failure handling → T11 (retry, manifest flags, empty tiles), T13 (isolation), `max_somata` warning in T11.
- Environment → T1. Throughput → T3 benchmark + Checkpoint 1. Testing → every task is TDD; regression tile = Checkpoint 4 reference section.
- Milestones 1-5 with user review → Checkpoints 1-4 and Task 14's gated batch.

**Spec amendments found while planning** (also appended to the spec file):
1. Parcel lookup uses `v4/parcels/<name>_labels.tif` by index scaling (it is already on the unshifted working grid in the TIFF orientation), not the `.tfm` chain.
2. The "stop when the scale disagrees by > 1 %" check is dropped: scene-to-TIFF pixel sizes (~6.9 µm) differ ~2.4 % from the registration's area-calibrated 6.759 µm by construction; physical lengths use the CZI metadata (0.347 µm/px), indices use pixel ratios. The value is logged at Checkpoint 1.
3. Hemisphere is dropped: sections are hemisections and the labels carry no side.
4. Statistics: the package's relative angle is unsigned (0-180°), so the axial doubled-angle mean and resultant length do not apply; the plan reports mean cos (polarity), mean ± SD angle, and fractions toward/away.
5. Neurons overlapping in xy are put into separate label "layers" (graph colouring) so the package analyses each neuron intact; the spec's single flattened label image would overwrite one of them.
6. Pia target = tissue contour pixels within 200 µm of the atlas brain surface (replaces "brain outline minus straight scan/cut edges"); it excludes cut edges, ventricles, tears and ventral truncation by construction.
7. Throughput: about 1 h per section is ~3 days single-worker for 68 sections; the 32-core / 503 GB machine allows parallel sections if the disk keeps up (measured at Checkpoint 1, `--workers` in Task 13).

**Placeholder scan:** no TBD/TODO; every code step has code; commands have expected outcomes. Task 14 Step 6's README is specified as a list of required contents rather than prose (documentation, not code).

**Type consistency:** `Soma.label` = label in `soma_labels` = `Label` in the package table = `soma_id` (Tasks 4, 7, 10, 11); `analyse_stack(stack, px_um, z_um, dist_px, cfg)` is used with this signature in Tasks 11 and 14; `process_tile(czi, ref, tile, inputs, section, cfg, qa_path=None)` (Task 11 defined it without `qa_path`, Task 14 adds the default argument); `assign_neurites(neurite_mask, soma_labels, px_um, z_um, cfg: AssignCfg)` in Tasks 8, 11 and the QA script; `GridMap` method names are the same in Tasks 3, 6, 11; `load_section_inputs(name, cfg, scene_rec, ref_um)` matches its use in `run_section`; `neuron_vectors` columns match `analyse_stack`'s merge and `NEURON_COLUMNS`.

**Review Focus:** items 1-6 are each pinned by a test (Tasks 10, 10/12, 11, 9/11/13, 12, 11 respectively; item 3's empty-tile case is `test_empty_stack_gives_empty_result` in Task 11, and the "section without tissue" path ends in `n_tiles: 0` with status `complete` and an empty neurons CSV).

---

## Execution Handoff

Four user checkpoints are built in (after Tasks 3, 6, 8, 11) plus the gate before the batch run in Task 14; any execution method must stop at each.

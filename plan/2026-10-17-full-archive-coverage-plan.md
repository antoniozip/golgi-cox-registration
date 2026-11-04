# Full-archive coverage (all groups, all slides) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Register every slide of every group in `groups/` to the WHS atlas and run the neurite-directionality analysis on every registered section, with a case-vs-control comparison per model (MIA, BTZ, SNL, CCI, SNI) at the animal level, and a coverage report that proves nothing was left out.

**Architecture:** Add an *inventory + condition table* layer (which slides exist, which animal/model/arm each belongs to) in front of the existing, unchanged pipeline (`slice_detection.py` → `pipeline_v4.py` → `make_overlay.py` → `neurites.batch`). New sections are staged into `slices/<arm folder>/` exactly like the 68 done ones, so `list_sections` and the registration code keep working. Aggregation moves from the hard-coded MIA/Sham label to the condition table, and statistics move from sections to animals as the replication unit. Bulk runs go in waves (one model at a time), each wave ending in a gate.

**Tech Stack:** Python 3.12 via `uv`, pandas/scipy (already in `neurites/`), pytest, existing `pipeline_v4.py` (SimpleITK), `aicspylibczi`, `directionality-quantification==0.5.1`.

**Spec:** `plan/2026-10-12-neurite-directionality-design.md`. Its scope row ("only the 68 registered MIA + Sham sections; no engineering for the rest of the archive") is superseded by this plan; Task 12 records that as design amendment 11.

## Facts this plan rests on (measured 2026-10-17)

| Fact | Value |
|---|---|
| Archive | `/media/antonio/b65e2f77-6df8-48ef-b1e2-ba6ea4b4fbfb/slides_prin_pnrr2022_Golgi/groups`, 7.4 TB: 337 slide CZIs (17–21 GB each) in 10 folders |
| Folders (CZI slides / TIFF sections) | MIA 63/340, MIA_veh 66/312, BTZ 52/267, BTZ_veh 53/280, SNL 36/203, SNL_sham 40/239, CCI 8/47, CCIsham 8/48, **SNI 4/0, SNI_sham 7/0** |
| Registered so far | 68 sections = 11 slides (animal 3 vetrino1–7, animal 5 `5_MIA_Sham_Vetrino1/4/5/7`); animal 3 vetrino8 is excluded (mis-sliced) |
| Still to do | about 326 slides, about 1,670 sections |
| Slice inputs | `<slide>/brainreg_input/<slide>_sNNN.tif` are the registration TIFFs (`slices/` holds byte-identical copies); 3–10 sections per slide, most have 6 |
| No TIFFs | SNI and SNI_sham have CZIs only (no `brainreg_input`) |
| Ignore | `*_mei_slice*.nrrd` (another pipeline), `Processed Alessandro/`, `SNL/registration/` |
| Registration cost | about 65 s/section → about 5 h for 1,670 sections at 6 workers |
| Neurite cost | measured on the 68: 492 worker-hours (7.2 h/section, 215 s/tile, 12 workers, machine shared with FSL jobs) → about 12,000 worker-hours for the rest, **about 40 days wall at 12 workers** |
| Storage | `v4/neurites` is 25 GB per 68 sections, almost all `qa/` images → about 630 GB more. `/media/antonio/data` has 1.7 TB free |
| Naming | Arm is in the file name: `*veh` / `*sham` / `_Sham_` = control, otherwise case. Animals 5 and 12 appear under both MIA and MIA_veh; `12_MIA_vetrino8`, `5_MIA_vetrino8-007` and `3_MIA_vetrino4-001` are odd names |

## Decisions needed before Wave 1 (defaults are what the plan assumes)

1. **Neurite compute budget.** Default: run everything, in waves, accept about 40 days; Task 8 profiles first and may cut it. Alternative: cap tiles per section (sample) or restrict to cortical parcels.
2. **Animal roles.** Default: `config/animals.yaml` is generated from file names; the conflicts it reports (animals 5, 12) are resolved by you, not by me.
3. **Registration QA.** Default: score all flagged overlays plus a 10 % random sample in `review_gui.py`, not all 1,670.
4. **SNI / SNI_sham.** Default: investigate in Task 4 and ask before exporting scenes (their TIFFs do not exist).
5. **Data in git.** Default: nothing under `v4/` is committed until you say so; per-wave summaries (`parcel_stats_all.csv`, manifests) are the candidates, `qa/` never.

## Global Constraints

- Respond in English; Conventional Commits; `uv` for Python; TDD for new code; never commit secrets, `.env`, `settings.json`, repo-root `.claude/`.
- Commit trailers: `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>` and `Claude-Session: https://claude.ai/code/session_018qaWQvSbhdSnNumgcVFqCy`.
- Do not commit anything under `v4/`, `slices/` or `masks_v2/` without the user's approval. Never `git add` `tiles/`, `qa/` or `.claude/`.
- Never kill the user's unrelated jobs (FSL `flameo`, DeepLabCut). Run neurites with `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2`.
- Do not delete `v4/neurites_outer_pia/` or `v4/neurites_straight_midline/`.
- Pixel size stays pinned: `pixel_calibration.fixed_p_um: 6.75870407905835` (same scanner, same export downsample). Re-pin only on evidence (Task 6 gate).
- `neurites.batch` is resumable and fingerprint-checked; restart it without `--force` after any interruption.
- Foreground `sleep` is blocked in this harness; use until-loops.

## Review Focus

1. **Mislabelled arms.** Animals 5 and 12 have slides in both MIA and MIA_veh and names that disagree (`12_MIA_vetrino8`, `5_MIA_vetrino8-007`). A silent wrong arm flips a result. Expected: the inventory lists every conflict and the stats refuse to run while any remain (Task 1, Task 2).
2. **Wrong AP prior for a new slide.** Slide numbers run anterior → posterior only if every animal was sectioned the same way; a bad prior gives a plausible-looking but wrong parcel map. Expected: new priors come from the animal-3 level table, are checked against `estimate_series_ap.py`, and any slide whose two estimates differ by more than 0.5 mm is held for review (Task 5).
3. **Slides with unusual section counts or missing scenes** (1–2 or 10 sections, TIFF count ≠ CZI scene count). Expected: `scene_map` reports them and the coverage report lists them as incomplete, never as done (Task 7, Task 11).
4. **Few animals per arm.** CCI, CCIsham, SNI and SNI_sham have one animal each. Expected: no p-value is produced below 3 animals per arm; results are labelled descriptive (Task 10).
5. **Interrupted multi-week runs** (power loss, full disk, OOM). Expected: each wave restarts without `--force`, disk is checked before each wave, and the coverage report is the only definition of "done" (Task 9, Task 11).

---

## File structure

| File | Responsibility |
|---|---|
| `neurites/src/neurites/inventory.py` (new) | Parse slide names; build the archive inventory; report role conflicts |
| `neurites/src/neurites/conditions.py` (new) | Read `config/animals.yaml`; map a section name to (animal, model, role, label) |
| `config/animals.yaml` (new, tracked) | Approved animal → model/role table |
| `neurites/src/neurites/aggregate.py` (modify) | `animal_group` delegates to `conditions`; parcel stats gain `model`, `role` |
| `neurites/src/neurites/group_stats.py` (new) | Animal-level means, case-vs-control tests, BH correction |
| `neurites/src/neurites/coverage.py` (new) | Join inventory with staged/registered/neurites status; exit code = complete or not |
| `neurites/scripts/inventory.py` (new) | CLI: write `analysis-output/inventory/archive_inventory.csv` |
| `neurites/scripts/stage_slices.py` (new) | Copy `brainreg_input` TIFFs into `slices/<arm folder>/`, verified and idempotent |
| `neurites/scripts/coverage_report.py` (new) | CLI over `coverage.py` |
| `neurites/tests/test_inventory.py`, `test_conditions.py`, `test_group_stats.py`, `test_coverage.py`, `test_stage_slices.py` (new) | Tests |

Existing code reused unchanged: `slice_detection.py`, `pipeline_v4.py`, `make_overlay.py`, `estimate_series_ap.py`, `review_gui.py`, `neurites/scripts/map_scenes.py`, `neurites.batch`.

---

### Task 1: Archive inventory

**Files:**
- Create: `neurites/src/neurites/inventory.py`, `neurites/scripts/inventory.py`
- Test: `neurites/tests/test_inventory.py`

**Interfaces:**
- Produces: `parse_slide(stem: str) -> dict` with keys `animal: str`, `model: str`, `role: str` (`"case"` or `"control"`), `slide_no: int`, `suffix: str`; `build_inventory(groups_dir: Path, slices_dir: Path) -> pandas.DataFrame` with columns `group_dir, slide, czi_gb, animal, model, role, slide_no, suffix, n_tiffs, n_staged`; `role_conflicts(inv) -> pandas.DataFrame` (rows = (animal, model) whose slides disagree on role).

- [ ] **Step 1: Write the failing tests**

```python
# neurites/tests/test_inventory.py
from pathlib import Path

import pytest

from neurites.inventory import build_inventory, parse_slide, role_conflicts


@pytest.mark.parametrize("stem,animal,model,role,slide_no,suffix", [
    ("3_MIA_vetrino1", "3", "MIA", "case", 1, ""),
    ("5_MIA_Sham_Vetrino7", "5", "MIA", "control", 7, ""),
    ("12_MIAveh_vetrino3", "12", "MIA", "control", 3, ""),
    ("26_BTZveh_vetrino2", "26", "BTZ", "control", 2, ""),
    ("51_CCIsham_vetrino1", "51", "CCI", "control", 1, ""),
    ("22_SNIsham_vetrino4", "22", "SNI", "control", 4, ""),
    ("49_SNI_vetrino2", "49", "SNI", "case", 2, ""),
    ("3_MIA_vetrino4-001", "3", "MIA", "case", 4, "-001"),
    ("5_MIA_vetrino8-007", "5", "MIA", "case", 8, "-007"),
])
def test_parse_slide(stem, animal, model, role, slide_no, suffix):
    assert parse_slide(stem) == {"animal": animal, "model": model, "role": role,
                                 "slide_no": slide_no, "suffix": suffix}


def test_parse_slide_rejects_unknown_name():
    with pytest.raises(ValueError):
        parse_slide("holiday_photo")


def _touch(p: Path, size: int = 0) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"0" * size)
    return p


def test_build_inventory_counts_tiffs_and_staged(tmp_path):
    groups, slices = tmp_path / "groups", tmp_path / "slices"
    _touch(groups / "MIA" / "3_MIA_vetrino1.czi", 10)
    for i in range(3):
        _touch(groups / "MIA" / "3_MIA_vetrino1" / "brainreg_input" / f"3_MIA_vetrino1_s00{i}.tif")
    _touch(slices / "MIA" / "3_MIA_vetrino1_s000.tif")
    _touch(groups / "SNI" / "49_SNI_vetrino2.czi", 10)
    inv = build_inventory(groups, slices).set_index("slide")
    assert inv.loc["3_MIA_vetrino1", ["n_tiffs", "n_staged"]].tolist() == [3, 1]
    assert inv.loc["49_SNI_vetrino2", ["n_tiffs", "n_staged"]].tolist() == [0, 0]


def test_role_conflicts_flags_animal_with_both_roles(tmp_path):
    groups, slices = tmp_path / "groups", tmp_path / "slices"
    _touch(groups / "MIA" / "5_MIA_Sham_Vetrino1.czi")
    _touch(groups / "MIA" / "5_MIA_vetrino8-007.czi")
    _touch(groups / "MIA" / "3_MIA_vetrino1.czi")
    conflicts = role_conflicts(build_inventory(groups, slices))
    assert conflicts[["animal", "model"]].values.tolist() == [["5", "MIA"]]
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd neurites && uv run pytest tests/test_inventory.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.inventory'`

- [ ] **Step 3: Implement**

```python
# neurites/src/neurites/inventory.py
"""Inventory of the slide archive: which slides exist, whose they are, how far along."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

_NAME = re.compile(
    r"^(?P<animal>\d+)_(?P<model>[A-Za-z]+?)(?P<flag>veh|sham)?(?:_(?P<flag2>sham))?"
    r"_[Vv]etrino(?P<slide_no>\d+)(?P<suffix>.*)$", re.IGNORECASE)


def parse_slide(stem: str) -> dict:
    """Animal, model, arm role and slide number of a slide stem such as
    '12_MIAveh_vetrino3' or '5_MIA_Sham_Vetrino7'. The role comes from the name only."""
    m = _NAME.match(stem)
    if m is None:
        raise ValueError(f"not a slide name: {stem!r}")
    control = bool(m["flag"] or m["flag2"])
    return {"animal": m["animal"], "model": m["model"].upper(),
            "role": "control" if control else "case",
            "slide_no": int(m["slide_no"]), "suffix": m["suffix"]}


def build_inventory(groups_dir: Path, slices_dir: Path) -> pd.DataFrame:
    """One row per slide CZI under groups_dir/<folder>/ with its parsed name, the number of
    brainreg_input TIFFs and the number already staged under slices_dir/<folder>/."""
    rows = []
    for czi in sorted(groups_dir.glob("*/*.czi")):
        info = parse_slide(czi.stem)
        n_tiffs = len(list((czi.with_suffix("") / "brainreg_input").glob("*.tif")))
        n_staged = len(list(slices_dir.glob(f"*/{czi.stem}_s*.tif")))
        rows.append({"group_dir": czi.parent.name, "slide": czi.stem,
                     "czi_gb": czi.stat().st_size / 1e9, **info,
                     "n_tiffs": n_tiffs, "n_staged": n_staged})
    return pd.DataFrame(rows)


def role_conflicts(inv: pd.DataFrame) -> pd.DataFrame:
    """(animal, model) pairs whose slides disagree on role: filing or naming errors to resolve."""
    roles = inv.groupby(["animal", "model"]).role.agg(lambda r: sorted(set(r)))
    return roles[roles.map(len) > 1].rename("roles").reset_index()
```

```python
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
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd neurites && uv run pytest tests/test_inventory.py -v`
Expected: PASS (13 tests)

- [ ] **Step 5: Run it on the real archive and record the result**

Run: `cd neurites && uv run python scripts/inventory.py`
Expected: 337 slides across 10 folders; 11 slides with `staged > 0`; the conflict table lists animals 5 and 12 (and possibly others). Paste the conflict table into the Task 2 hand-off to the user.

- [ ] **Step 6: Commit**

```bash
git add neurites/src/neurites/inventory.py neurites/scripts/inventory.py neurites/tests/test_inventory.py
git commit -m "feat(data): archive inventory with slide-name parsing and role conflicts"
```

---

### Task 2: Condition table and generalised arm labels

**Files:**
- Create: `neurites/src/neurites/conditions.py`, `config/animals.yaml`
- Modify: `neurites/src/neurites/aggregate.py:80-100` (`animal_group` and the section loop that builds `parcel_stats_all.csv`)
- Test: `neurites/tests/test_conditions.py`, extend `neurites/tests/test_aggregate.py`

**Interfaces:**
- Consumes: `parse_slide`, `role_conflicts` from Task 1.
- Produces: `load_conditions(path: Path) -> dict[str, dict]` mapping animal → `{"model": str, "role": str}`; `section_condition(name: str, table: dict) -> tuple[str, str, str]` = `(animal, model, role)`; `arm_label(model: str, role: str) -> str` (`"MIA"/"Sham"` for MIA, otherwise `"<MODEL>"` for case and `"<MODEL>-ctrl"` for control). `aggregate.animal_group(name)` keeps its `(animal, label)` return so existing callers and the 68-section results are unchanged. `parcel_stats_all.csv` gains `model` and `role` columns.

- [ ] **Step 1: Write the failing tests**

```python
# neurites/tests/test_conditions.py
import pytest

from neurites.conditions import arm_label, load_conditions, section_condition


def test_arm_label_keeps_mia_sham_wording():
    assert arm_label("MIA", "case") == "MIA"
    assert arm_label("MIA", "control") == "Sham"
    assert arm_label("BTZ", "case") == "BTZ"
    assert arm_label("BTZ", "control") == "BTZ-ctrl"


def test_section_condition_prefers_table_over_name(tmp_path):
    table = {"5": {"model": "MIA", "role": "control"}}
    # the file name says case, the approved table says control
    assert section_condition("5_MIA_vetrino8-007_s001", table) == ("5", "MIA", "control")
    assert section_condition("26_BTZveh_vetrino2_s003", {}) == ("26", "BTZ", "control")


def test_load_conditions_rejects_bad_role(tmp_path):
    p = tmp_path / "animals.yaml"
    p.write_text("animals:\n  '5': {model: MIA, role: sham}\n")
    with pytest.raises(ValueError, match="role"):
        load_conditions(p)


def test_load_conditions_reads_animals(tmp_path):
    p = tmp_path / "animals.yaml"
    p.write_text("animals:\n  '5': {model: MIA, role: control}\n  '3': {model: MIA, role: case}\n")
    assert load_conditions(p) == {"5": {"model": "MIA", "role": "control"},
                                  "3": {"model": "MIA", "role": "case"}}
```

Append to `neurites/tests/test_aggregate.py`:

```python
def test_animal_group_unchanged_for_the_mia_batch():
    from neurites.aggregate import animal_group
    assert animal_group("3_MIA_vetrino3_s000") == ("3", "MIA")
    assert animal_group("5_MIA_Sham_Vetrino7_s002") == ("5", "Sham")
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd neurites && uv run pytest tests/test_conditions.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.conditions'`

- [ ] **Step 3: Implement**

```python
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
```

In `aggregate.py` replace the body of `animal_group` and add the columns where `group` is inserted:

```python
def animal_group(name: str) -> tuple[str, str]:
    """('<animal>', arm label) from a section name; 'MIA'/'Sham' for the MIA batch."""
    from neurites.conditions import arm_label, load_conditions, section_condition
    animal, model, role = section_condition(name, _conditions())
    return animal, arm_label(model, role)
```

with a cached loader above it:

```python
from functools import lru_cache

@lru_cache(maxsize=1)
def _conditions() -> dict:
    from neurites.conditions import load_conditions
    path = REPO_ROOT / "config" / "animals.yaml"
    return load_conditions(path) if path.exists() else {}
```

and in the loop that builds `parcel_stats_all.csv`, next to the `group` column insert `model` and `role` (from `section_condition`). Keep the existing `df.insert(3, "group", group)` line and add `df.insert(4, "model", model)`, `df.insert(5, "role", role)` so existing column order up to `group` is unchanged.

Create the table with the unambiguous animals pre-filled and the conflicts left as comments for the user:

```yaml
# config/animals.yaml — approved animal -> model/role table (overrides the file names).
# Generated from scripts/inventory.py; animals with conflicting slide names are listed under
# "to resolve" and must be moved into `animals:` by the user before the stats run.
animals:
  '3':  {model: MIA, role: case}
  '5':  {model: MIA, role: control}    # 5_MIA_Sham_* and 5_MIAveh_*; 5_MIA_vetrino8-007 is misnamed (confirm)
# to resolve:
#   '12': 12_MIAveh_* (control) vs 12_MIA_vetrino8 (case?) — confirm
```

(The remaining animals are added from the inventory output in Step 5; each line is `'<n>': {model: <M>, role: case|control}`.)

- [ ] **Step 4: Run to verify it passes**

Run: `cd neurites && uv run pytest tests/test_conditions.py tests/test_aggregate.py -v`
Expected: PASS

- [ ] **Step 5: Fill and confirm the table with the user**

Run: `cd neurites && uv run python scripts/inventory.py` and add one line per animal to `config/animals.yaml` (name-derived roles). Show the user the full table plus the conflict list and wait for approval. The stats in Task 10 refuse to run while `role_conflicts` is non-empty for any animal missing from the table.

- [ ] **Step 6: Run the whole suite and commit**

Run: `cd neurites && uv run pytest -q`
Expected: all pass (the 122 existing tests plus the new ones)

```bash
git add neurites/src/neurites/conditions.py neurites/src/neurites/aggregate.py neurites/tests/test_conditions.py neurites/tests/test_aggregate.py config/animals.yaml
git commit -m "feat(data): animal condition table and model-aware arm labels"
```

---

### Task 3: Stage the brainreg_input TIFFs

**Files:**
- Create: `neurites/scripts/stage_slices.py`
- Test: `neurites/tests/test_stage_slices.py`

**Interfaces:**
- Consumes: `build_inventory` (Task 1), `load_conditions`/`section_condition` (Task 2), `exclude_slices` from `config_v4.yaml`.
- Produces: `target_folder(model: str, role: str) -> str` (case → the model name, e.g. `MIA`, `BTZ`; control → `Veh_MIA`, `BTZ_veh`, `SNL_sham`, `CCIsham`, `SNI_sham`, the folder names already used by the archive and `slices/`); `stage(inv, groups_dir, slices_dir, table, exclude) -> list[Path]` copying missing TIFFs, verifying size, returning the paths it created.

- [ ] **Step 1: Write the failing tests**

```python
# neurites/tests/test_stage_slices.py
from pathlib import Path

import pytest

from stage_slices import stage, target_folder  # scripts/ is on the test path via conftest


@pytest.mark.parametrize("model,role,folder", [
    ("MIA", "case", "MIA"), ("MIA", "control", "Veh_MIA"),
    ("BTZ", "case", "BTZ"), ("BTZ", "control", "BTZ_veh"),
    ("SNL", "control", "SNL_sham"), ("CCI", "control", "CCIsham"), ("SNI", "control", "SNI_sham"),
])
def test_target_folder(model, role, folder):
    assert target_folder(model, role) == folder


def _slide(groups: Path, folder: str, stem: str, n: int) -> None:
    (groups / folder).mkdir(parents=True, exist_ok=True)
    (groups / folder / f"{stem}.czi").write_bytes(b"0")
    for i in range(n):
        p = groups / folder / stem / "brainreg_input" / f"{stem}_s{i:03d}.tif"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x" * (i + 1))


def test_stage_copies_missing_and_is_idempotent(tmp_path):
    from neurites.inventory import build_inventory
    groups, slices = tmp_path / "groups", tmp_path / "slices"
    _slide(groups, "BTZ_veh", "26_BTZveh_vetrino2", 3)
    inv = build_inventory(groups, slices)
    first = stage(inv, groups, slices, table={}, exclude=set())
    assert sorted(p.name for p in first) == [f"26_BTZveh_vetrino2_s00{i}.tif" for i in range(3)]
    assert (slices / "BTZ_veh" / "26_BTZveh_vetrino2_s002.tif").stat().st_size == 3
    assert stage(build_inventory(groups, slices), groups, slices, table={}, exclude=set()) == []


def test_stage_skips_excluded_slides(tmp_path):
    from neurites.inventory import build_inventory
    groups, slices = tmp_path / "groups", tmp_path / "slices"
    _slide(groups, "MIA", "3_MIA_vetrino8", 2)
    inv = build_inventory(groups, slices)
    assert stage(inv, groups, slices, table={}, exclude={"3_MIA_vetrino8"}) == []


def test_stage_reports_size_mismatch(tmp_path):
    from neurites.inventory import build_inventory
    groups, slices = tmp_path / "groups", tmp_path / "slices"
    _slide(groups, "MIA", "3_MIA_vetrino1", 1)
    (slices / "MIA").mkdir(parents=True)
    (slices / "MIA" / "3_MIA_vetrino1_s000.tif").write_bytes(b"truncated-and-longer")
    with pytest.raises(RuntimeError, match="differs"):
        stage(build_inventory(groups, slices), groups, slices, table={}, exclude=set())
```

If `tests/` has no `conftest.py` adding `neurites/scripts` to `sys.path`, add one:

```python
# neurites/tests/conftest.py (create or extend)
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd neurites && uv run pytest tests/test_stage_slices.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'stage_slices'`

- [ ] **Step 3: Implement**

```python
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
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd neurites && uv run pytest tests/test_stage_slices.py -v`
Expected: PASS

- [ ] **Step 5: Dry check, then stage Wave 1 only (remaining MIA and MIA_veh)**

Run: `cd neurites && uv run python scripts/stage_slices.py --models MIA`
Expected: prints `staged N new TIFFs`; `ls slices/MIA | wc -l` and `ls slices/Veh_MIA | wc -l` grow by the TIFF counts of the new MIA animals. The 68 existing sections are untouched (byte compare is by size; a mismatch aborts).

- [ ] **Step 6: Commit the script (not the data)**

```bash
git add neurites/scripts/stage_slices.py neurites/tests/test_stage_slices.py neurites/tests/conftest.py
git commit -m "feat(data): stage brainreg_input TIFFs into slices by model and arm"
```

---

### Task 4: SNI and SNI_sham have no TIFFs (investigate, then decide)

**Files:** none changed by default; output is a note in `analysis-output/inventory/sni_scenes.md`.

- [ ] **Step 1: Count scenes and sizes per SNI CZI**

Run:
```bash
cd neurites && uv run python - <<'EOF'
from pathlib import Path
from aicspylibczi import CziFile
from neurites.config import load_config
g = Path(load_config().io.groups_dir)
for p in sorted(list(g.glob("SNI/*.czi")) + list(g.glob("SNI_sham/*.czi"))):
    czi = CziFile(str(p))
    bb = czi.get_all_scene_bounding_boxes()
    print(p.name, f"{p.stat().st_size/1e9:.1f} GB", "scenes:", len(bb),
          [(b.w, b.h) for b in bb.values()][:8])
EOF
```
Expected: 11 lines (4 SNI + 7 SNI_sham), each with a scene count.

- [ ] **Step 2: Compare with a slide that has TIFFs**

Run the same for `MIA/3_MIA_vetrino3.czi` and compare scene width/height against `slices/MIA/3_MIA_vetrino3_s000.tif` × 19.95 (known downsample). If the ratio holds, the export is a plain 1/19.95 render of each scene's middle plane and can be reproduced; if it does not (stitching/rotation done by hand), stop.

- [ ] **Step 3: Ask the user** whether to (a) generate the SNI TIFFs from the CZIs with a new `export_scenes.py` (a separate task with its own tests, written only after this answer), (b) obtain the original exports from whoever made them, or (c) leave SNI out and say so in the report. Record the answer in `analysis-output/inventory/sni_scenes.md`; do not write code before then.

- [ ] **Step 4: Commit the note only**

```bash
git add analysis-output/inventory/sni_scenes.md
git commit -m "docs(data): SNI scene survey and decision on missing TIFFs"
```

---

### Task 5: AP priors for the new slides (the manual-risk step)

**Files:**
- Modify: `config_v4.yaml` (`ap_prior.series_first_ap_mm`)
- Create: `analysis-output/series_ap/` outputs via the existing `estimate_series_ap.py`; `analysis-output/series_ap/level_check.csv`

**Interfaces:** Consumes the staged TIFFs from Task 3. Produces one `series_first_ap_mm` line per new slide.

- [ ] **Step 1: Build the level-table prior**

Slides share levels across animals ("Sham slide numbers match MIA levels"). The animal-3 table is the reference: vetrino1 4.9, 2 4.0, 3 2.8, 4 1.3, 5 0.5, 6 −1.0, 7 −1.6 (8 −2.8). Write `analysis-output/series_ap/level_prior.csv` with `slide_no,prior_first_ap_mm` from those values, and for every new slide take the value for its `slide_no`. Slides with a `suffix` (e.g. `-001`) and slide numbers above 8 have no prior and go straight to review.

- [ ] **Step 2: Estimate independently**

Run: `python estimate_series_ap.py`
Expected: writes `analysis-output/series_ap/series_ap.json` with a first-section AP and a confidence per series, and `config_snippet.yaml`.

- [ ] **Step 3: Compare and flag**

Run:
```bash
python - <<'EOF'
import json, pandas as pd
est = json.load(open("analysis-output/series_ap/series_ap.json"))["series"]
prior = pd.read_csv("analysis-output/series_ap/level_prior.csv").set_index("slide_no").prior_first_ap_mm
inv = pd.read_csv("analysis-output/inventory/archive_inventory.csv")
rows = []
for r in inv[inv.n_tiffs > 0].itertuples():
    e = est.get(r.slide, {}).get("first_ap_mm")
    p = prior.get(r.slide_no)
    rows.append((r.slide, p, e, None if p is None or e is None else round(abs(p - e), 2)))
df = pd.DataFrame(rows, columns=["slide", "level_prior", "estimate", "abs_diff"])
df["hold"] = df.abs_diff.isna() | (df.abs_diff > 0.5)
df.to_csv("analysis-output/series_ap/level_check.csv", index=False)
print(df.hold.value_counts())
EOF
```
Expected: a count of slides to accept (`hold == False`) and slides to review. (If the `series_ap.json` keys differ from `series[...]["first_ap_mm"]`, read the file once and adjust the two key names; that is the only assumption in this step.)

- [ ] **Step 4: Resolve held slides with the user**

For every `hold == True` slide, show the first and last section next to the atlas level (the `series_ap_qa.png` panels) and ask the user for the AP, as was done for animal 3 vetrino4–8. Do not guess.

- [ ] **Step 5: Write accepted values into `config_v4.yaml` and commit**

Add one `series_first_ap_mm` line per slide (accepted = level prior or estimate, held = the user's value). Run `uv run pytest -q` in `neurites/` (config loading tests) then:

```bash
git add config_v4.yaml analysis-output/series_ap/level_check.csv analysis-output/series_ap/level_prior.csv
git commit -m "feat(config): AP priors for the remaining slides from the level table, checked against NMI"
```

---

### Task 6: Masks and registration, Wave 1 first, then the rest

**Files:** none (existing scripts). Output: `masks_v2/`, `v4/transforms`, `v4/reports`, `v4/qa`, `v4/parcels`.

- [ ] **Step 1: Masks for the staged TIFFs**

Run: `python slice_detection.py` (it picks up `slices/*/*.tif` and skips what exists; confirm by the count it prints).
Expected: `masks_v2/<name>_mask.tif` exists for every staged section.

- [ ] **Step 2: Wave 1 registration (remaining MIA + MIA_veh)**

Run: `python pipeline_v4.py all` (6 parallel workers, ≈ 65 s/section). The 68 done sections re-run only if their inputs changed; check `git status` shows no change to the 68 sections' `v4/transforms` files first, and stop if they do (the pixel size is pinned for this reason).
Expected: `v4/reports/<name>_report.json` for every section; a batch summary with per-section Dice and gate outcomes.

- [ ] **Step 3: Gate on registration quality**

Run:
```bash
python - <<'EOF'
import json, glob, statistics as st
d = [json.load(open(p)) for p in glob.glob("v4/reports/*_report.json")]
print(len(d), "reports")
dice = [r.get("tissue_dice") for r in d if r.get("tissue_dice") is not None]
print("tissue Dice median", round(st.median(dice), 3), "min", round(min(dice), 3), "n<0.80:", sum(x < 0.80 for x in dice))
EOF
```
Expected: median ≥ 0.88 (the 68 done sections averaged 0.88–0.92). If a whole slide sits below 0.80, its AP prior or the section order is suspect: go back to Task 5 for that slide, do not continue. (If the report key is not `tissue_dice`, read one report and use its name.)

- [ ] **Step 4: Overlay review by triage**

Start `python review_gui.py --no-browser` (port 8765). Score every slide the gate flagged plus a random 10 % sample (`shuf -n` over the report names). A mean score < 3.5 on a slide holds that slide out of Wave 2's queue.

- [ ] **Step 5: Parcel maps for neurites**

Run `python extract_s1.py` if it is the stage that writes `v4/parcels/<name>_labels.tif` and `_boundary_um.tif` (check with `ls v4/parcels | head`; if those files already appear after Step 2, skip this).

- [ ] **Step 6: Repeat Steps 1–5 for each later wave**, in this order: BTZ + BTZ_veh, SNL + SNL_sham, CCI + CCIsham, SNI + SNI_sham (only if Task 4 said yes). Stage with `python neurites/scripts/stage_slices.py --models <M>`.

---

### Task 7: Scene maps (CZI scene ↔ section)

**Files:** none (existing `neurites/scripts/map_scenes.py`).

- [ ] **Step 1: Run for a wave's slides**

Run: `cd neurites && uv run python scripts/map_scenes.py` (about 25 min per slide, resumable, slides in parallel).
Expected: `v4/neurites/scene_map.json` gains one record per section with `iou`.

- [ ] **Step 2: Gate**

Run:
```bash
cd neurites && uv run python - <<'EOF'
import json
m = json.load(open("../v4/neurites/scene_map.json"))
bad = {k: v.get("iou") for k, v in m.items() if v.get("iou") is None or v["iou"] < 0.8}
print(len(m), "mapped;", len(bad), "with iou < 0.8 or missing")
print(bad)
EOF
```
Expected: every staged section is mapped. Any `iou < 0.8` or a TIFF count ≠ scene count is listed for the user; those sections are excluded from the wave until resolved (Task 11 will show them as incomplete).

---

### Task 8: Profile before the bulk run (budget gate)

**Files:** none; output `analysis-output/profile/tile_profile.txt`.

- [ ] **Step 1: Profile one typical tile**

Run:
```bash
cd neurites && mkdir -p ../analysis-output/profile && uv run python -m cProfile -o ../analysis-output/profile/tile.prof \
  -m neurites.run_section --section 3_MIA_vetrino3_s002 --only-tile 0 --out /tmp/profile_run 2>&1 | tail -3
uv run python -c "import pstats; pstats.Stats('../analysis-output/profile/tile.prof').sort_stats('cumulative').print_stats(25)" > ../analysis-output/profile/tile_profile.txt
```
(If `run_section` has no `--only-tile` flag, run one tile through `neurites.tile` directly; read `neurites/src/neurites/run_section.py` for the entry point first and adjust this one command.)
Expected: a ranked list showing where the 215 s/tile goes (CZI read was 22–33 s/tile single-threaded in `bench_czi.json`).

- [ ] **Step 2: Decide with the user**

Show the top 5 cost centres and the projection (12,000 worker-hours at the current speed). Options: (a) accept about 40 days; (b) apply a speed-up if one stage dominates, as its own TDD task with the 68-section outputs as the regression reference (neuron counts per parcel must match within 1 %); (c) cap tiles per section. Record the choice in this file under "Decisions". Do not start Wave 1 neurites before this answer.

---

### Task 9: Neurite waves

**Files:** none; `v4/neurites/batch_logs/`.

- [ ] **Step 1: Disk check before each wave**

Run: `df -h /media/antonio/data | tail -1`
Expected: free space ≥ 2 × the wave's projected output (0.38 GB/section for `qa/`). If less, stop and ask.

- [ ] **Step 2: Launch the wave (resumable, no `--force`)**

Run:
```bash
cd neurites && OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 nohup uv run python -m neurites.batch \
  --workers 12 --only <section names of the wave> >> ../v4/neurites/batch_logs/wave_<N>_$(date +%Y%m%d_%H%M).log 2>&1 &
```
Expected: log lines `... complete`; the batch writes `manifest.json` per section.

- [ ] **Step 3: Monitor hourly** by counting tile CSVs newer than the launch time, manifests with status `complete`, processes (`pgrep -fa neurites.batch | grep -v pgrep`), and tracebacks. Restart without `--force` on any death.

- [ ] **Step 4: Wave gate** when the log prints `done:`: all sections of the wave `complete`, `pia_mode` counted (list the `outer` fallbacks), neuron counts per section plausible (flag any section with < 20 % of the median). Run `uv run python scripts/render_review.py --all` and score a 10 % sample of review pages.

Waves, in order: (1) remaining MIA/MIA_veh, (2) BTZ/BTZ_veh, (3) SNL/SNL_sham, (4) CCI/CCIsham, (5) SNI/SNI_sham if included.

---

### Task 10: Animal-level statistics

**Files:**
- Create: `neurites/src/neurites/group_stats.py`
- Test: `neurites/tests/test_group_stats.py`

**Interfaces:**
- Consumes: `parcel_stats_all.csv` with columns `model, role, animal, parcel_id, n_orient, frac_orthogonal, frac_parallel` (Task 2).
- Produces: `animal_means(parcels, metric, min_n=10) -> DataFrame[model, parcel_id, animal, role, <metric>]`; `compare_arms(means, metric, min_animals=3) -> DataFrame[model, parcel_id, n_case, n_control, mean_case, mean_control, diff, p]` (`p` is NaN below `min_animals` per arm); `bh_adjust(p: np.ndarray) -> np.ndarray`; `assert_roles_resolved(inv, table)` raising when a conflicted animal is missing from the table.

- [ ] **Step 1: Write the failing tests**

```python
# neurites/tests/test_group_stats.py
import numpy as np
import pandas as pd
import pytest

from neurites.group_stats import animal_means, assert_roles_resolved, bh_adjust, compare_arms


def _parcels(rows):
    return pd.DataFrame(rows, columns=["model", "parcel_id", "animal", "role", "section",
                                       "n_orient", "frac_orthogonal"])


def test_animal_means_average_sections_within_animal_and_drop_small_n():
    p = _parcels([("MIA", 420, "3", "case", "a", 50, 0.4), ("MIA", 420, "3", "case", "b", 50, 0.6),
                  ("MIA", 420, "3", "case", "c", 5, 0.9)])
    m = animal_means(p, "frac_orthogonal", min_n=10)
    assert m.frac_orthogonal.tolist() == [pytest.approx(0.5)]


def test_compare_arms_needs_three_animals_per_arm():
    rows = [("MIA", 420, str(a), "case", "s", 50, 0.5) for a in range(2)] + \
           [("MIA", 420, str(a + 10), "control", "s", 50, 0.4) for a in range(3)]
    res = compare_arms(animal_means(_parcels(rows), "frac_orthogonal"), "frac_orthogonal")
    assert res.n_case.tolist() == [2] and res.n_control.tolist() == [3]
    assert np.isnan(res.p.iloc[0])


def test_compare_arms_detects_separated_arms():
    rows = [("MIA", 420, str(a), "case", "s", 50, 0.8 + 0.01 * a) for a in range(4)] + \
           [("MIA", 420, str(a + 10), "control", "s", 50, 0.3 + 0.01 * a) for a in range(4)]
    res = compare_arms(animal_means(_parcels(rows), "frac_orthogonal"), "frac_orthogonal")
    assert res.p.iloc[0] < 0.05 and res["diff"].iloc[0] > 0.4


def test_bh_adjust_is_monotone_and_bounded():
    adj = bh_adjust(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.all(adj <= 1) and np.all(adj >= np.array([0.01, 0.04, 0.03, 0.5]))
    order = np.argsort([0.01, 0.04, 0.03, 0.5])
    assert np.all(np.diff(adj[order]) >= 0)


def test_assert_roles_resolved_blocks_unapproved_conflicts():
    conflicts = pd.DataFrame({"animal": ["5"], "model": ["MIA"], "roles": [["case", "control"]]})
    with pytest.raises(ValueError, match="5"):
        assert_roles_resolved(conflicts, table={})
    assert_roles_resolved(conflicts, table={"5": {"model": "MIA", "role": "control"}})
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd neurites && uv run pytest tests/test_group_stats.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.group_stats'`

- [ ] **Step 3: Implement**

```python
# neurites/src/neurites/group_stats.py
"""Case-vs-control comparison with the animal as the replication unit."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def animal_means(parcels: pd.DataFrame, metric: str, min_n: int = 10) -> pd.DataFrame:
    """Per (model, parcel, animal): mean of the section values that have >= min_n oriented neurons."""
    d = parcels[parcels.n_orient >= min_n]
    return d.groupby(["model", "parcel_id", "animal", "role"], as_index=False)[metric].mean()


def compare_arms(means: pd.DataFrame, metric: str, min_animals: int = 3) -> pd.DataFrame:
    rows = []
    for (model, pid), g in means.groupby(["model", "parcel_id"]):
        a = g[g.role == "case"][metric].to_numpy()
        b = g[g.role == "control"][metric].to_numpy()
        p = (stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
             if min(len(a), len(b)) >= min_animals else np.nan)
        rows.append({"model": model, "parcel_id": pid, "n_case": len(a), "n_control": len(b),
                     "mean_case": a.mean() if len(a) else np.nan,
                     "mean_control": b.mean() if len(b) else np.nan, "p": p})
    out = pd.DataFrame(rows)
    out["diff"] = out.mean_case - out.mean_control
    return out


def bh_adjust(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (NaN entries stay NaN)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    q = p[ok]
    order = np.argsort(q)
    ranked = q[order] * len(q) / (np.arange(len(q)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(q)
    adj[order] = np.minimum(ranked, 1.0)
    out[ok] = adj
    return out


def assert_roles_resolved(conflicts: pd.DataFrame, table: dict) -> None:
    open_ = [a for a in conflicts.animal if a not in table]
    if open_:
        raise ValueError(f"animals with conflicting roles not in config/animals.yaml: {open_}")
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd neurites && uv run pytest tests/test_group_stats.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Write `neurites/scripts/compare_arms.py`** that rebuilds the inventory, calls `assert_roles_resolved`, reads `v4/neurites/parcel_stats_all.csv`, computes `animal_means` + `compare_arms` for `frac_orthogonal` and `frac_parallel`, adds a `p_bh` column per model with `bh_adjust`, and writes `v4/neurites/arm_comparison.csv` (columns above plus `metric`). Models with < 3 animals per arm come out with `p = NaN`; the script prints them as "descriptive only". Run it on the MIA subset first and compare the 68-section MIA result with the animal-level one; they will differ, which is the point.

- [ ] **Step 6: Commit**

```bash
git add neurites/src/neurites/group_stats.py neurites/scripts/compare_arms.py neurites/tests/test_group_stats.py
git commit -m "feat(utils): animal-level case-vs-control statistics with BH correction"
```

---

### Task 11: Coverage report (the definition of done)

**Files:**
- Create: `neurites/src/neurites/coverage.py`, `neurites/scripts/coverage_report.py`
- Test: `neurites/tests/test_coverage.py`

**Interfaces:**
- Consumes: the inventory (Task 1), `v4/reports/<name>_report.json`, `v4/neurites/<name>/manifest.json`.
- Produces: `section_status(name: str, v4: Path) -> str` in `{"missing", "registered", "neurites_partial", "complete"}`; `coverage(inv, groups_dir, slices_dir, v4, exclude) -> DataFrame[slide, group_dir, n_tiffs, n_staged, n_registered, n_complete, ok]`.

- [ ] **Step 1: Write the failing tests**

```python
# neurites/tests/test_coverage.py
import json
from pathlib import Path

from neurites.coverage import section_status


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def test_section_status_ladder(tmp_path):
    v4 = tmp_path / "v4"
    assert section_status("a_MIA_vetrino1_s000", v4) == "missing"
    _write(v4 / "reports" / "a_MIA_vetrino1_s000_report.json", {})
    assert section_status("a_MIA_vetrino1_s000", v4) == "registered"
    _write(v4 / "neurites" / "a_MIA_vetrino1_s000" / "manifest.json", {"status": "partial"})
    assert section_status("a_MIA_vetrino1_s000", v4) == "neurites_partial"
    _write(v4 / "neurites" / "a_MIA_vetrino1_s000" / "manifest.json", {"status": "complete"})
    assert section_status("a_MIA_vetrino1_s000", v4) == "complete"
```

- [ ] **Step 2: Run to verify it fails**

Run: `cd neurites && uv run pytest tests/test_coverage.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'neurites.coverage'`

- [ ] **Step 3: Implement**

```python
# neurites/src/neurites/coverage.py
"""How far each slide of the archive has come; the only definition of 'covered'."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def section_status(name: str, v4: Path) -> str:
    if not (v4 / "reports" / f"{name}_report.json").exists():
        return "missing"
    manifest = v4 / "neurites" / name / "manifest.json"
    if not manifest.exists():
        return "registered"
    return "complete" if json.load(open(manifest)).get("status") == "complete" else "neurites_partial"


def coverage(inv: pd.DataFrame, groups_dir: Path, slices_dir: Path, v4: Path,
             exclude: set[str]) -> pd.DataFrame:
    rows = []
    for r in inv.itertuples():
        if r.slide in exclude:
            continue
        names = sorted(p.stem for p in (groups_dir / r.group_dir / r.slide / "brainreg_input").glob("*.tif"))
        status = [section_status(n, v4) for n in names]
        rows.append({"slide": r.slide, "group_dir": r.group_dir, "n_tiffs": len(names),
                     "n_staged": r.n_staged, "n_registered": sum(s != "missing" for s in status),
                     "n_complete": sum(s == "complete" for s in status),
                     "ok": len(names) > 0 and all(s == "complete" for s in status)})
    return pd.DataFrame(rows)
```

```python
# neurites/scripts/coverage_report.py
"""Print per-folder coverage and exit 1 unless every non-excluded slide is complete.
Slides without TIFFs (SNI) count as not covered until they are exported."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

from neurites.config import REPO_ROOT, load_config
from neurites.coverage import coverage
from neurites.inventory import build_inventory


def main() -> int:
    groups, slices = Path(load_config().io.groups_dir), REPO_ROOT / "slices"
    exclude = set(yaml.safe_load(open(REPO_ROOT / "config_v4.yaml")).get("exclude_slices") or [])
    cov = coverage(build_inventory(groups, slices), groups, slices, REPO_ROOT / "v4", exclude)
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
```

- [ ] **Step 4: Run to verify it passes**

Run: `cd neurites && uv run pytest tests/test_coverage.py -v`
Expected: PASS

- [ ] **Step 5: Run it now as the baseline**

Run: `cd neurites && uv run python scripts/coverage_report.py; echo exit=$?`
Expected today: about 11 slides ok out of 337, exit=1. This number is what the waves must take to 337 (or to 337 minus the slides the user explicitly excludes or defers).

- [ ] **Step 6: Commit**

```bash
git add neurites/src/neurites/coverage.py neurites/scripts/coverage_report.py neurites/tests/test_coverage.py
git commit -m "feat(utils): archive coverage report with per-slide completeness"
```

---

### Task 12: Docs, amendment and final review

**Files:**
- Modify: `plan/2026-10-12-neurite-directionality-design.md` (amendment 11), `neurites/README.md`

- [ ] **Step 1: Record amendment 11** under the existing amendments: scope widened from 68 MIA/Sham sections to all `groups/` slides; replication unit moves from section to animal; arm labels come from `config/animals.yaml`; list the decisions taken in Tasks 4, 5, 8.

- [ ] **Step 2: README section "Running the whole archive"**: the wave order, `inventory.py`, `stage_slices.py`, `coverage_report.py`, `compare_arms.py`, and the compute/storage figures actually measured in Task 8/9.

- [ ] **Step 3: Whole-branch review** with the final reviewer per the executing-plans skill, using the Review Focus list above verbatim; ledger the rulings and deferred minors.

- [ ] **Step 4: Run the suite, commit docs, then `superpowers:finishing-a-development-branch`.**

```bash
cd neurites && uv run pytest -q
git add plan/2026-10-12-neurite-directionality-design.md neurites/README.md
git commit -m "docs(utils): full-archive coverage workflow and design amendment 11"
```

---

## Self-review

- **Spec coverage:** every group is reached by Tasks 3 (staging), 6 (registration), 7 (scene maps), 9 (neurites), 11 (proof); SNI/SNI_sham are explicitly gated by Task 4 and shown as not covered until resolved; the case-vs-control statistic is Task 10; the condition table (Task 2) removes the hard-coded MIA/Sham label.
- **Placeholders:** the only unspecified items are marked as decision gates with the question and the options (Task 4 export, Task 5 held slides, Task 8 speed-up). Two commands depend on an unverified key name (`series_ap.json` layout in Task 5, report key `tissue_dice` in Task 6, `--only-tile` in Task 8); each says to read one file first and adjust that one name.
- **Type consistency:** `parse_slide` keys (`animal, model, role, slide_no, suffix`) are used identically in Tasks 1–3; `role` values are `case`/`control` everywhere; `section_condition` returns `(animal, model, role)` and is consumed in that order in `stage_slices.py` and `aggregate.py`.
- **Review Focus:** items 1, 4 have tests (Tasks 1, 2, 10); items 2, 3, 5 are enforced by gates in Tasks 5, 7, 9, 11 rather than unit tests because they depend on real data.

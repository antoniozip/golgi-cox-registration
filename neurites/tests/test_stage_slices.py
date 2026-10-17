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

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

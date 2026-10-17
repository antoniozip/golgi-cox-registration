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

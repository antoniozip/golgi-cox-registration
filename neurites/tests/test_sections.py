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
    assert sorted(s.name for s in secs) == ["3_MIA_vetrino1_s000", "5_MIA_Sham_Vetrino1_s001"]
    assert {s.group for s in secs} == {"MIA", "Veh_MIA"}


def test_repo_lists_at_least_the_first_68_sections_once():
    """The archive grows wave by wave: the 68 sections of the first batch stay listed, no name repeats."""
    from neurites.config import REPO_ROOT
    if not (REPO_ROOT / "slices").exists():
        import pytest
        pytest.skip("no slices/")
    names = [s.name for s in list_sections()]
    assert len(names) == len(set(names)) >= 68
    assert "3_MIA_vetrino3_s000" in names and "5_MIA_Sham_Vetrino7_s005" in names

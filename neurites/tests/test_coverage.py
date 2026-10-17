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


def _slide(groups: Path, folder: str, stem: str, n: int) -> None:
    (groups / folder).mkdir(parents=True, exist_ok=True)
    (groups / folder / f"{stem}.czi").write_bytes(b"0")
    for i in range(n):
        p = groups / folder / stem / "brainreg_input" / f"{stem}_s{i:03d}.tif"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")


def test_coverage_counts_complete_slides_and_skips_excluded_groups_and_slides(tmp_path):
    from neurites.coverage import coverage
    from neurites.inventory import build_inventory
    groups, slices, v4 = tmp_path / "groups", tmp_path / "slices", tmp_path / "v4"
    _slide(groups, "BTZ", "25_BTZ_vetrino1", 2)
    _slide(groups, "BTZ", "25_BTZ_vetrino2", 2)
    _slide(groups, "SNI", "49_SNI_vetrino1", 0)
    _slide(groups, "MIA", "3_MIA_vetrino8", 2)
    for i in range(2):                       # vetrino1 fully done, vetrino2 only registered
        n = f"25_BTZ_vetrino1_s00{i}"
        _write(v4 / "reports" / f"{n}_report.json", {})
        _write(v4 / "neurites" / n / "manifest.json", {"status": "complete"})
        _write(v4 / "reports" / f"25_BTZ_vetrino2_s00{i}_report.json", {})
    cov = coverage(build_inventory(groups, slices), groups, slices, v4,
                   exclude={"3_MIA_vetrino8"}, exclude_groups={"SNI"}).set_index("slide")
    assert sorted(cov.index) == ["25_BTZ_vetrino1", "25_BTZ_vetrino2"]
    assert cov.loc["25_BTZ_vetrino1", ["n_registered", "n_complete", "ok"]].tolist() == [2, 2, True]
    assert cov.loc["25_BTZ_vetrino2", ["n_registered", "n_complete", "ok"]].tolist() == [2, 0, False]


def test_slide_without_tiffs_is_never_ok(tmp_path):
    from neurites.coverage import coverage
    from neurites.inventory import build_inventory
    groups, slices, v4 = tmp_path / "groups", tmp_path / "slices", tmp_path / "v4"
    _slide(groups, "BTZ", "25_BTZ_vetrino1", 0)
    cov = coverage(build_inventory(groups, slices), groups, slices, v4, exclude=set())
    assert cov.ok.tolist() == [False]

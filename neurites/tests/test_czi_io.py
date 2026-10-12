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

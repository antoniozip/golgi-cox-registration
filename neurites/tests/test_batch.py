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


def test_pending_reruns_sections_made_with_another_config(tmp_path):
    secs = [_sec(f"3_MIA_vetrino2_s00{i}") for i in range(3)]
    for s, extra in zip(secs, ({"config": "aaa"}, {"config": "bbb"}, {})):
        (tmp_path / s.name).mkdir()
        (tmp_path / s.name / "manifest.json").write_text(json.dumps({"status": "complete", **extra}))
    todo = pending_sections(secs, tmp_path, config="aaa")
    assert [s.name for s in todo] == [secs[1].name]        # no fingerprint = legacy, kept


def test_scene_match_flag_uses_the_iou():
    from neurites.run_section import scene_match_flags
    assert scene_match_flags({"iou": 0.5}, 0.8) == ["low scene match iou=0.50"]
    assert scene_match_flags({"iou": 0.9}, 0.8) == []

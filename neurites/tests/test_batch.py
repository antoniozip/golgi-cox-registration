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

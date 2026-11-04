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

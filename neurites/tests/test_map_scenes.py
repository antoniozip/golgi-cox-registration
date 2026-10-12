import importlib.util
from pathlib import Path

import numpy as np

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ms = _load("map_scenes")
bench = _load("bench_czi")


def test_match_scenes_square():
    cost = np.array([[-0.9, -0.1], [-0.2, -0.8]])
    pairs, missing, spare = ms.match_scenes(cost, ["a", "b"])
    assert sorted(pairs) == [(0, 0), (1, 1)] and missing == [] and spare == []


def test_match_scenes_fewer_scenes_than_sections():
    cost = np.array([[-0.9, -0.1, -0.2], [-0.2, -0.8, -0.1]])
    pairs, missing, spare = ms.match_scenes(cost, ["a", "b", "c"])
    assert sorted(pairs) == [(0, 0), (1, 1)]
    assert missing == ["c"] and spare == []


def test_match_scenes_more_scenes_than_sections():
    cost = np.array([[-0.9], [-0.2], [-0.1]])
    pairs, missing, spare = ms.match_scenes(cost, ["a"])
    assert pairs == [(0, 0)] and missing == [] and spare == [1, 2]


def test_slide_pending():
    assert ms.slide_pending(["a", "b"], {"a": {}}, {}) is True
    assert ms.slide_pending(["a", "b"], {"a": {}}, {"b": "s"}) is False
    assert ms.slide_pending(["a", "b"], {"a": {}, "b": {}}, {}) is False


def test_pick_regions_non_overlapping_and_central_first():
    regs = bench.pick_regions(1000, 1500, 400, 3)
    assert len(regs) == 3
    for i, (y, x) in enumerate(regs):
        assert 0 <= y and y + 400 <= 1000 and 0 <= x and x + 400 <= 1500
        for y2, x2 in regs[:i]:
            assert abs(y - y2) >= 400 or abs(x - x2) >= 400
    assert bench.pick_regions(300, 300, 400, 3) == []
    assert len(bench.pick_regions(500, 500, 400, 3)) == 1


def test_content_hw():
    t = np.zeros((50, 60), np.uint16)
    t[0:12, 0:30] = 7
    assert ms.content_hw(t) == (12, 30)
    assert ms.content_hw(np.zeros((5, 5), np.uint16)) == (0, 0)

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "analysis-output" / "regions" / "41_lateral_branches.py"


@pytest.fixture(scope="module")
def S():
    spec = importlib.util.spec_from_file_location("lateral_branches_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tile():
    lab = np.zeros((100, 100), np.int32)
    lab[2:9, 2:9] = 7          # soma blob near the top-left corner
    lab[2:9, 9:14] = 8         # a different neuron right next to it
    return lab


def test_window_for_pads_at_tile_edge(S):
    # scene (10, 10) with origin (0, 0) and scale 0.5 is tile pixel (5, 5)
    win = S.window_for(_tile(), (0, 0), 0.5, 10.0, 10.0, 7, 20)
    assert win.shape == (41, 41)
    assert win[20, 20]
    assert not win[:15].any()          # rows above the tile are padding
    assert not win[:, :15].any()


def test_window_for_selects_only_own_label(S):
    win = S.window_for(_tile(), (0, 0), 0.5, 10.0, 10.0, 7, 20)
    assert win.sum() == 49


def test_pia_axis_resolves_sign(S):
    # stored axis 10 deg and deviation 30 deg leave the pia axis at 40 or -20 deg
    near40 = S.pia_axis(10.0, 30.0, np.radians(38))
    near_m20 = S.pia_axis(10.0, 30.0, np.radians(-25))
    assert abs(np.degrees(near40) - 40) < 1e-6
    assert abs(np.degrees(near_m20) + 20) < 1e-6


def test_run_archive_skips_cached_sections(S, tmp_path):
    import pandas as pd

    calls = []

    def proc(sec, d):
        calls.append(sec)
        return pd.DataFrame({"section": [sec], "n_branches": [3]})

    pop = {"a": pd.DataFrame({"x": [1]}), "b": pd.DataFrame({"x": [2]})}
    first = S.run_archive({"a": pop["a"]}, tmp_path, proc, procs=1)
    assert calls == ["a"] and len(first) == 1
    both = S.run_archive(pop, tmp_path, proc, procs=1)
    assert calls == ["a", "b"]                       # "a" was read from the cache, not recomputed
    assert sorted(both.section) == ["a", "b"]
    assert not list(tmp_path.glob("*.tmp"))

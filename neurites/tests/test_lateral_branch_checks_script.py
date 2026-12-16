import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "analysis-output" / "regions" / "46_lateral_branch_checks.py"


@pytest.fixture(scope="module")
def S():
    spec = importlib.util.spec_from_file_location("lateral_branch_checks_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_label_at_uses_tile_origin_and_scale(S):
    lab = np.zeros((20, 30), int)
    lab[5, 10] = 7
    assert S.label_at(lab, (100.0, 200.0), 0.5, 110.0, 220.0) == 7
    assert S.label_at(lab, (100.0, 200.0), 0.5, 110.0, 400.0) == -1


def test_plane_axis_points_down_the_distance_map(S):
    yy, xx = np.indices((41, 41))
    dist = 500.0 + 10 * yy * np.cos(np.radians(30)) + 10 * xx * np.sin(np.radians(30))
    assert S.axial_diff(S.plane_axis_deg(dist, 20, 20, 6), 30.0) < 1e-6
    assert np.isnan(S.plane_axis_deg(np.full((41, 41), np.nan), 20, 20, 6))


def test_axial_diff_wraps(S):
    assert S.axial_diff(89.0, -89.0) == pytest.approx(2.0)

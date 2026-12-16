"""Helpers of analysis script 45 (lateral-branch sensitivity checks)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "analysis-output" / "regions" / "45_lateral_branch_sensitivity.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("lateral_sensitivity", SCRIPT)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_with_threshold_swaps_lateral_columns_without_touching_input(mod):
    R = pd.DataFrame({"n_lateral": [1], "L_lateral": [10.0], "f_lateral": [0.1],
                      "n_lateral_60": [0], "L_lateral_60": [5.0], "f_lateral_60": [0.05]})
    out = mod.with_threshold(R, 60)
    assert out[["n_lateral", "L_lateral", "f_lateral"]].iloc[0].tolist() == [0, 5.0, 0.05]
    assert R.f_lateral.iloc[0] == 0.1


def test_adjusted_effect_removes_a_covariate_that_explains_the_difference(mod):
    x = np.array([1.0, 2, 3, 4, 5, 6, 7, 8])
    W = pd.DataFrame({"role": ["control"] * 4 + ["case"] * 4, "x": x, "y": 2 * x})
    out = mod.adjusted_effect(W, "y", "x")
    assert out["raw"] == pytest.approx(8.0)
    assert out["adjusted"] == pytest.approx(0.0, abs=1e-9)


def test_adjusted_effect_keeps_an_effect_unrelated_to_the_covariate(mod):
    W = pd.DataFrame({"role": ["control"] * 4 + ["case"] * 4, "x": [1.0, 2, 3, 4] * 2,
                      "y": [0.0, 0.1, 0, 0.1, 5, 5.1, 5, 5.1]})
    out = mod.adjusted_effect(W, "y", "x")
    assert out["adjusted"] == pytest.approx(5.0)
    assert out["p_resid"] == pytest.approx(2 / 70)


def test_sample_per_animal_caps_each_animal_and_keeps_small_ones(mod):
    a = pd.DataFrame({"animal": ["1"] * 50, "i": range(50)})
    b = pd.DataFrame({"animal": ["1"] * 50 + ["2"] * 5, "i": range(55)})
    out = mod.sample_per_animal({"s1": a, "s2": b}, 30)
    n = pd.concat(out.values()).animal.value_counts()
    assert n["1"] == 30 and n["2"] == 5

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "analysis-output" / "regions" / "42_lateral_branch_tests.py"


@pytest.fixture(scope="module")
def S():
    spec = importlib.util.spec_from_file_location("lateral_branch_tests_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _neurons(animal, role, n, value, dx):
    return pd.DataFrame({"animal": animal, "role": role, "v": value, "dx_um": dx, "n": np.arange(n)})[:n]


def test_animal_means_needs_20_neurons(S):
    d = pd.concat([_neurons("A", "case", 25, 2.0, 100.0), _neurons("B", "case", 10, 5.0, 100.0)])
    m = S.animal_means(d, "v")
    assert list(m.animal) == ["A"] and m.v.iloc[0] == 2.0


def test_lr_values_is_left_minus_right_and_skips_midline(S):
    d = pd.concat([_neurons("A", "case", 30, 5.0, -100.0), _neurons("A", "case", 30, 3.0, 100.0),
                   _neurons("A", "case", 40, 99.0, 20.0),            # within 50 um of the midline: ignored
                   _neurons("B", "ctrl", 30, 5.0, -100.0), _neurons("B", "ctrl", 10, 3.0, 100.0)])
    m = S.lr_values(d, "v")
    assert list(m.animal) == ["A"] and m.v.iloc[0] == 2.0          # B has only 10 right-side neurons


def test_bands_are_below_l1_and_deep(S):
    assert S.BANDS["below L1"] == (0.10, 1.01) and S.BANDS["deep L5+L6"] == (0.50, 1.01)


def _archive(n_animals=3, n=40, untraced=0):
    """SSp-hl table, MIA only: every traced neuron has 10 branches, the first `untraced` of each animal have none."""
    rows = []
    for role in ("case", "control"):
        for a in range(n_animals):
            k = np.arange(n)
            t = k >= untraced
            rows.append(pd.DataFrame({
                "animal": f"{role}{a}", "role": role, "model": "MIA", "parcel_id": 423, "rel_depth": 0.6,
                "dx_um": np.where(k % 2, 100.0, -100.0), "L_total": np.where(t, 300.0, 0.0), "n_branches": t * 10,
                "n_lateral": t * 4, "L_lateral": t * 120.0, "f_lateral": np.where(t, 0.4, np.nan),
                "theta_smaller": np.where(t, 40.0 + a, np.nan),
                # an untraced neuron can still carry an angle from a one-pixel stub
                "theta_all": np.where(t, 30.0 + a, 90.0)}))
    return pd.concat(rows, ignore_index=True)


def _cell(Z, metric):
    q = Z[(Z.model == "MIA") & (Z.metric == metric) & (Z.band == "deep L5+L6") & (Z["mode"] == "both hemispheres")]
    return q[q.family.isin(["primary", "secondary"])].iloc[0]


def test_untraced_neurons_do_not_count_as_zero_branches(S):
    R = _archive(untraced=10)
    assert _cell(S.run(R), "n_branches").mean_case == 10.0
    assert _cell(S.run(R, keep_untraced=True), "n_branches").mean_case == 7.5


def test_run_leaves_cells_with_too_few_neurons_or_animals_untested(S):
    few_neurons, few_animals = S.run(_archive(n=15)), S.run(_archive(n_animals=2))
    assert np.isnan(_cell(few_neurons, "f_lateral").p) and np.isnan(_cell(few_animals, "f_lateral").p)
    assert np.isfinite(_cell(S.run(_archive()), "theta_smaller").p)


def test_whole_arbor_axis_is_its_own_family_on_traced_neurons(S):
    Z = S.run(_archive(untraced=10))
    q = Z[(Z.family == "whole arbor") & (Z.model == "MIA")]
    assert len(q) == 4 and set(q.metric) == {"theta_all"}              # 2 bands x both hemispheres / left - right
    assert q[q["mode"] == "both hemispheres"].mean_case.tolist() == [31.0, 31.0]


def test_group_values_are_means_and_sds_of_animal_means(S):
    g = S.group_values(_archive(untraced=10)).set_index(["model", "band", "role"]).loc[("MIA", "deep L5+L6", "case")]
    assert g["animals"] == 3 and g["n_lateral"] == 4.0 and g["L_lateral"] == 120.0
    assert g["theta_all"] == 31.0 and g["theta_all_sd"] == 1.0         # animal means 30, 31, 32

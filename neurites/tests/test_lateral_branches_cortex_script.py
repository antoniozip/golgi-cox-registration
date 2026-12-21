import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "analysis-output" / "regions" / "47_lateral_branches_cortex.py"


@pytest.fixture(scope="module")
def S():
    spec = importlib.util.spec_from_file_location("lateral_branches_cortex_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _neurons(parcels, n=40, untraced=0, shift=0.0):
    rows = []
    for parcel in parcels:
        for role in ("case", "control"):
            for a in range(4):
                k = np.arange(n)
                t = k >= untraced
                rows.append(pd.DataFrame({
                    "section": f"{role}{a}_s0", "animal": f"{role}{a}", "role": role, "model": "MIA", "parcel_id": parcel,
                    "rel_depth": 0.6, "dx_um": np.where(k % 2, 100.0, -100.0), "L_total": t * 300.0, "n_branches": t * 9,
                    "n_lateral": t * 4, "L_lateral": t * 120.0, "f_lateral": np.where(t, 0.4, np.nan),
                    "theta_smaller": np.where(t, 40.0 + a + shift * (role == "case"), np.nan), "theta_all": 30.0 + a,
                    "theta_stored": 30.0 + a}))
    return pd.concat(rows, ignore_index=True)


def test_sample_cells_caps_each_animal_and_area_and_drops_hl_and_l1(S):
    d = pd.DataFrame({"animal": "1", "parcel_id": np.repeat([408, 406, 423], 50), "rel_depth": 0.5, "k": np.arange(150)})
    l1 = pd.DataFrame({"animal": "1", "parcel_id": 405, "rel_depth": 0.05, "k": np.arange(200, 210)})
    out = pd.concat(S.sample_cells([{"1_s0": d, "1_s1": d.assign(k=d.k + 1000)}, {"1_s0": l1}], 60).values())
    assert out.groupby("parcel_id").size().to_dict() == {406: 60, 408: 60}
    assert out.k.is_unique


def test_bh_runs_over_all_areas_of_a_model_and_family(S):
    one, two = S.run(_neurons([408], shift=20.0)), S.run(_neurons([408, 406, 405], shift=20.0))
    q = lambda Z: Z[(Z.region == "M1") & (Z.metric == "theta_smaller") & (Z["mode"] == "both hemispheres")].iloc[0]
    assert q(one).p == q(two).p and q(one).family == "main"
    m = two[(two.family == "main") & two.p.notna()]
    from neurites.group_stats import bh_adjust
    np.testing.assert_allclose(m.p_bh, bh_adjust(m.p.to_numpy()))


def test_untraced_neurons_are_left_out_of_the_counts(S):
    Z = S.run(_neurons([408], untraced=10))
    assert Z[(Z.metric == "n_lateral") & (Z["mode"] == "both hemispheres")].mean_case.iloc[0] == 4.0


def test_area_list_is_the_isocortex_without_ssp_hl(S):
    from neurites.pia import cortical_mask
    ids = np.arange(600)
    known = {423, *S.AREAS}
    assert set(S.AREAS) <= set(ids[cortical_mask(ids)]) and 423 not in S.AREAS and 412 not in known


def test_axial_angle_to_vertical_and_tests_without_areas():
    K = _load_checks()
    assert K.from_vertical(pd.Series([0.0, 90.0, 179.0, -30.0])).tolist() == [0.0, 90.0, 1.0, 30.0]
    Z = pd.DataFrame({"family": "main", "model": "MIA", "region": ["A", "A", "orbital ventral", "B"],
                      "p": [0.04, 0.5, 0.001, np.nan]})
    r = K.without(Z, ["orbital ventral"]).iloc[0]
    assert (r.tests, r.raw_lt05, r.min_p) == (2, 1, 0.04)
    assert r.min_bh == 0.08


def _load_checks():
    path = Path(__file__).resolve().parents[2] / "analysis-output/regions/48_cortex_branch_checks.py"
    spec = importlib.util.spec_from_file_location("checks_48", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

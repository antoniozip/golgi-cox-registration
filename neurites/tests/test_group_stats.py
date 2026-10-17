# neurites/tests/test_group_stats.py
import numpy as np
import pandas as pd
import pytest

from neurites.group_stats import animal_means, assert_roles_resolved, bh_adjust, compare_arms


def _parcels(rows):
    return pd.DataFrame(rows, columns=["model", "parcel_id", "animal", "role", "section",
                                       "n_orient", "frac_orthogonal"])


def test_animal_means_average_sections_within_animal_and_drop_small_n():
    p = _parcels([("MIA", 420, "3", "case", "a", 50, 0.4), ("MIA", 420, "3", "case", "b", 50, 0.6),
                  ("MIA", 420, "3", "case", "c", 5, 0.9)])
    m = animal_means(p, "frac_orthogonal", min_n=10)
    assert m.frac_orthogonal.tolist() == [pytest.approx(0.5)]


def test_compare_arms_needs_three_animals_per_arm():
    rows = [("MIA", 420, str(a), "case", "s", 50, 0.5) for a in range(2)] + \
           [("MIA", 420, str(a + 10), "control", "s", 50, 0.4) for a in range(3)]
    res = compare_arms(animal_means(_parcels(rows), "frac_orthogonal"), "frac_orthogonal")
    assert res.n_case.tolist() == [2] and res.n_control.tolist() == [3]
    assert np.isnan(res.p.iloc[0])


def test_compare_arms_detects_separated_arms():
    rows = [("MIA", 420, str(a), "case", "s", 50, 0.8 + 0.01 * a) for a in range(4)] + \
           [("MIA", 420, str(a + 10), "control", "s", 50, 0.3 + 0.01 * a) for a in range(4)]
    res = compare_arms(animal_means(_parcels(rows), "frac_orthogonal"), "frac_orthogonal")
    assert res.p.iloc[0] < 0.05 and res["diff"].iloc[0] > 0.4


def test_bh_adjust_is_monotone_and_bounded():
    adj = bh_adjust(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.all(adj <= 1) and np.all(adj >= np.array([0.01, 0.04, 0.03, 0.5]))
    order = np.argsort([0.01, 0.04, 0.03, 0.5])
    assert np.all(np.diff(adj[order]) >= 0)


def test_assert_roles_resolved_blocks_unapproved_conflicts():
    conflicts = pd.DataFrame({"animal": ["5"], "model": ["MIA"], "roles": [["case", "control"]]})
    with pytest.raises(ValueError, match="5"):
        assert_roles_resolved(conflicts, table={})
    assert_roles_resolved(conflicts, table={"5": {"model": "MIA", "role": "control"}})

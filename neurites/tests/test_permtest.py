import numpy as np

from neurites.permtest import compare_arms_exact, exact_perm_p


def test_exact_perm_p_separated_arms():
    assert exact_perm_p(np.array([1.0, 2, 3]), np.array([4.0, 5, 6])) == 0.1


def test_exact_perm_p_identical_arms_is_one():
    assert exact_perm_p(np.array([1.0, 2, 3]), np.array([1.0, 2, 3])) == 1.0


def test_compare_arms_exact_reports_difference_and_p():
    a, b = np.array([5.0, 6, 7, 8]), np.array([1.0, 2, 3])
    r = compare_arms_exact(a, b)
    assert r["n_case"] == 4 and r["n_ctrl"] == 3
    assert abs(r["diff"] - (a.mean() - b.mean())) < 1e-12
    assert r["ci_lo"] < r["diff"] < r["ci_hi"]
    assert 0 < r["p"] <= 1


def test_compare_arms_exact_untestable_with_two_animals():
    r = compare_arms_exact(np.array([1.0, 2]), np.array([1.0, 2, 3]))
    assert "p" not in r and r["n_case"] == 2 and r["n_ctrl"] == 3


def test_compare_arms_exact_same_seed_same_interval():
    a, b = np.array([5.0, 6, 7, 9]), np.array([1.0, 2, 4])
    assert compare_arms_exact(a, b) == compare_arms_exact(a, b)

import numpy as np
import pandas as pd
import pytest

from neurites.aggregate import animal_group, collect_parcel_tables, parcel_stats


def _df(angles, parcel=5, length=50.0, orient=None, coh=0.5):
    n = len(angles)
    orient = [np.nan] * n if orient is None else orient
    return pd.DataFrame({
        "parcel_id": parcel, "has_vector": ~pd.isna(angles),
        "rel_angle_deg": angles, "length_um": np.where(pd.isna(angles), np.nan, length),
        "depth_um": 300.0, "near_boundary": False,
        "orient_dev_deg": orient, "orient_coherence": np.where(pd.isna(orient), np.nan, coh)})


def test_polarity_extremes():
    toward = parcel_stats(_df([0.0] * 12), 10).iloc[0]
    away = parcel_stats(_df([180.0] * 12), 10).iloc[0]
    tang = parcel_stats(_df([90.0] * 12), 10).iloc[0]
    assert toward.mean_cos == pytest.approx(1.0) and toward.frac_toward == 1.0
    assert away.mean_cos == pytest.approx(-1.0) and away.frac_away == 1.0
    assert tang.mean_cos == pytest.approx(0.0, abs=1e-9)
    assert toward.mean_angle_deg == 0.0 and toward.n_angle == 12


def test_few_valid_angles_give_nan_but_count_neurons():
    ang = [10.0] * 4 + [np.nan] * 20                     # 24 neurons, 4 valid angles
    r = parcel_stats(_df(ang), 10).iloc[0]
    assert r.n_neurons == 24 and r.n_angle == 4
    assert np.isnan(r.mean_angle_deg) and np.isnan(r.mean_cos) and np.isnan(r.mean_length_um)


def test_parcel_zero_excluded_and_groups_separate():
    df = pd.concat([_df([0.0] * 12, parcel=5), _df([180.0] * 12, parcel=7),
                    _df([90.0] * 12, parcel=0)])
    out = parcel_stats(df, 10)
    assert sorted(out.parcel_id) == [5, 7]


def test_orientation_statistics():
    dev = [5.0] * 6 + [20.0] * 2 + [45.0] * 2 + [80.0] * 2          # 12 valid of 14 neurons
    df = _df([np.nan] * 14, orient=dev + [np.nan] * 2, coh=0.4)
    r = parcel_stats(df, 10).iloc[0]
    assert r.n_neurons == 14 and r.n_orient == 12 and r.n_angle == 0
    assert r.frac_orthogonal == pytest.approx(8 / 12)                # deviation < 30
    assert r.frac_parallel == pytest.approx(2 / 12)                  # deviation > 60
    assert r.median_orient_dev_deg == pytest.approx(12.5)
    assert r.mean_orient_dev_deg == pytest.approx(np.mean(dev))
    assert r.mean_orient_coherence == pytest.approx(0.4)
    assert np.isnan(r.mean_angle_deg)                                # package stats independent


def test_few_valid_orientations_give_nan():
    r = parcel_stats(_df([np.nan] * 8, orient=[10.0] * 8), 10).iloc[0]
    assert r.n_orient == 8 and np.isnan(r.frac_orthogonal) and np.isnan(r.median_orient_dev_deg)


def test_animal_group():
    assert animal_group("3_MIA_vetrino3_s000") == ("3", "MIA")
    assert animal_group("5_MIA_Sham_Vetrino7_s002") == ("5", "Sham")


def test_collect_parcel_tables(tmp_path):
    for n in ("3_MIA_vetrino3_s000", "5_MIA_Sham_Vetrino1_s001"):
        pd.DataFrame({"parcel_id": [5], "n_neurons": [30]}).to_csv(
            tmp_path / f"{n}_parcels.csv", index=False)
    allp = collect_parcel_tables(tmp_path)
    assert set(allp["group"]) == {"MIA", "Sham"}
    assert set(allp["series"]) == {"3_MIA_vetrino3", "5_MIA_Sham_Vetrino1"}
    assert (tmp_path / "parcel_stats_all.csv").exists()


def test_animal_group_unchanged_for_the_mia_batch():
    from neurites.aggregate import animal_group
    assert animal_group("3_MIA_vetrino3_s000") == ("3", "MIA")
    assert animal_group("5_MIA_Sham_Vetrino7_s002") == ("5", "Sham")

import numpy as np

from neurites.assign import assign_geodesic

PX, ZUM = 1.0, 5.0


def _two_neurons():
    shape = (10, 80, 120)
    soma = np.zeros(shape, np.int32)
    neu = np.zeros(shape, bool)
    soma[2, 38:43, 20:25] = 1                    # neuron A, plane 2
    neu[2, 40, 25:110] = True                    # A's dendrite along x
    soma[8, 10:15, 60:65] = 2                    # neuron B, plane 8
    neu[8, 15:70, 62] = True                     # B's dendrite along y
    return neu, soma


def test_crossing_neurons_in_different_planes_stay_separate():
    neu, soma = _two_neurons()
    lab = assign_geodesic(neu, soma, PX, ZUM, max_arbor_um=500.0)
    assert lab.dtype == np.int32
    assert lab[2, 40, 100] == 1 and lab[8, 60, 62] == 2
    assert set(np.unique(lab[2][lab[2] > 0])) == {1}
    assert set(np.unique(lab[8][lab[8] > 0])) == {2}
    assert lab[2, 40, 62] == 1 and lab[8, 40, 62] == 2      # same xy, different planes


def test_arbor_cap():
    neu, soma = _two_neurons()
    lab = assign_geodesic(neu, soma, PX, ZUM, max_arbor_um=40.0)
    assert lab[2, 40, 45] == 1                  # ~20 um from the soma edge
    assert lab[2, 40, 100] == 0                 # ~75 um away


def test_nearest_soma_wins_in_one_plane():
    soma = np.zeros((3, 40, 100), np.int32)
    neu = np.zeros((3, 40, 100), bool)
    soma[1, 18:22, 5:9] = 1
    soma[1, 18:22, 90:94] = 2
    neu[1, 19:21, 9:90] = True
    lab = assign_geodesic(neu, soma, PX, ZUM, max_arbor_um=500.0)
    assert lab[1, 20, 30] == 1 and lab[1, 20, 70] == 2


def test_no_somata_gives_empty():
    neu = np.ones((2, 5, 5), bool)
    lab = assign_geodesic(neu, np.zeros((2, 5, 5), np.int32), PX, ZUM, 100.0)
    assert not lab.any()


def _col(shape=(8, 12, 12)):
    return np.zeros(shape, np.int32), np.zeros(shape, bool)


def test_dendrite_climbs_planes():
    soma, neu = _col()
    soma[2, 5, 5] = 1
    for k in range(1, 5):
        neu[2 + k, 5, 5 + k] = True
    lab = assign_geodesic(neu, soma, PX, ZUM, 500.0)
    assert all(lab[2 + k, 5, 5 + k] == 1 for k in range(1, 5))


def test_z_step_weighted_by_z_um():
    soma, neu = _col()
    soma[1, 5, 5] = 1
    neu[2:6, 5, 5] = True                       # 4 planes up: 20 um
    assert assign_geodesic(neu, soma, PX, ZUM, 20.1)[5, 5, 5] == 1
    assert assign_geodesic(neu, soma, PX, ZUM, 19.9)[5, 5, 5] == 0


def test_diagonal_edge_length():
    soma, neu = _col()
    soma[2, 5, 5] = 1
    neu[3, 6, 6] = True                         # sqrt(25 + 1 + 1) = 5.196 um
    assert assign_geodesic(neu, soma, PX, ZUM, 5.2)[3, 6, 6] == 1
    assert assign_geodesic(neu, soma, PX, ZUM, 5.19)[3, 6, 6] == 0


def test_isolated_and_touching_somata_keep_labels():
    soma, neu = _col()
    soma[1, 2, 2] = 7
    soma[4, 8, 8] = 3
    soma[4, 8, 9] = 4
    lab = assign_geodesic(neu, soma, PX, ZUM, 100.0)
    assert lab[1, 2, 2] == 7 and lab[4, 8, 8] == 3 and lab[4, 8, 9] == 4


def test_shape_mismatch_raises():
    import pytest
    with pytest.raises(ValueError):
        assign_geodesic(np.zeros((2, 3, 3), bool), np.zeros((2, 3, 4), np.int32), PX, ZUM, 10.0)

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

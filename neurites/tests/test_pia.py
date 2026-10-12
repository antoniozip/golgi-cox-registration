import numpy as np
import pytest

from neurites.pia import pia_distance_um, pial_surface


def _case():
    tissue = np.zeros((200, 200), bool)
    tissue[20:180, 50:180] = True            # hemisection: cut edge at col 50
    labels = np.zeros((200, 200), np.uint16)
    labels[20:180, 0:180] = 1                # atlas spans both hemispheres
    return tissue, labels


def test_cut_edge_is_not_pia():
    tissue, labels = _case()
    d = pia_distance_um(tissue, labels, 10.0, 100.0)
    assert d.dtype == np.float32
    assert d[22, 100] <= 30.0                 # next to the dorsal surface
    assert d[100, 52] > 600.0                 # next to the cut edge: pia is ~70 px away (corner within tol)


def test_pia_pixels_lie_on_the_outer_surface():
    tissue, labels = _case()
    pia = pial_surface(tissue, labels, 10.0, 100.0)
    assert pia[20, 100] and pia[179, 100] and pia[100, 179]
    assert not pia[100, 50]


def test_no_pia_raises():
    tissue, _ = _case()
    with pytest.raises(ValueError, match="no pial surface"):
        pial_surface(tissue, np.zeros((200, 200), np.uint16), 10.0, 100.0)

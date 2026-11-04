import numpy as np
import pytest
from skimage.draw import disk

from neurites.direction import neuron_vectors

PX = 0.7


def _dist(h=260, w=200):
    return np.arange(h, dtype=np.float64)[:, None] * np.ones((1, w))   # pia = top edge


def _neuron(img, label, cy, cx, arms, r=6, width=3, length=80):
    rr, cc = disk((cy, cx), r, shape=img.shape)
    img[rr, cc] = label
    for dy, dx in arms:
        for t in range(length):
            y, x = cy + dy * t, cx + dx * t
            img[y - width // 2:y + width // 2 + 1, x - width // 2:x + width // 2 + 1] = label


def test_arbor_toward_pia_has_small_angle():
    img = np.zeros((260, 200), np.int32)
    _neuron(img, 1, 150, 100, [(-1, 0)])                 # extends up, pia is at the top
    df = neuron_vectors([img], _dist(), PX, 30)
    assert len(df) == 1 and bool(df.loc[0, "has_vector"])
    assert df.loc[0, "rel_angle_deg"] < 20
    assert df.loc[0, "depth_um"] == pytest.approx(150 * PX, rel=0.05)
    assert df.loc[0, "length_um"] > 40


def test_arbor_away_from_pia_has_large_angle():
    img = np.zeros((260, 200), np.int32)
    _neuron(img, 1, 60, 100, [(1, 0)])                   # extends down, away from the pia
    df = neuron_vectors([img], _dist(), PX, 30)
    assert df.loc[0, "rel_angle_deg"] > 160


def test_symmetric_neuron_has_no_vector_nan_angle():
    img = np.zeros((260, 200), np.int32)
    _neuron(img, 1, 130, 100, [(-1, 0), (1, 0), (0, -1), (0, 1)], length=50)
    df = neuron_vectors([img], _dist(), PX, 30)
    assert len(df) == 1 and not bool(df.loc[0, "has_vector"])
    assert np.isnan(df.loc[0, "rel_angle_deg"]) and np.isnan(df.loc[0, "length_um"])


def test_single_label_image_is_one_neuron_not_relabelled():
    img = np.zeros((260, 200), np.int32)
    _neuron(img, 7, 150, 100, [(-1, 0)])
    img[10:14, 10:14] = 7                                # a disconnected piece, same label
    df = neuron_vectors([img], _dist(), PX, 30)
    assert list(df["soma_id"]) == [7]                    # not split by connected components


def test_two_layers_and_small_regions_dropped():
    a = np.zeros((260, 200), np.int32)
    b = np.zeros((260, 200), np.int32)
    _neuron(a, 1, 150, 100, [(-1, 0)])
    _neuron(b, 2, 150, 100, [(1, 0)], length=60)
    b[5:7, 5:7] = 3                                      # 4 px speck < min_area_px
    df = neuron_vectors([a, b], _dist(), PX, 30)
    assert sorted(df["soma_id"]) == [1, 2] and sorted(df["layer"]) == [0, 1]


def test_no_regions_gives_empty_table_with_columns():
    df = neuron_vectors([np.zeros((10, 10), np.int32)], np.zeros((10, 10)), PX, 30)
    assert len(df) == 0 and "rel_angle_deg" in df.columns

import numpy as np
import pytest
from skimage.draw import disk

from neurites.orientation import neuron_orientation
from neurites.soma import Soma

PX = 0.7
H = W = 260


def _draw(img, label, cy, cx, arms, length=80, r=6, width=3):
    rr, cc = disk((cy, cx), r, shape=img.shape)
    img[rr, cc] = label
    for dy, dx in arms:
        n = np.hypot(dy, dx)
        for t in range(length):
            y, x = int(round(cy + dy / n * t)), int(round(cx + dx / n * t))
            img[y - width // 2:y + width // 2 + 1, x - width // 2:x + width // 2 + 1] = label


def _soma(label=1, y=130, x=130):
    return Soma(label=label, z=0, y=float(y), x=float(x), radius_um=4.0, n_planes=3)


def _dist_up():
    return np.arange(H, dtype=np.float64)[:, None] * np.ones((1, W))     # pia at the top


def _run(img, dist, radius_um=100.0, min_px=20):
    return neuron_orientation([img], [_soma()], dist, PX, radius_um, min_px)


def test_arbor_along_the_pia_axis_is_orthogonal_to_the_surface():
    img = np.zeros((H, W), np.int32)
    _draw(img, 1, 130, 130, [(-1, 0), (1, 0)])
    row = _run(img, _dist_up()).iloc[0]
    assert row["orient_dev_deg"] < 10 and row["orient_coherence"] > 0.7
    assert abs(np.sin(np.radians(row["orient_axis_deg"]))) < 0.1      # axis along the rows


def test_arbor_across_the_pia_axis_is_parallel_to_the_surface():
    img = np.zeros((H, W), np.int32)
    _draw(img, 1, 130, 130, [(0, -1), (0, 1)])
    assert _run(img, _dist_up()).iloc[0]["orient_dev_deg"] > 80


def test_oblique_pia_direction_is_followed():
    r, c = np.mgrid[0:H, 0:W]
    dist = (r + c) / np.sqrt(2)                           # pia towards the top-left corner
    img = np.zeros((H, W), np.int32)
    _draw(img, 1, 130, 130, [(-1, -1), (1, 1)])
    assert _run(img, dist).iloc[0]["orient_dev_deg"] < 10
    img = np.zeros((H, W), np.int32)
    _draw(img, 1, 130, 130, [(-1, 1), (1, -1)])           # perpendicular to the pia axis
    assert _run(img, dist).iloc[0]["orient_dev_deg"] > 80


def test_radial_arbor_has_low_coherence():
    img = np.zeros((H, W), np.int32)
    _draw(img, 1, 130, 130, [(-1, 0), (1, 0), (0, -1), (0, 1)], length=60)
    assert _run(img, _dist_up()).iloc[0]["orient_coherence"] < 0.4


def test_only_pixels_within_the_radius_count():
    img = np.zeros((H, W), np.int32)
    _draw(img, 1, 130, 130, [(-1, 0), (1, 0)], length=40)             # 28 um vertical stub
    img[130:134, 130:250] = 1                                         # long horizontal branch
    near = _run(img, _dist_up(), radius_um=40.0).iloc[0]["orient_dev_deg"]
    far = _run(img, _dist_up(), radius_um=100.0).iloc[0]["orient_dev_deg"]
    assert near < 20 and far > near + 20


def test_too_little_arbor_gives_nan():
    img = np.zeros((H, W), np.int32)
    rr, cc = disk((130, 130), 6, shape=img.shape)
    img[rr, cc] = 1
    row = _run(img, _dist_up()).iloc[0]
    assert np.isnan(row["orient_dev_deg"]) and np.isnan(row["orient_coherence"])


def test_soma_in_the_second_layer_and_empty_input():
    a = np.zeros((H, W), np.int32)
    b = np.zeros((H, W), np.int32)
    _draw(b, 1, 130, 130, [(-1, 0), (1, 0)])
    df = neuron_orientation([a, b], [_soma()], _dist_up(), PX, 100.0, 20)
    assert list(df["soma_id"]) == [1] and df.iloc[0]["orient_dev_deg"] < 10
    assert len(neuron_orientation([a], [], _dist_up(), PX, 100.0, 20)) == 0


def test_local_axis_exposes_axis_and_pixels_used():
    from neurites.orientation import local_axis
    img = np.zeros((H, W), np.int32)
    _draw(img, 1, 130, 130, [(-1, 0), (1, 0)])
    ax = local_axis([img], _soma(), _dist_up(), int(100 / PX), 20)
    assert abs(np.sin(ax.phi)) < 0.1                       # axis along the rows (vertical)
    assert abs(np.cos(ax.pia_phi)) > 0.99 and ax.coherence > 0.7
    assert len(ax.rows) == len(ax.cols) > 20
    assert np.all((ax.rows - 130) ** 2 + (ax.cols - 130) ** 2 <= int(100 / PX) ** 2)
    assert local_axis([np.zeros((H, W), np.int32)], _soma(), _dist_up(), int(100 / PX), 20) is None

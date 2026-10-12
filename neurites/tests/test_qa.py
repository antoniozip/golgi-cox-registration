import numpy as np

from neurites.qa import crop_panels, parcel_points
from neurites.soma import Soma


def _stack() -> np.ndarray:
    stack = np.full((4, 60, 60), 200, np.uint8)
    stack[:, 30, 10:50] = 40
    return stack


def test_crop_panels_geometry_and_overlay():
    stack = _stack()
    nm = stack < 100
    somas = [Soma(1, 2, 20.0, 40.0, 5.0, 3)]  # y=20, x=40
    fig = crop_panels(stack, somas, nm, 0.7)
    assert len(fig.axes) == 2
    ax = fig.axes[1]
    assert len(ax.patches) == len(somas)
    assert tuple(ax.patches[0].center) == (40.0, 20.0)
    ov = ax.images[-1].get_array()
    assert np.array_equal(np.asarray(ov)[..., 3] > 0, nm.any(axis=0))
    lab = np.zeros((60, 60), np.int32)
    lab[28:33, 10:50] = 1
    assert len(crop_panels(stack, somas, nm, 0.7, extra=[("labels", lab)]).axes) == 3


def test_crop_panels_degenerate_inputs():
    stack = _stack()
    empty_mask = np.zeros(stack.shape, bool)
    zero_lab = np.zeros((60, 60), np.int32)
    fig = crop_panels(stack, [], empty_mask, 0.7, extra=[("none", zero_lab)])
    assert len(fig.axes) == 3
    assert len(fig.axes[1].patches) == 0


def test_parcel_points_inside_nonconvex_parcel_and_skips_empty():
    lab = np.zeros((40, 40), np.int32)
    yy, xx = np.mgrid[:40, :40]
    ring = (yy - 20) ** 2 + (xx - 20) ** 2
    lab[(ring <= 15 ** 2) & (ring >= 10 ** 2) & (xx < 20)] = 7  # crescent
    lab[2:5, 30:35] = 3
    pts = parcel_points(lab, [7, 99, 3], 3)
    assert [p[0] for p in pts] == [7, 3]
    for pid, y, x in pts:
        assert lab[int(y), int(x)] == pid
    assert len(parcel_points(lab, [7, 3], 1)) == 1

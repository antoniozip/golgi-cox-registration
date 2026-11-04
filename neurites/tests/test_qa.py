import numpy as np

from neurites.qa import crop_panels, default_focus_z, parcel_points, stretch
from neurites.soma import Soma


def _stack() -> np.ndarray:
    stack = np.full((12, 60, 60), 200, np.uint8)
    stack[:, 30, 10:50] = 40
    return stack


def _solid(ax) -> list:
    return [p for p in ax.patches if tuple(p.get_edgecolor())[:3] == (1.0, 0.0, 0.0)]


def test_geometry_and_focal_overlay():
    stack = _stack()
    nm = np.zeros(stack.shape, bool)
    nm[2, 30, 10:50] = True
    nm[5, 10, 10:20] = True
    somas = [Soma(1, 2, 20.0, 40.0, 5.0, 3), Soma(2, 9, 10.0, 10.0, 5.0, 3)]
    fig = crop_panels(stack, somas, nm, 0.7, focus_z=2)
    assert len(fig.axes) == 2
    p1, p2 = fig.axes
    assert len(p1.patches) == 2
    assert tuple(p1.patches[0].center) == (40.0, 20.0)
    assert len(p2.patches) == 1 and len(_solid(p2)) == 1
    assert tuple(p2.patches[0].center) == (40.0, 20.0)
    ov = np.asarray(p2.images[-1].get_array())
    assert np.array_equal(ov[..., 3] > 0, nm[2])
    assert "z=2" in p2.get_title() and "1 somata" in p2.get_title()
    lab = np.zeros((60, 60), np.int32)
    lab[28:33, 10:50] = 1
    assert len(crop_panels(stack, somas, nm, 0.7, extra=[("l", lab)], focus_z=2).axes) == 3


def test_default_focus_z():
    ss = [Soma(1, 5, 1.0, 1.0, 5.0, 1), Soma(2, 3, 1.0, 1.0, 5.0, 1),
          Soma(3, 3, 1.0, 1.0, 5.0, 1), Soma(4, 5, 1.0, 1.0, 5.0, 1)]
    assert default_focus_z(ss, 12) == 3
    assert default_focus_z([], 12) == 6


def test_degenerate_inputs():
    stack = _stack()
    zero_lab = np.zeros((60, 60), np.int32)
    fig = crop_panels(stack, [], np.zeros(stack.shape, bool), 0.7, extra=[("n", zero_lab)])
    assert len(fig.axes) == 3 and len(fig.axes[1].patches) == 0
    const = np.full((4, 20, 20), 77, np.uint8)
    crop_panels(const, [], np.zeros(const.shape, bool), 0.7)
    assert stretch(const[0]).max() == 0.0


def test_parcel_points_inside_nonconvex_parcel_and_skips_empty():
    lab = np.zeros((40, 40), np.int32)
    yy, xx = np.mgrid[:40, :40]
    ring = (yy - 20) ** 2 + (xx - 20) ** 2
    lab[(ring <= 15 ** 2) & (ring >= 10 ** 2) & (xx < 20)] = 7
    lab[2:5, 30:35] = 3
    pts = parcel_points(lab, [7, 99, 3], 3)
    assert [p[0] for p in pts] == [7, 3]
    for pid, y, x in pts:
        assert lab[int(y), int(x)] == pid
    assert len(parcel_points(lab, [7, 3], 1)) == 1

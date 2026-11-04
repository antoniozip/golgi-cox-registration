import numpy as np
from skimage.draw import disk

from neurites.config import SomaCfg
from neurites.soma import darkness, detect_somata, disk_opening

PX = 0.7


def _stack(shape=(8, 120, 120), seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(200 + rng.normal(0, 3, shape), 0, 255).astype(np.uint8)


def _add_disk(st, planes, cy, cx, r, value=20):
    rr, cc = disk((cy, cx), r, shape=st.shape[1:])
    for z in planes:
        st[z][rr, cc] = value


def _add_hline(st, planes, y, x0, x1, width=2, value=30):
    for z in planes:
        st[z][y:y + width, x0:x1] = value


def test_darkness_range():
    d = darkness(np.array([[0, 100, 200, 255]], np.uint8), 200.0)
    assert d.dtype == np.float32
    assert d[0, 0] == 1.0 and d[0, 3] == 0.0 and 0.49 < d[0, 1] < 0.51


def test_disk_opening_removes_thin_keeps_thick():
    m = np.zeros((80, 80), bool)
    m[10:40, 10:40] = True            # 30 x 30 square
    m[60:62, 5:75] = True             # 2 px line
    o = disk_opening(m, 5)
    assert o[25, 25] and not o[60:62, 5:75].any()
    assert disk_opening(np.zeros((5, 5), bool), 3).sum() == 0


def test_detects_soma_not_dendrite():
    st = _stack()
    _add_disk(st, (3, 4, 5), 60, 60, 8)
    _add_hline(st, (3, 4, 5), 59, 20, 110)          # dendrite through the soma
    somas, labels = detect_somata(st, PX, SomaCfg())
    assert len(somas) == 1
    s = somas[0]
    assert abs(s.y - 60) < 3 and abs(s.x - 60) < 3 and s.z in (3, 4, 5)
    assert 4.5 < s.radius_um < 7.0 and s.n_planes == 3
    assert labels.dtype == np.int32 and set(np.unique(labels)) == {0, 1}


def test_line_only_has_no_soma():
    st = _stack()
    _add_hline(st, (3, 4, 5), 59, 20, 110)
    somas, labels = detect_somata(st, PX, SomaCfg())
    assert somas == [] and labels.max() == 0


def test_too_large_or_single_plane_rejected():
    st = _stack()
    _add_disk(st, (3, 4, 5), 60, 60, 20)            # 28 um across > 20
    assert detect_somata(st, PX, SomaCfg())[0] == []
    st = _stack()
    _add_disk(st, (4,), 60, 60, 8)                  # one plane only
    assert detect_somata(st, PX, SomaCfg())[0] == []

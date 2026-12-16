import numpy as np
from skimage.draw import disk

from neurites.branches import Branch, neuron_branch_metrics, skeleton_branches
from neurites.orientation import local_axis
from neurites.soma import Soma

N = 121
C = N // 2
SOMA_R = 4.0
RADIUS = 60


def _img() -> np.ndarray:
    img = np.zeros((N, N), bool)
    rr, cc = disk((C, C), SOMA_R, shape=img.shape)
    img[rr, cc] = True
    return img


def _line(img, y0, x0, deg, length, width=3):
    """Thick line from (y0, x0); deg is the angle from the row axis (0 = straight down)."""
    dy, dx = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    h = width // 2
    for t in range(length):
        y, x = round(y0 + dy * t), round(x0 + dx * t)
        img[y - h:y + h + 1, x - h:x + h + 1] = True
    return y0 + dy * (length - 1), x0 + dx * (length - 1)


def _run(img, spur=8.0):
    return skeleton_branches(img, soma_r_px=SOMA_R, radius_px=RADIUS, spur_px=spur, px_um=1.0)


def test_straight_line_is_one_trunk_branch():
    img = _img()
    _line(img, C, C, 0, 60)
    br = _run(img)
    assert len(br) == 1
    b = br[0]
    assert b.on_trunk
    assert 30 <= b.length_um <= 56
    assert abs(b.axis_rad) < 0.1


def test_y_shape_gives_trunk_plus_two_side_branches():
    img = _img()
    y, x = _line(img, C, C, 0, 30)
    _line(img, y, x, 35, 30)
    _line(img, y, x, -35, 30)
    br = _run(img)
    assert len(br) == 3
    assert sum(b.on_trunk for b in br) == 2


def test_short_spur_is_pruned():
    img = _img()
    _line(img, C, C, 0, 60)
    _line(img, C + 30, C, 90, 8)
    assert len(_run(img, spur=0.0)) > 1
    assert len(_run(img, spur=8.0)) == 1


def test_loop_does_not_break_trunk():
    img = _img()
    y, x = _line(img, C, C, 0, 20)
    r = np.hypot(*(np.indices(img.shape) - np.array([y + 10, x])[:, None, None]))
    img[(r >= 8) & (r <= 11)] = True
    br = _run(img)
    assert br
    trunk = [b for b in br if b.on_trunk]
    assert trunk
    assert sum(b.length_um for b in trunk) <= sum(b.length_um for b in br)
    pix = [set(zip(b.ys.tolist(), b.xs.tolist())) for b in trunk]
    for i, a in enumerate(pix):
        for b in pix[i + 1:]:
            assert not (a & b - {(0, 0)}) or len(a & b) <= 1


def test_disconnected_piece_is_ignored():
    img = _img()
    _line(img, C, C, 0, 60)
    _line(img, 15, 10, 0, 30)
    br = _run(img)
    assert br
    assert all(b.xs.min() > 40 for b in br)


def test_empty_or_inside_soma_returns_empty():
    assert _run(np.zeros((N, N), bool)) == []
    assert _run(_img()) == []


# ---- per-neuron metrics ------------------------------------------------------------------------

PIA = 0.3


def _br(dev_deg: float, length: float, trunk: bool = False) -> Branch:
    ax = PIA + np.radians(dev_deg)
    n = max(int(length), 1)
    return Branch(length, float(ax), n, trunk, np.arange(n), np.zeros(n, int), np.full(n, ax))


def test_lateral_branch_counted_at_50_deg():
    m = neuron_branch_metrics([_br(0, 40, True), _br(49, 20), _br(51, 30)], PIA)
    assert m["n_branches"] == 3
    assert m["n_lateral"] == 1
    assert m["L_total"] == 90 and m["L_lateral"] == 30
    assert abs(m["f_lateral"] - 1 / 3) < 1e-9
    assert neuron_branch_metrics([_br(0, 40, True), _br(49, 20)], PIA)["n_lateral"] == 0


def test_branch_under_min_length_counts_for_length_only():
    m = neuron_branch_metrics([_br(0, 40, True), _br(80, 6)], PIA)
    assert m["n_branches"] == 1 and m["n_lateral"] == 0
    assert m["L_total"] == 46 and m["L_lateral"] == 6


def test_no_non_trunk_branch_gives_nan_theta_smaller():
    m = neuron_branch_metrics([_br(10, 40, True)], PIA)
    assert np.isnan(m["theta_smaller"])
    assert m["n_lateral"] == 0
    assert abs(m["theta_trunk"] - 10) < 1e-6 and abs(m["theta_all"] - 10) < 1e-6


def test_empty_branch_list_gives_zero_counts_and_nan_angles():
    m = neuron_branch_metrics([], PIA)
    assert m["n_branches"] == 0 and m["n_lateral"] == 0 and m["L_total"] == 0 and m["L_lateral"] == 0
    for k in ("f_lateral", "theta_all", "theta_trunk", "theta_smaller"):
        assert np.isnan(m[k])


def test_theta_all_matches_local_axis():
    img = np.zeros((N, N), bool)
    _line(img, C, C, 30, 55)
    br = skeleton_branches(img, soma_r_px=0.0, radius_px=RADIUS, spur_px=0.0, px_um=1.0)
    theta = neuron_branch_metrics(br, 0.0)["theta_all"]
    dist = np.add.outer(np.arange(N, dtype=float), np.zeros(N))
    soma = Soma(label=1, z=0, y=float(C), x=float(C), radius_um=2.0, n_planes=3)
    ax = local_axis([img.astype(np.int32)], soma, dist, RADIUS, 5)
    dev = np.degrees(abs((ax.phi - ax.pia_phi + np.pi / 2) % np.pi - np.pi / 2))
    br_dev = neuron_branch_metrics(br, ax.pia_phi)["theta_all"]
    assert abs(br_dev - dev) < 0.5
    assert not np.isnan(theta)

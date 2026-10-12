import numpy as np
import pytest
from scipy import ndimage

from neurites.grid import (DIHEDRAL_OPS, INVERSE_OP, GridMap, apply_op,
                           fit_scene_to_tiff, op_point, op_shape)


@pytest.mark.parametrize("op", DIHEDRAL_OPS)
def test_op_point_matches_apply_op(op):
    rng = np.random.default_rng(0)
    a = rng.random((7, 11))
    out = apply_op(a, op)
    assert out.shape == op_shape(op, 7, 11)
    for _ in range(20):
        y, x = int(rng.integers(0, 7)), int(rng.integers(0, 11))
        oy, ox = op_point(op, y, x, 7, 11)
        assert out[int(oy), int(ox)] == a[y, x]


@pytest.mark.parametrize("op", DIHEDRAL_OPS)
def test_inverse_op(op):
    a = np.random.default_rng(1).random((5, 9))
    assert np.array_equal(apply_op(apply_op(a, op), INVERSE_OP[op]), a)


def _smooth(shape, seed=3):
    rng = np.random.default_rng(seed)
    return ndimage.gaussian_filter(rng.random(shape), 6)


@pytest.mark.parametrize("op", DIHEDRAL_OPS)
def test_fit_finds_op(op):
    base = _smooth((200, 300))
    thumb = apply_op(base, INVERSE_OP[op])
    thumb = ndimage.zoom(thumb, 0.7, order=1)           # different scale
    fit = fit_scene_to_tiff(thumb, base)
    assert fit.op == op and fit.ncc > 0.9


def test_fit_estimates_shift():
    base = _smooth((200, 300))
    thumb = np.roll(base, (5, -3), axis=(0, 1))
    fit = fit_scene_to_tiff(thumb, base)
    assert fit.op == "id"
    assert np.allclose(fit.shift_yx, (-5, 3), atol=1.5)


@pytest.mark.parametrize("op", DIHEDRAL_OPS)
def test_gridmap_round_trip(op):
    th, tw = 100, 150
    oh, ow = op_shape(op, th, tw)
    g = GridMap(scene_hw=(2000, 3000), thumb_hw=(th, tw), tiff_hw=(oh * 2, ow * 2),
                work_hw=(oh, ow), op=op, shift_yx=(3.0, -2.0), ref_um=0.347)
    rng = np.random.default_rng(2)
    y, x = rng.uniform(0, 1999, 50), rng.uniform(0, 2999, 50)
    ty, tx = g.scene_to_tiff(y, x)
    y2, x2 = g.tiff_to_scene(ty, tx)
    assert np.allclose(y, y2, atol=1e-6) and np.allclose(x, x2, atol=1e-6)
    wy, wx = g.scene_to_work(y, x)
    ty2, tx2 = g.work_to_tiff(wy, wx)
    assert np.allclose(ty, ty2, atol=1e-6)


def test_um_per_tiff_px():
    g = GridMap((2000, 3000), (100, 150), (200, 300), (100, 150), "id", (0, 0), 0.347)
    assert g.um_per_tiff_px == pytest.approx(0.347 * 2000 / 200)
    gt = GridMap((2000, 3000), (100, 150), (300, 200), (150, 100), "r90", (0, 0), 0.347)
    assert gt.um_per_tiff_px == pytest.approx(0.347 * 3000 / 300)

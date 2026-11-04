import numpy as np
import pytest

from neurites.grid import (DIHEDRAL_OPS, INVERSE_OP, GridMap, apply_op,
                           footprint_iou, op_point, op_shape)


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


def _canvas_map():
    # scene 2000x3000 -> thumb 100x150 -> content tiff 100x150 in a 160x200 canvas
    return GridMap((2000, 3000), (100, 150), (100, 150), (80, 100), "id", (0.0, 0.0),
                   0.347, canvas_hw=(160, 200))


def test_canvas_round_trip():
    g = _canvas_map()
    rng = np.random.default_rng(5)
    y, x = rng.uniform(0, 1999, 30), rng.uniform(0, 2999, 30)
    y2, x2 = g.tiff_to_scene(*g.scene_to_tiff(y, x))
    assert np.allclose(y, y2, atol=1e-6) and np.allclose(x, x2, atol=1e-6)


def test_scene_to_work_uses_canvas():
    g = _canvas_map()
    wy, wx = g.scene_to_work(1999, 2999)        # content corner (99, 149)
    assert wy == pytest.approx(99 * 79 / 159) and wx == pytest.approx(149 * 99 / 199)
    ty, tx = g.work_to_tiff(79, 99)             # working-grid corner = canvas corner
    assert (ty, tx) == (pytest.approx(159), pytest.approx(199))


def test_scene_corners_to_content_corners():
    g = _canvas_map()
    assert tuple(map(float, g.scene_to_tiff(0, 0))) == (0.0, 0.0)
    ty, tx = g.scene_to_tiff(1999, 2999)
    assert (float(ty), float(tx)) == (pytest.approx(99), pytest.approx(149))


def test_gridmap_from_record_canvas():
    from neurites.grid import gridmap_from_record
    rec = {"scene_hw": [2000, 3000], "thumb_hw": [100, 150], "tiff_hw": [100, 150],
           "canvas_hw": [160, 200], "op": "id", "shift_yx": [0.0, 0.0]}
    assert gridmap_from_record(rec, (80, 100), 0.347).canvas_hw == (160, 200)


def test_footprint_iou_identical_and_disjoint():
    tiff = np.zeros((20, 30), np.uint16)
    tiff[2:10, 3:12] = 500
    thumb = np.full((20, 30), 255, np.uint8)
    thumb[2:10, 3:12] = 40
    assert footprint_iou(thumb, tiff) == 1.0       # polarity differs, footprint same
    other = np.full((20, 30), 255, np.uint8)
    other[12:18, 15:25] = 40
    assert footprint_iou(other, tiff) == 0.0


def test_footprint_iou_pads_and_crops_top_left():
    tiff = np.zeros((20, 30), np.uint16)
    tiff[0:10, 0:10] = 1
    thumb = np.full((12, 50), 255, np.uint8)       # smaller rows, wider cols
    thumb[0:10, 0:10] = 0
    thumb[0:10, 40:50] = 0                         # cropped away
    assert footprint_iou(thumb, tiff) == 1.0

import numpy as np

from neurites.grid import GridMap
from neurites.tiling import plan_tiles, tile_owns, tiles_with_tissue


def test_tiles_cover_scene_and_cores_partition():
    tiles = plan_tiles(1000, 1700, core_px=400, halo_px=100)
    assert tiles[0].core[:2] == (0, 0)
    assert max(t.core[2] for t in tiles) == 1000 and max(t.core[3] for t in tiles) == 1700
    for t in tiles:
        y0, x0, y1, x1 = t.read
        assert y0 >= 0 and x0 >= 0 and y1 <= 1000 and x1 <= 1700
        assert y0 <= t.core[0] and y1 >= t.core[2]


def test_every_point_is_owned_by_exactly_one_tile():
    tiles = plan_tiles(1000, 1700, core_px=400, halo_px=100)
    rng = np.random.default_rng(0)
    pts = list(rng.integers(0, [1000, 1700], size=(300, 2)))
    pts += [np.array([399, 400]), np.array([400, 399]), np.array([400, 400]),
            np.array([0, 0]), np.array([999, 1699])]
    for y, x in pts:
        assert sum(tile_owns(t, y, x) for t in tiles) == 1


def test_tiles_with_tissue():
    tiles = plan_tiles(2000, 2000, core_px=1000, halo_px=200)
    tissue = np.zeros((100, 100), bool)
    tissue[:50, :50] = True                       # only the top-left core
    gm = GridMap((2000, 2000), (100, 100), (100, 100), (50, 50), "id", (0, 0), 0.347)
    keep = tiles_with_tissue(tiles, tissue, gm)
    assert [(t.iy, t.ix) for t in keep] == [(0, 0)]

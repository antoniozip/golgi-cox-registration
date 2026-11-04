import numpy as np

from neurites.config import NeuriteCfg
from neurites.neurite import segment_neurites

PX = 0.7


def _stack():
    rng = np.random.default_rng(0)
    st = np.clip(200 + rng.normal(0, 4, (3, 100, 100)), 0, 255).astype(np.uint8)
    for z in range(3):
        st[z, 49:52, 10:90] = 60            # 3 px wide dendrite
        st[z, 20:23, 20:23] = 60            # 3 x 3 speck
    return st


def test_line_found_noise_and_speck_not():
    m = segment_neurites(_stack(), PX, NeuriteCfg())
    assert m.shape == (3, 100, 100) and m.dtype == bool
    assert m[:, 50, 20:80].mean() > 0.9                      # the line's centre row
    assert not m[:, 18:25, 18:25].any()                      # speck removed
    far = m.copy()
    far[:, 44:57, :] = False                                 # ignore the line's neighbourhood
    assert far.mean() < 0.02


def test_empty_stack_gives_empty_mask():
    st = np.full((2, 60, 60), 200, np.uint8)
    assert not segment_neurites(st, PX, NeuriteCfg()).any()

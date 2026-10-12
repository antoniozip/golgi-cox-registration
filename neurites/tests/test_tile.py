import numpy as np
from skimage.draw import disk

from neurites.config import NeuritesConfig
from neurites.tile import analyse_stack

PX, ZUM = 0.7, 5.0


def _stack_with_neuron():
    rng = np.random.default_rng(0)
    st = np.clip(200 + rng.normal(0, 3, (8, 200, 200)), 0, 255).astype(np.uint8)
    rr, cc = disk((120, 100), 9, shape=(200, 200))
    for z in (3, 4, 5):
        st[z][rr, cc] = 20
        st[z, 25:120, 99:102] = 40               # dendrite going up (toward the pia at the top)
    return st


def test_analyse_stack_finds_neuron_pointing_to_pia():
    dist_px = np.arange(200, dtype=np.float64)[:, None] * np.ones((1, 200))
    res = analyse_stack(_stack_with_neuron(), PX, ZUM, dist_px, NeuritesConfig())
    assert len(res.somas) == 1
    assert len(res.table) == 1
    row = res.table.iloc[0]
    assert bool(row["has_vector"]) and row["rel_angle_deg"] < 30
    assert abs(row["soma_x_px"] - 100) < 3 and abs(row["soma_y_px"] - 120) < 3
    assert row["centre_offset_um"] < 15
    assert np.isfinite(row["orient_axis_deg"])
    assert row["orient_dev_deg"] < 25 and row["orient_coherence"] > 0.3   # dendrite along the pia axis


def test_empty_stack_gives_empty_result():
    st = np.full((4, 60, 60), 200, np.uint8)
    res = analyse_stack(st, PX, ZUM, np.zeros((60, 60)), NeuritesConfig())
    assert res.somas == [] and len(res.table) == 0 and res.layers == []

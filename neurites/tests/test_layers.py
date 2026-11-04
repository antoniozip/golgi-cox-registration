import numpy as np

from neurites.layers import flatten_layers


def test_overlapping_projections_need_two_layers():
    lab = np.zeros((10, 50, 50), np.int32)
    lab[2, 25, 5:45] = 1                     # neuron 1, plane 2, horizontal
    lab[8, 5:45, 25] = 2                     # neuron 2, plane 8, vertical (crosses in xy)
    layers = flatten_layers(lab)
    assert len(layers) == 2
    for l in layers:
        assert l.dtype == np.int32 and l.shape == (50, 50)
    assert {int(l.max()) for l in layers} == {1, 2}
    assert (layers[0] > 0).sum() + (layers[1] > 0).sum() == 40 + 40


def test_separate_neurons_share_one_layer():
    lab = np.zeros((4, 50, 50), np.int32)
    lab[1, 10, 5:20] = 1
    lab[2, 40, 30:45] = 2
    layers = flatten_layers(lab)
    assert len(layers) == 1 and set(np.unique(layers[0])) == {0, 1, 2}


def test_empty_volume():
    assert flatten_layers(np.zeros((3, 8, 8), np.int32)) == []


def test_composite_first_layer_wins():
    from neurites.layers import composite_layers
    a = np.zeros((6, 6), np.int32); a[1:3, 1:3] = 1
    b = np.zeros((6, 6), np.int32); b[2:5, 2:5] = 2
    c = composite_layers([a, b])
    assert c[1, 1] == 1 and c[2, 2] == 1 and c[4, 4] == 2 and c[0, 0] == 0
    assert composite_layers([]).shape == (0, 0)

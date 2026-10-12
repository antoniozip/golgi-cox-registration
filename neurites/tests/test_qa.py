import numpy as np

from neurites.qa import crop_panels
from neurites.soma import Soma


def test_crop_panels_runs_and_counts_axes():
    stack = np.full((4, 60, 60), 200, np.uint8)
    stack[:, 30, 10:50] = 40
    nm = stack < 100
    somas = [Soma(1, 2, 30.0, 30.0, 5.0, 3)]
    fig = crop_panels(stack, somas, nm, 0.7)
    assert len(fig.axes) == 2
    lab = np.zeros((60, 60), np.int32)
    lab[28:33, 10:50] = 1
    fig2 = crop_panels(stack, somas, nm, 0.7, extra=[("labels", lab)])
    assert len(fig2.axes) == 3

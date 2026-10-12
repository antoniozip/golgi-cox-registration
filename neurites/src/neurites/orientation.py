"""Local arbor orientation of each neuron relative to the pia axis.

The package's mean skeleton vector averages whole, overlapping arbors and comes out
close to random in dense neuropil. Here the principal axis of the neuron's own
skeleton within a radius of the soma (doubled-angle mean, so toward and away from
the pia are the same axis) is compared with the local pia axis. The deviation runs
0-90 deg: 0 = along the pia normal (orthogonal to the cortical surface), 90 =
parallel to the surface."""
from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.feature import structure_tensor
from skimage.morphology import skeletonize

from neurites.soma import Soma

COLUMNS = ["soma_id", "orient_dev_deg", "orient_coherence", "orient_n_px"]
_GRAD_BASE_PX = 10                       # baseline of the central difference for the pia axis
_NAN_ROW = (np.nan, np.nan, 0)


def _pia_phi(dist_px: np.ndarray, cy: int, cx: int) -> float:
    """Angle (atan2(dc, dr), same convention as the ridge angle) toward the pia."""
    h, w = dist_px.shape
    b = _GRAD_BASE_PX
    gr = dist_px[min(h - 1, cy + b), cx] - dist_px[max(0, cy - b), cx]
    gc = dist_px[cy, min(w - 1, cx + b)] - dist_px[cy, max(0, cx - b)]
    return float(np.arctan2(-gc, -gr))


def _ridge_phi(mask: np.ndarray) -> np.ndarray:
    """Ridge direction angle atan2(dc, dr) per pixel (perpendicular to the gradient)."""
    arr, arc, acc = structure_tensor(mask.astype(float), sigma=2, order="rc")
    return 0.5 * np.arctan2(2 * arc, arr - acc) + np.pi / 2


def _one(layers: list[np.ndarray], soma: Soma, dist_px: np.ndarray, radius_px: int,
         min_skel_px: int) -> tuple[float, float, int]:
    cy, cx = int(round(soma.y)), int(round(soma.x))
    r0, c0 = max(0, cy - radius_px), max(0, cx - radius_px)
    r1, c1 = cy + radius_px + 1, cx + radius_px + 1
    for lay in layers:
        win = lay[r0:r1, c0:c1] == soma.label
        if win.any():
            break
    else:
        return _NAN_ROW
    ys, xs = np.nonzero(skeletonize(win))
    inside = (ys + r0 - cy) ** 2 + (xs + c0 - cx) ** 2 <= radius_px ** 2
    ys, xs = ys[inside], xs[inside]
    if len(ys) < min_skel_px:
        return _NAN_ROW
    phi = _ridge_phi(win)[ys, xs]
    cm, sm = np.cos(2 * phi).mean(), np.sin(2 * phi).mean()
    mean = 0.5 * np.arctan2(sm, cm)
    dev = np.abs((mean - _pia_phi(dist_px, cy, cx) + np.pi / 2) % np.pi - np.pi / 2)
    return float(np.degrees(dev)), float(np.hypot(cm, sm)), int(len(ys))


def neuron_orientation(layers: list[np.ndarray], somas: list[Soma], dist_px: np.ndarray,
                       px_um: float, radius_um: float, min_skel_px: int) -> pd.DataFrame:
    """One row per soma: axial deviation (deg) of its local skeleton orientation from
    the pia axis, the orientation coherence (0 = isotropic, 1 = one direction) and
    the number of skeleton pixels used. NaN where the arbor is too small."""
    radius_px = max(1, int(round(radius_um / px_um)))
    rows = []
    for soma in somas:
        dev, coh, n = _one(layers, soma, dist_px, radius_px, min_skel_px)
        rows.append({"soma_id": soma.label, "orient_dev_deg": dev,
                     "orient_coherence": coh, "orient_n_px": n})
    return pd.DataFrame(rows, columns=COLUMNS)

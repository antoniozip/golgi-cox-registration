import numpy as np
import pytest
from numpy.polynomial import Polynomial

from neurites.pia import (
    _axis_columns,
    interhemispheric_midline,
    pia_distance_um,
    pial_surface,
    pial_surface_with_mode,
)


def _case():
    tissue = np.zeros((200, 200), bool)
    tissue[20:180, 50:180] = True            # hemisection: cut edge at col 50
    labels = np.zeros((200, 200), np.uint16)
    labels[20:180, 0:180] = 1                # atlas spans both hemispheres
    return tissue, labels


def test_cut_edge_is_not_pia():
    tissue, labels = _case()
    d = pia_distance_um(tissue, labels, 10.0, 100.0)
    assert d.dtype == np.float32
    assert d[22, 100] <= 30.0                 # next to the dorsal surface
    assert d[100, 52] > 600.0                 # next to the cut edge: pia is ~70 px away (corner within tol)


def test_pia_pixels_lie_on_the_outer_surface():
    tissue, labels = _case()
    pia = pial_surface(tissue, labels, 10.0, 100.0)
    assert pia[20, 100] and pia[179, 100] and pia[100, 179]
    assert not pia[100, 50]


def test_no_pia_raises():
    tissue, _ = _case()
    with pytest.raises(ValueError, match="no pial surface"):
        pial_surface(tissue, np.zeros((200, 200), np.uint16), 10.0, 100.0)


def _brain():
    """Both hemispheres: cortex (label 405) under an open fissure, white matter below."""
    labels = np.zeros((220, 200), np.uint16)
    labels[20:120, 40:160] = 405
    labels[120:200, 20:180] = 67
    tissue = labels > 0
    tissue[20:50, 99:101] = False            # open fissure, midline between cols 99 and 100
    return tissue, labels


def test_midline_follows_the_mirror_axis_of_the_atlas_labels():
    tissue, labels = _brain()
    mid = interhemispheric_midline(tissue, labels, 10.0, half_um=100.0, search_um=600.0,
                                   max_gap_um=100.0)
    rows, cols = np.nonzero(mid)
    assert rows.min() <= 30 and 110 <= rows.max() < 125     # apex to the end of the cortex
    assert np.all(np.abs(cols - 99.5) <= 1.5)


def test_midline_stops_where_the_cortex_ends():
    tissue, labels = _brain()
    mid = interhemispheric_midline(tissue, labels, 10.0, half_um=100.0, search_um=600.0,
                                   max_gap_um=100.0)
    assert not mid[130:].any()


def test_medial_wall_is_pia_with_the_interhemispheric_surface():
    tissue, labels = _brain()
    outer = pia_distance_um(tissue, labels, 10.0, 100.0, interhemispheric=False)
    both = pia_distance_um(tissue, labels, 10.0, 100.0, interhemispheric=True)
    assert outer[100, 95] > 500.0             # deep medial wall: far from the dorsal pia
    assert both[100, 95] <= 80.0              # but a few pixels from the fissure
    assert both[22, 60] == pytest.approx(outer[22, 60], abs=5.0)   # dorsal surface unchanged


def test_no_midline_falls_back_to_the_outer_pia():
    tissue, labels = _brain()
    labels = np.where(labels == 405, 66, labels).astype(np.uint16)   # no cortical label
    mid = interhemispheric_midline(tissue, labels, 10.0, half_um=100.0, search_um=600.0,
                                   max_gap_um=100.0)
    assert not mid.any()


def test_pia_mode_says_whether_the_midline_was_used():
    tissue, labels = _brain()
    _, mode = pial_surface_with_mode(tissue, labels, 10.0, 100.0)
    assert mode == "interhemispheric"
    _, mode = pial_surface_with_mode(tissue, labels, 10.0, 100.0, interhemispheric=False)
    assert mode == "outer"
    no_cortex = np.where(labels == 405, 66, labels).astype(np.uint16)
    pia, mode = pial_surface_with_mode(tissue, no_cortex, 10.0, 100.0)
    assert mode == "outer"
    assert np.array_equal(pia, pial_surface(tissue, no_cortex, 10.0, 100.0, interhemispheric=False))


def _curved_brain(amp=24.0, rows=(20, 120), crop_left=0, medial=30, lateral=70, stripe=False):
    """Mirror-symmetric labels about a curved axis (half sine, `amp` px): medial parcel 411
    around the axis, lateral parcel 406 outside it, white matter below; open dorsal fissure."""
    labels = np.zeros((220, 240), np.uint16)
    r0, r1 = rows
    axis = 119.5 + amp * np.sin(np.pi * (np.arange(220) - r0) / (r1 - r0))
    cols = np.arange(240)
    for r in range(r0, r1):
        dist = np.abs(cols - axis[r])
        labels[r, dist <= lateral] = 406
        labels[r, dist <= medial] = 411
        if stripe:                      # a one-column asymmetry right beside the axis
            labels[r, int(round(axis[r])) + 3] = 406
    labels[r1:r1 + 80, 40:200] = 67
    tissue = labels > 0
    for r in range(r0, r0 + 30):
        tissue[r, int(np.floor(axis[r])):int(np.ceil(axis[r])) + 1] = False
    labels[:, :crop_left] = 0
    tissue[:, :crop_left] = False
    return tissue, labels, axis


_MID = dict(half_um=100.0, search_um=600.0, max_gap_um=100.0, wide_um=500.0)


def test_midline_follows_a_curved_axis():
    tissue, labels, axis = _curved_brain()
    mid = interhemispheric_midline(tissue, labels, 10.0, **_MID)
    rows, cols = np.nonzero(mid)
    assert rows.min() <= 30 and rows.max() >= 110
    assert np.all(np.abs(cols - axis[rows]) <= 2.0)        # a straight line is > 8 px off here


def test_midline_needs_the_labels_to_mirror_over_the_wide_window():
    tissue, labels, _ = _curved_brain(amp=0.0, crop_left=90)   # cropped: not symmetric about any axis
    assert not interhemispheric_midline(tissue, labels, 10.0, **_MID).any()


def test_one_sided_tears_are_not_medial_pia():
    tissue, labels = _brain()
    tissue[60:70, 80:90] = False              # a tear in the left cortex, no mirror image
    pia = pial_surface(tissue, labels, 10.0, 100.0)
    assert not pia[65, 90]                    # the tear edge (10 px from the midline) is not pia
    assert pia[30, 98] and pia[30, 101]       # the fissure walls (mirrored pair) still are


def test_midline_prefers_the_axis_the_labels_mirror_about_over_the_longest_run():
    # a wide lateral parcel makes a longer symmetric run than the narrow medial one, but only
    # the true axis mirrors the whole brain
    tissue, labels, axis = _curved_brain(amp=0.0, medial=15, lateral=90)
    mid = interhemispheric_midline(tissue, labels, 10.0, **{**_MID, "wide_um": 800.0})
    rows, cols = np.nonzero(mid)
    assert len(rows) and np.all(np.abs(cols - axis[rows]) <= 2.0)


def test_midline_survives_a_small_asymmetry_beside_the_axis():
    # the registered labels are never perfectly symmetric: no narrow window about the axis is
    # a perfect mirror, but the whole brain still mirrors about it
    tissue, labels, axis = _curved_brain(amp=10.0, stripe=True)
    mid = interhemispheric_midline(tissue, labels, 10.0, **_MID)
    rows, cols = np.nonzero(mid)
    assert len(rows) >= 80 and np.all(np.abs(cols - axis[rows]) <= 2.0)


def test_the_axis_continues_straight_down_beyond_the_fitted_rows():
    # a steep end tangent must not throw the axis sideways where there is no data
    steep = Polynomial.fit(np.arange(50.0, 100.0), 100 + 0.04 * (np.arange(50.0, 100.0) - 50) ** 2, 2)
    xs = _axis_columns(steep, 50, 99, np.arange(0, 200), 300)
    assert np.all(xs[:50] == xs[50]) and np.all(xs[99:] == xs[99])

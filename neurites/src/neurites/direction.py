"""Per-neuron arbor direction with directionality-quantification.

The package finds each region's centre (largest inscribed circle = soma), the
mean direction of its skeleton from that centre (a coherence-weighted vector)
and, given a distance-to-target map, the unsigned angle (0-180 deg) between that
vector and the direction toward the target (gradient of the distance map)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from directionality_quantification.process import analyze_segments
from skimage.measure import regionprops

COLUMNS = ["soma_id", "layer", "area_px", "centre_x_px", "centre_y_px", "has_vector",
           "length_px", "length_um", "abs_angle_deg", "rel_angle_deg", "depth_um"]


def neuron_vectors(layers: list[np.ndarray], dist_px: np.ndarray, px_um: float,
                   min_area_px: int) -> pd.DataFrame:
    """One row per neuron over all label layers. dist_px: distance to the pia in
    pixels of the layers' grid. Regions are built with regionprops directly (the
    package CLI would re-label a single-label image by connected components)."""
    frames = []
    for li, layer in enumerate(layers):
        regions = [r for r in regionprops(layer, intensity_image=(layer > 0))
                   if r.area >= min_area_px]
        if not regions:
            continue
        df = analyze_segments(regions, dist_px, px_um, raw_image=None,
                              extract_thumbnails=False)
        df["layer"] = li
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    raw = pd.concat(frames, ignore_index=True)
    out = pd.DataFrame({
        "soma_id": raw["Label"].astype(int),
        "layer": raw["layer"].astype(int),
        "area_px": raw["Area in px²"],
        "centre_x_px": raw["XC"],
        "centre_y_px": raw["YC"],
        "has_vector": raw["Length cell vector"] > 0,
        "length_px": raw["Length cell vector"],
        "length_um": raw["Length cell vector (um)"],
        "abs_angle_deg": raw["Absolute angle"],
        "rel_angle_deg": raw["Relative angle"],
        "depth_um": raw["Distance to target (um)"],
    })
    no_vec = ~out["has_vector"]
    out.loc[no_vec, ["length_px", "length_um", "abs_angle_deg", "rel_angle_deg"]] = np.nan
    return out[COLUMNS]

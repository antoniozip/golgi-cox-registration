"""Methods figure M3: neuron segmentation on the full-resolution scan, one crop of SSp-hl layer 5.

Reads a ~350 um crop of the example section from the CZI (all 20 focal planes, 0.694 um/px, as the
pipeline does), runs the pipeline's own soma detection, neurite segmentation and geodesic 3D
assignment, and shows (a) one focal plane, (b) the minimum projection over the planes, (c) detected
somata and neurite mask, (d) the neurons after assignment. The crop and every intermediate are cached
in /tmp/methods_fig_cache/crop.npz for figure M4 (script 34).
Run from neurites/:  uv run python ../analysis-output/regions/33_methods_fig_segmentation.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from aicspylibczi import CziFile
from scipy import ndimage

import methods_fig_common as C
from neurites.assign import assign_neurites
from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import read_gray_stack, scene_ref
from neurites.inputs import load_section_inputs
from neurites.neurite import segment_neurites
from neurites.soma import detect_somata
from neurites.tile import _dist_for_tile
from neurites.tiling import Tile

SIZE = 1000                                 # scene pixels (0.347 um) -> 347 um, 500 px at scale 0.5


def pick_crop(cfg) -> tuple[int, int]:
    """Centre on the densest patch of oriented SSp-hl neurons at 1.0-1.5 mm depth, left hemisphere."""
    d = pd.read_csv(REPO_ROOT / cfg.io.out_dir / f"{C.EXAMPLE}_neurons.csv")
    d = d[(d.parcel_id == 423) & d.depth_um.between(1000, 1500) & d.orient_dev_deg.notna()]
    d = d[d.scene_x < d.scene_x.median()] if d.scene_x.max() - d.scene_x.min() > 20000 else d
    yx = d[["scene_y", "scene_x"]].to_numpy()
    r = 150 / 0.347
    counts = [(np.hypot(*(yx - p).T) < r).sum() for p in yx]
    cy, cx = yx[int(np.argmax(counts))]
    return int(cy - SIZE / 2), int(cx - SIZE / 2)


def compute(cfg) -> dict:
    rec = json.load(open(REPO_ROOT / cfg.io.out_dir / "scene_map.json"))[C.EXAMPLE]
    czi = CziFile(rec["czi"])
    ref = scene_ref(czi, Path(rec["czi"]), rec["scene"])
    inp = load_section_inputs(C.EXAMPLE, cfg, rec, ref.um_per_px)
    y0, x0 = pick_crop(cfg)
    sc = cfg.io.scale
    stack = read_gray_stack(czi, ref, y0, x0, SIZE, SIZE, sc, cfg.io.z_workers)
    px = ref.um_per_px / sc
    tile = Tile(0, 0, (y0, x0, y0 + SIZE, x0 + SIZE), (y0, x0, y0 + SIZE, x0 + SIZE))
    dist = _dist_for_tile(inp, tile, stack.shape[1:], sc, px)
    somas, soma_labels = detect_somata(stack, px, cfg.soma)
    neur = segment_neurites(stack, px, cfg.neurite)
    layers = assign_neurites(neur, soma_labels, px, ref.z_um, cfg.assign)
    soma_tab = np.array([(s.label, s.z, s.y, s.x, s.radius_um, s.n_planes) for s in somas], float)
    out = dict(stack=stack, soma_tab=soma_tab, soma_proj=soma_labels.max(axis=0), neur_proj=neur.any(axis=0),
               neur_planes=neur.sum(axis=(1, 2)), layers=np.stack(layers), dist=dist.astype(np.float32),
               px=px, z_um=ref.z_um, y0=y0, x0=x0)
    np.savez_compressed(C.SCRATCH / "crop.npz", **out)
    print(f"crop at scene ({y0}, {x0}), {stack.shape}, {len(somas)} somata, {len(layers)} label layers")
    return out


def neuron_rgb(layers: np.ndarray, seed: int = 3) -> np.ndarray:
    """Composite of the label layers, each neuron one random saturated colour, white background."""
    rng = np.random.default_rng(seed)
    nmax = int(layers.max()) + 1
    hues = rng.uniform(0, 1, nmax)
    lut = plt.matplotlib.colors.hsv_to_rgb(np.stack([hues, np.full(nmax, 0.85), np.full(nmax, 0.8)], 1))
    rgb = np.ones(layers.shape[1:] + (3,), np.float32)
    for lay in layers[::-1]:                          # first layer on top
        m = lay > 0
        rgb[m] = lut[lay[m]]
    return rgb


def main() -> None:
    C.setup()
    cfg = load_config()
    cache = C.SCRATCH / "crop.npz"
    D = dict(np.load(cache)) if cache.exists() else compute(cfg)
    stack, px = D["stack"], float(D["px"])
    sharp = [ndimage.laplace(p.astype(np.float32)).var() for p in stack]
    zf = int(np.argmax(sharp))
    proj = stack.min(axis=0)
    fig, axs = plt.subplots(1, 4, figsize=(C.FULL_W, 2.25), gridspec_kw={"wspace": 0.05})
    axs[0].imshow(C.stretch(stack[zf]), cmap="gray")
    axs[0].set_title(f"One focal plane ({zf + 1}/{len(stack)})", loc="center")
    axs[1].imshow(C.stretch(proj), cmap="gray")
    axs[1].set_title(f"{len(stack)}-plane projection", loc="center")
    base = 0.55 + 0.45 * C.stretch(proj)
    rgb = np.dstack([base] * 3)
    rgb[D["neur_proj"]] = [0.15, 0.15, 0.15]
    rgb[D["soma_proj"] > 0] = plt.matplotlib.colors.to_rgb("#eda100")
    axs[2].imshow(rgb)
    axs[2].set_title("Somata + neurite mask", loc="center")
    axs[3].imshow(neuron_rgb(D["layers"]))
    for row in D["soma_tab"]:
        axs[3].plot(row[3], row[2], "o", ms=2.2, mfc="black", mec="white", mew=0.4)
    axs[3].set_title("Assigned neurons", loc="center")
    for ax, k in zip(axs, "abcd", strict=True):
        C.image_axis(ax)
        C.panel(ax, k, inside=True)
    C.scale_bar(axs[0], 100 / px, "100 µm", color="black")
    C.save(fig, "m3_segmentation")
    n = len(D["soma_tab"])
    print(f"focal plane {zf}, {n} somata, neurite pixels per plane {D['neur_planes'].min()}-{D['neur_planes'].max()}")


if __name__ == "__main__":
    main()

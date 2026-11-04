"""Render soma/neurite segmentation crops of one section for visual review.

  uv run python scripts/qa_crops.py --section 3_MIA_vetrino3_s000 --top-parcels 5
  uv run python scripts/qa_crops.py --section NAME --at-tiff 700 900 --size-um 400
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import logging
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tifffile
from aicspylibczi import CziFile

from neurites.assign import assign_neurites
from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import read_gray_stack, scene_ref
from neurites.neurite import segment_neurites
from neurites.qa import crop_panels, default_focus_z, load_gridmap, parcel_points
from neurites.soma import detect_somata

logger = logging.getLogger("qa_crops")


def top_parcel_points(name: str, n: int) -> list[tuple[str, float, float]]:
    """(label, work row, work col) of the n largest non-minor parcels, each at
    the parcel pixel nearest to its centroid."""
    labels = tifffile.imread(REPO_ROOT / "v4" / "parcels" / f"{name}_labels.tif")
    with open(REPO_ROOT / "v4" / "parcels" / f"{name}_parcels.csv") as fh:
        ids = [int(r["label_id"]) for r in csv.DictReader(fh) if r["minor"] != "True"]
    return [(str(i), y, x) for i, y, x in parcel_points(labels, ids, n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", required=True)
    ap.add_argument("--top-parcels", type=int, default=0)
    ap.add_argument("--at-tiff", type=float, nargs=2, metavar=("ROW", "COL"))
    ap.add_argument("--focus-z", type=int, default=None)
    ap.add_argument("--size-um", type=float, default=400.0)
    args = ap.parse_args()
    if not args.at_tiff and not args.top_parcels:
        ap.error("give --at-tiff and/or --top-parcels")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    gm = load_gridmap(args.section, cfg)
    with open(REPO_ROOT / cfg.io.out_dir / "scene_map.json") as fh:
        rec = json.load(fh)[args.section]
    rec_czi, scene = Path(rec["czi"]), rec["scene"]
    czi = CziFile(rec_czi)
    ref = scene_ref(czi, rec_czi, scene)
    points: list[tuple[str, float, float]] = []
    if args.at_tiff:
        points.append(("at", args.at_tiff[0], args.at_tiff[1]))
    if args.top_parcels:
        for lab, wy, wx in top_parcel_points(args.section, args.top_parcels):
            ty, tx = gm.work_to_tiff(wy, wx)
            points.append((f"parcel{lab}", float(ty), float(tx)))
    out_dir = REPO_ROOT / cfg.io.out_dir / "qa_crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    size = int(args.size_um / ref.um_per_px)
    ch, cw = min(size, ref.h), min(size, ref.w)
    for tag, ty, tx in points:
        t0 = time.perf_counter()
        sy, sx = gm.tiff_to_scene(ty, tx)
        y0 = int(max(0, min(sy - ch // 2, ref.h - ch)))
        x0 = int(max(0, min(sx - cw // 2, ref.w - cw)))
        stack = read_gray_stack(czi, ref, y0, x0, ch, cw, cfg.io.scale, cfg.io.z_workers)
        t1 = time.perf_counter()
        px_um = ref.um_per_px / cfg.io.scale
        somas, soma_labels = detect_somata(stack, px_um, cfg.soma)
        t2 = time.perf_counter()
        nm = segment_neurites(stack, px_um, cfg.neurite)
        t3 = time.perf_counter()
        extra, n_layers, assign_s = [], {}, {}
        for method in ("geodesic", "flat"):
            ta = time.perf_counter()
            acfg = dataclasses.replace(cfg.assign, method=method)
            layers = assign_neurites(nm, soma_labels, px_um, ref.z_um, acfg)
            assign_s[method] = time.perf_counter() - ta
            n_layers[method] = len(layers)
            comp = np.zeros(stack.shape[1:], np.int32)
            for lay in layers:                       # later layers fill the gaps
                comp = np.where(comp == 0, lay, comp)
            extra.append((f"{method}: {len(layers)} layer(s)", comp))
        fig = crop_panels(stack, somas, nm, px_um, extra=extra, focus_z=args.focus_z)
        out = out_dir / f"{args.section}_{tag}.png"
        fig.savefig(out, dpi=110)
        plt.close(fig)
        fz = default_focus_z(somas, stack.shape[0]) if args.focus_z is None else args.focus_z
        logger.info("%s: %d somata, neurite fraction %.3f (3D), focal z=%d plane %.3f -> %s "
                    "layers geodesic=%d flat=%d "
                    "[read %.1fs, soma %.1fs, neurite %.1fs, assign geodesic %.1fs flat %.1fs, total %.1fs]",
                    tag, len(somas), nm.mean(), fz, nm[fz].mean(), out.name,
                    n_layers["geodesic"], n_layers["flat"], t1 - t0, t2 - t1, t3 - t2,
                    assign_s["geodesic"], assign_s["flat"], time.perf_counter() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

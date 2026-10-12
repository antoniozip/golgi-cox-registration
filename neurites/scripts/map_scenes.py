"""Match every CZI scene to its registered section (scene <-> TIFF, dihedral op,
shift) and write v4/neurites/scene_map.json. Resumable per slide; slides run in
parallel processes. A one-time cost of ~25 min per slide (one plane decoded)."""
from __future__ import annotations

import argparse
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from aicspylibczi import CziFile
from scipy.optimize import linear_sum_assignment

from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import SceneRef, find_slide_czi, scene_ref
from neurites.grid import fit_scene_to_tiff
from neurites.sections import list_sections

logger = logging.getLogger("map_scenes")


def read_thumb(czi: CziFile, ref: SceneRef, out_w: int) -> np.ndarray:
    """Gray thumbnail (middle z plane) of one scene, `out_w` pixels wide."""
    a = czi.read_mosaic(region=(ref.x0, ref.y0, ref.w, ref.h),
                        scale_factor=out_w / ref.w, C=0, Z=ref.n_z // 2)
    return np.asarray(a).reshape(a.shape[-3:])[..., :3].mean(-1).astype(np.float32)


def map_slide(series: str, names: list[str], tiffs: dict[str, str]) -> dict:
    """Optimal scene -> section assignment for one slide."""
    cfg = load_config()
    path = find_slide_czi(Path(cfg.io.groups_dir), series)
    czi = CziFile(path)
    n_scenes = len(czi.get_dims_shape())
    refs = [scene_ref(czi, path, s) for s in range(n_scenes)]
    thumbs = [read_thumb(czi, r, cfg.io.thumb_width) for r in refs]
    tiff_imgs = {n: tifffile.imread(tiffs[n]).astype(np.float32) for n in names}
    fits = {(s, n): fit_scene_to_tiff(thumbs[s], tiff_imgs[n])
            for s in range(n_scenes) for n in names}
    cost = np.array([[-fits[(s, n)].ncc for n in names] for s in range(n_scenes)])
    rows, cols = linear_sum_assignment(cost)
    out = {}
    for s, c in zip(rows, cols):
        n, f = names[c], fits[(s, names[c])]
        out[n] = {"scene": int(s), "op": f.op, "shift_yx": list(f.shift_yx),
                  "ncc": f.ncc, "scene_hw": [refs[s].h, refs[s].w],
                  "thumb_hw": list(thumbs[s].shape), "tiff_hw": list(tiff_imgs[n].shape),
                  "czi": str(path)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    out_path = REPO_ROOT / cfg.io.out_dir / "scene_map.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: dict = {}
    if out_path.exists():
        with open(out_path) as f:
            done = json.load(f)
    by_series: dict[str, list] = {}
    for s in list_sections():
        by_series.setdefault(s.series, []).append(s)
    todo = {k: v for k, v in by_series.items() if not all(s.name in done for s in v)}
    logger.info("%d slides to map (%d done)", len(todo), len(by_series) - len(todo))
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(map_slide, ser, [s.name for s in secs],
                          {s.name: str(s.tiff_path) for s in secs}): ser
                for ser, secs in todo.items()}
        for fut, ser in futs.items():
            try:
                done.update(fut.result())
            except Exception:                    # noqa: BLE001 - report and go on
                logger.exception("slide %s failed", ser)
                continue
            tmp = out_path.with_suffix(".tmp")
            with open(tmp, "w") as f:
                json.dump(done, f, indent=1)
            os.replace(tmp, out_path)
            logger.info("mapped %s", ser)
    low = {n: r["ncc"] for n, r in done.items() if r["ncc"] < cfg.io.ncc_min}
    logger.info("%d sections mapped; %d below ncc_min: %s", len(done), len(low), low)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Match every CZI scene to its registered section (scene <-> TIFF, dihedral op,
shift) and write v4/neurites/scene_map.json. Resumable per slide; slides run in
parallel processes. A one-time cost of ~25 min per slide (one plane decoded)."""
from __future__ import annotations

import argparse
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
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


def _load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def _dump_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def read_thumb(czi: CziFile, ref: SceneRef, out_w: int) -> np.ndarray:
    """Gray thumbnail (middle z plane) of one scene, `out_w` pixels wide."""
    a = czi.read_mosaic(region=(ref.x0, ref.y0, ref.w, ref.h),
                        scale_factor=out_w / ref.w, C=0, Z=ref.n_z // 2)
    return np.asarray(a).reshape(a.shape[-3:])[..., :3].mean(-1).astype(np.float32)


def match_scenes(cost: np.ndarray, names: list[str]
                 ) -> tuple[list[tuple[int, int]], list[str], list[int]]:
    """Optimal scene -> section assignment on a (n_scenes, n_sections) cost matrix.

    Returns (assigned (scene, section_col) pairs, names of sections left without
    a scene, indices of scenes left without a section). A rectangular matrix
    leaves |n_scenes - n_sections| entries unassigned; they are reported, not
    dropped silently."""
    rows, cols = linear_sum_assignment(cost)
    pairs = [(int(r), int(c)) for r, c in zip(rows, cols)]
    used_cols = {c for _, c in pairs}
    used_rows = {r for r, _ in pairs}
    missing = [n for c, n in enumerate(names) if c not in used_cols]
    spare = [r for r in range(cost.shape[0]) if r not in used_rows]
    return pairs, missing, spare


def slide_pending(names: list[str], done: dict, missing: dict) -> bool:
    """A slide needs (re)mapping unless every section has a record or was already
    reported as unmatched."""
    return not all(n in done or n in missing for n in names)


def map_slide(series: str, names: list[str], tiffs: dict[str, str]) -> dict:
    """Optimal scene -> section assignment for one slide.

    Returns {"records": {name: record}, "missing": [names without a scene]}."""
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
    if n_scenes != len(names):
        logger.warning("slide %s: %d scenes but %d sections", series, n_scenes, len(names))
    pairs, missing, spare = match_scenes(cost, names)
    for n in missing:
        logger.warning("slide %s: section %s has no scene", series, n)
    for s in spare:
        logger.warning("slide %s: scene %d has no section", series, s)
    out = {}
    for s, c in pairs:
        n, f = names[c], fits[(s, names[c])]
        out[n] = {"scene": int(s), "op": f.op, "shift_yx": list(f.shift_yx),
                  "ncc": f.ncc, "scene_hw": [refs[s].h, refs[s].w],
                  "thumb_hw": list(thumbs[s].shape), "tiff_hw": list(tiff_imgs[n].shape),
                  "czi": str(path)}
    return {"records": out, "missing": missing}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    out_path = REPO_ROOT / cfg.io.out_dir / "scene_map.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    miss_path = out_path.with_name("scene_map_missing.json")
    done = _load_json(out_path)
    missing = _load_json(miss_path)                 # {section name: series}
    by_series: dict[str, list] = {}
    for s in list_sections():
        by_series.setdefault(s.series, []).append(s)
    expected = [s.name for secs in by_series.values() for s in secs]
    todo = {k: v for k, v in by_series.items()
            if slide_pending([s.name for s in v], done, missing)}
    logger.info("%d slides to map (%d done)", len(todo), len(by_series) - len(todo))
    failed: list[str] = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = {ex.submit(map_slide, ser, [s.name for s in secs],
                          {s.name: str(s.tiff_path) for s in secs}): ser
                for ser, secs in todo.items()}
        for fut in as_completed(futs):
            ser = futs[fut]
            try:
                res = fut.result()
            except Exception:                    # noqa: BLE001 - report and go on
                logger.exception("slide %s failed", ser)
                failed.append(ser)
                continue
            done.update(res["records"])
            missing.update({n: ser for n in res["missing"]})
            _dump_json(out_path, done)
            _dump_json(miss_path, missing)
            logger.info("mapped %s", ser)
    absent = [n for n in expected if n not in done]
    low = {n: r["ncc"] for n, r in done.items() if r["ncc"] < cfg.io.ncc_min}
    logger.info("%d of %d sections mapped; %d absent: %s; %d below ncc_min: %s",
                len(done), len(expected), len(absent), absent, len(low), low)
    if failed:
        logger.error("%d slides failed: %s", len(failed), failed)
    return 1 if (failed or absent) else 0


if __name__ == "__main__":
    raise SystemExit(main())

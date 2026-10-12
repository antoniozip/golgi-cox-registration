"""Time CZI region reads: seconds per tile (all z planes, core + halo) and per z
plane, for 1 and N reader threads. Every read uses a different, non-overlapping
region so no read benefits from the OS page cache warmed by an earlier one; a
second 1-worker read at a third region checks the cold-read reproducibility.
Writes v4/neurites/bench_czi.json."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from aicspylibczi import CziFile

from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import find_slide_czi, read_gray_stack, scene_ref

logger = logging.getLogger("bench_czi")


def pick_regions(h: int, w: int, side: int, n: int) -> list[tuple[int, int]]:
    """Up to n non-overlapping (y0, x0) origins of side x side regions in an
    h x w scene: cells of a centred grid, nearest to the scene centre first."""
    rows, cols = h // side, w // side
    if rows < 1 or cols < 1:
        return []
    oy, ox = (h - rows * side) // 2, (w - cols * side) // 2
    cells = [(oy + r * side, ox + c * side) for r in range(rows) for c in range(cols)]
    cy, cx = (h - side) / 2, (w - side) / 2
    cells.sort(key=lambda p: (p[0] - cy) ** 2 + (p[1] - cx) ** 2)
    return cells[:n]


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    path = find_slide_czi(Path(cfg.io.groups_dir), "3_MIA_vetrino3")
    czi = CziFile(path)
    ref = scene_ref(czi, path, 0)
    side = int((cfg.tile.core_um + 2 * cfg.tile.halo_um) / ref.um_per_px)
    origins = pick_regions(ref.h, ref.w, side, 3)
    if len(origins) < 2:
        raise RuntimeError(f"scene {ref.h}x{ref.w} too small for two {side}px regions")
    # (label, workers, origin): the 3rd read is a second cold 1-worker read
    plan = [("1_workers", 1, origins[0]), ("4_workers", 4, origins[1])]
    if len(origins) > 2:
        plan.append(("1_workers_cold2", 1, origins[2]))
    res: dict = {"region_px": side, "scale": cfg.io.scale, "region_origins_yx": {}}
    for label, workers, (y0, x0) in plan:
        t = time.perf_counter()
        st = read_gray_stack(czi, ref, y0, x0, side, side, cfg.io.scale, workers)
        dt = time.perf_counter() - t
        res[f"s_per_tile_{label}"] = round(dt, 1)
        res[f"s_per_plane_{label}"] = round(dt / st.shape[0], 2)
        res["region_origins_yx"][label] = [y0, x0]
        res["stack_shape"] = list(st.shape)
        logger.info("%s at (%d, %d): %.1f s per tile, %.2f s per plane",
                    label, y0, x0, dt, dt / st.shape[0])
    out = REPO_ROOT / cfg.io.out_dir / "bench_czi.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

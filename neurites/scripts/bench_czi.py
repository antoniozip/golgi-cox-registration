"""Time CZI region reads: seconds per z plane and per full tile (20 planes, core
+ halo) for 1 and N reader threads. Writes v4/neurites/bench_czi.json."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from aicspylibczi import CziFile

from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import find_slide_czi, read_gray_stack, scene_ref

logger = logging.getLogger("bench_czi")


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    path = find_slide_czi(Path(cfg.io.groups_dir), "3_MIA_vetrino3")
    czi = CziFile(path)
    ref = scene_ref(czi, path, 0)
    side = int((cfg.tile.core_um + 2 * cfg.tile.halo_um) / ref.um_per_px)
    y0, x0 = ref.h // 2 - side // 2, ref.w // 2 - side // 2
    res: dict = {"region_px": side, "scale": cfg.io.scale}
    for workers in (1, 4):
        t = time.time()
        st = read_gray_stack(czi, ref, y0, x0, side, side, cfg.io.scale, workers)
        res[f"s_per_tile_{workers}_workers"] = round(time.time() - t, 1)
        res["stack_shape"] = list(st.shape)
        logger.info("workers %d: %.1f s per tile", workers,
                    res[f"s_per_tile_{workers}_workers"])
    out = REPO_ROOT / cfg.io.out_dir / "bench_czi.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

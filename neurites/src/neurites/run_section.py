"""Run one section: tiles -> neuron rows -> manifest -> <name>_neurons.csv."""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from aicspylibczi import CziFile

from neurites.config import REPO_ROOT, NeuritesConfig, config_fingerprint, load_config
from neurites.czi_io import scene_ref
from neurites.inputs import SectionInputs, load_section_inputs
from neurites.sections import Section, list_sections
from neurites.tile import NEURON_COLUMNS, process_tile
from neurites.tiling import plan_tiles, tiles_with_tissue

logger = logging.getLogger(__name__)


def _atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".tmp")
    json.dump(obj, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


def scene_match_flags(rec: dict, match_min: float) -> list[str]:
    return [f"low scene match iou={rec['iou']:.2f}"] if rec["iou"] < match_min else []


def _made_with_other_config(manifest_path: Path, fingerprint: str) -> bool:
    """True when an earlier manifest names a different config (no name = legacy, kept)."""
    if not manifest_path.exists():
        return False
    return json.load(open(manifest_path)).get("config", fingerprint) != fingerprint


def run_section(section: Section, cfg: NeuritesConfig, *, tiles_filter=None,
                force: bool = False, save_qa: bool = True) -> dict:
    out = REPO_ROOT / cfg.io.out_dir / section.name
    tiles_dir = out / "tiles"
    tiles_dir.mkdir(parents=True, exist_ok=True)
    fingerprint = config_fingerprint(cfg)
    if _made_with_other_config(out / "manifest.json", fingerprint):
        logger.warning("%s: earlier tiles were made with other settings; redoing them", section.name)
        force = True
    manifest: dict = {"section": section.name, "status": "failed", "failed_tiles": [],
                      "n_tiles": 0, "n_neurons": 0, "flags": [], "config": fingerprint}
    t_start = time.time()
    try:
        recs = json.load(open(REPO_ROOT / cfg.io.out_dir / "scene_map.json"))
        rec = recs[section.name]
        manifest["flags"] += scene_match_flags(rec, cfg.io.match_min)
        czi = CziFile(rec["czi"])
        ref = scene_ref(czi, Path(rec["czi"]), rec["scene"])
        inputs = load_section_inputs(section.name, cfg, rec, ref.um_per_px)
        manifest["pia_mode"] = inputs.pia_mode
        if cfg.pia.interhemispheric and inputs.pia_mode == "outer":
            manifest["flags"].append("no interhemispheric axis found: outer pia only")
        core_px = int(cfg.tile.core_um / ref.um_per_px)
        halo_px = int(cfg.tile.halo_um / ref.um_per_px)
        tiles = tiles_with_tissue(plan_tiles(ref.h, ref.w, core_px, halo_px),
                                  inputs.tissue_tiff, inputs.gridmap)
        if tiles_filter:
            tiles = [t for t in tiles if (t.iy, t.ix) in tiles_filter]
        manifest["n_tiles"] = len(tiles)
        for tile in tiles:
            csv = tiles_dir / f"tile_{tile.iy:02d}_{tile.ix:02d}.csv"
            if csv.exists() and not force:
                continue
            for attempt in (1, 2):
                try:
                    qa = (out / "qa" / f"tile_{tile.iy:02d}_{tile.ix:02d}.npz") if save_qa else None
                    df = process_tile(czi, ref, tile, inputs, section.name, cfg, qa)
                    df.to_csv(csv, index=False)
                    break
                except Exception:                            # noqa: BLE001 - retry once
                    logger.exception("tile %d,%d attempt %d failed", tile.iy, tile.ix, attempt)
                    if attempt == 2:
                        manifest["failed_tiles"].append([tile.iy, tile.ix])
        frames = [pd.read_csv(p) for p in sorted(tiles_dir.glob("tile_*.csv"))
                  if p.stat().st_size > 0]
        neurons = pd.concat(frames, ignore_index=True) if frames else \
            pd.DataFrame(columns=NEURON_COLUMNS)
        neurons.to_csv(out.parent / f"{section.name}_neurons.csv", index=False)
        manifest["n_neurons"] = int(len(neurons))
        if manifest["n_tiles"] and len(manifest["failed_tiles"]) / manifest["n_tiles"] > 0.02:
            manifest["flags"].append("more than 2% of tiles failed")
        manifest["status"] = "complete" if not manifest["failed_tiles"] else "partial"
    except Exception as exc:                                 # noqa: BLE001 - recorded, not hidden
        logger.exception("section %s failed", section.name)
        manifest["error"] = f"{type(exc).__name__}: {exc}"
    manifest["seconds"] = round(time.time() - t_start, 1)
    _atomic_json(out / "manifest.json", manifest)
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", required=True)
    ap.add_argument("--tile", type=int, nargs=2, action="append", metavar=("IY", "IX"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    sec = next(s for s in list_sections() if s.name == args.section)
    flt = {tuple(t) for t in args.tile} if args.tile else None
    m = run_section(sec, cfg, tiles_filter=flt, force=args.force)
    logger.info("%s", json.dumps(m))
    return 0 if m["status"] in ("complete", "partial") else 1


if __name__ == "__main__":
    raise SystemExit(main())

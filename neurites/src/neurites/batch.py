"""Batch over all registered sections; resumable, per-section failure isolated."""
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from neurites.aggregate import collect_parcel_tables, write_section_tables
from neurites.config import REPO_ROOT, config_fingerprint, load_config
from neurites.run_section import run_section
from neurites.sections import Section, list_sections

logger = logging.getLogger(__name__)


def pending_sections(sections: list[Section], out_root: Path, force: bool = False,
                     config: str | None = None) -> list[Section]:
    """Sections still to run. A complete section made with another config (fingerprint
    `config`) is pending again; one with no fingerprint is a legacy manifest and is kept."""
    todo = []
    for s in sections:
        m = out_root / s.name / "manifest.json"
        if not force and m.exists():
            done = json.load(open(m))
            if done.get("status") == "complete" and done.get("config", config) == config:
                continue
        todo.append(s)
    return todo


def _run_one(name: str, force: bool) -> dict:
    cfg = load_config()
    sec = next(s for s in list_sections() if s.name == name)
    m = run_section(sec, cfg, force=force)
    if m["status"] in ("complete", "partial"):
        write_section_tables(name, cfg)
    return m


def run_batch(names: list[str], workers: int, force: bool) -> dict[str, dict]:
    results: dict[str, dict] = {}
    with ProcessPoolExecutor(workers) as ex:
        futs = {n: ex.submit(_run_one, n, force) for n in names}
        for n, fut in futs.items():
            try:
                results[n] = fut.result()
            except Exception as exc:                          # noqa: BLE001 - isolate sections
                logger.exception("section %s crashed", n)
                results[n] = {"section": n, "status": "failed", "error": repr(exc)}
            logger.info("%s: %s", n, results[n].get("status"))
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = load_config()
    out_root = REPO_ROOT / cfg.io.out_dir
    sections = [s for s in list_sections() if not args.only or s.name in args.only]
    todo = pending_sections(sections, out_root, args.force, config_fingerprint(cfg))
    logger.info("%d of %d sections to run", len(todo), len(sections))
    results = run_batch([s.name for s in todo], args.workers, args.force)
    collect_parcel_tables(out_root)
    bad = {n: (m.get("status"), m.get("error"), m.get("flags")) for n, m in results.items()
           if m.get("status") != "complete" or m.get("flags")}
    logger.info("done: %d complete, attention needed for %d: %s",
                sum(m.get("status") == "complete" for m in results.values()), len(bad), bad)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

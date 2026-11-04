"""Overlay review GUI: score each slice's registration overlay 1-5.

A local web page (standard library only) shows v4/qa/<slice>_overlay.png
one slice at a time; a click on 1-5 (or the keys 1-5) records the score,
with an optional note, and moves to the next unscored slice. Scores are
appended to reviews/overlay_scores.json together with the commit of the
v4 outputs, a fingerprint of the slice's final transform and its metrics
at review time (final stage, NMI, tissue Dice - not shown on the page,
so they do not bias the score). After a rerun, a slice whose transform is
unchanged keeps its earlier score; only changed slices need a new one.

    python review_gui.py [--port 8765] [--no-browser]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import subprocess
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
V4 = ROOT / "v4"
SCORES = ROOT / "reviews" / "overlay_scores.json"
PAGE = ROOT / "review_gui.html"
KIND = "overlay"                     # "overlay" (registration) or "neurites"
COMMIT_PATH = "v4/reports"           # whose last commit tags a review

logger = logging.getLogger(__name__)
_lock = threading.Lock()


def use_kind(kind: str) -> None:
    """Switch the app to another review kind (call before serving)."""
    global KIND, SCORES, COMMIT_PATH
    KIND = kind
    if kind == "neurites":
        SCORES = ROOT / "reviews" / "neurite_scores.json"
        COMMIT_PATH = "v4/neurites"
    else:
        SCORES = ROOT / "reviews" / "overlay_scores.json"
        COMMIT_PATH = "v4/reports"


def outputs_commit() -> str:
    """Commit that last changed the v4 reports (+dirty if they differ)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip()
    sha = git("log", "-1", "--format=%h", "--", COMMIT_PATH)
    dirty = git("status", "--porcelain", "--", COMMIT_PATH)
    return sha + ("+dirty" if dirty else "")


def overlay_metrics() -> Dict[str, Dict[str, Any]]:
    """Per-slice metrics of the current registration outputs, keyed by slice name."""
    dice = {}
    qa = V4 / "qa" / "batch74_qa.json"
    if qa.exists():                     # rows: group, name, ..., dice at [6]
        dice = {r[1]: r[6] for r in json.load(open(qa))}
    out = {}
    for p in sorted((V4 / "reports").glob("*_report.json")):
        r = json.load(open(p))
        name = r["name"]
        if not (V4 / "qa" / f"{name}_overlay.png").exists():
            continue
        tfm = V4 / "transforms" / f"{name}_final.tfm"
        out[name] = {"final_stage": r.get("final_stage"),
                     "final_nmi": r.get("final_nmi"),
                     "tissue_dice": dice.get(name),
                     "transform_sha": transform_key(tfm)}
    return out


def neurite_metrics() -> Dict[str, Dict[str, Any]]:
    """Per-section metrics of the neurite outputs (sections with a review image).
    transform_sha is the neurons CSV fingerprint: the score is kept while the
    section's neuron table is unchanged."""
    out: Dict[str, Dict[str, Any]] = {}
    base = V4 / "neurites"
    for p in sorted(base.glob("*/manifest.json")):
        m = json.load(open(p))
        name = m["section"]
        if m.get("status") not in ("complete", "partial"):
            continue
        if not (base / "review" / f"{name}.png").exists():
            continue
        csv = base / f"{name}_neurons.csv"
        out[name] = {"n_neurons": m["n_neurons"],
                     "failed_tiles": len(m["failed_tiles"]),
                     "final_stage": "neurites", "final_nmi": None, "tissue_dice": None,
                     "transform_sha": (hashlib.sha1(csv.read_bytes()).hexdigest()
                                       if csv.exists() else None)}
    return out


def slice_metrics() -> Dict[str, Dict[str, Any]]:
    return neurite_metrics() if KIND == "neurites" else overlay_metrics()


def image_path(name: str) -> Path:
    if KIND == "neurites":
        return V4 / "neurites" / "review" / f"{name}.png"
    return V4 / "qa" / f"{name}_overlay.png"


def transform_key(tfm: Path) -> Any:
    """Fingerprint of a transform file: its parameters rounded to 9
    significant digits, so reruns that differ only by floating-point
    summation noise (~1e-18 in the elastic stage) keep the same key."""
    if not tfm.exists():
        return None
    nums = re.findall(r"^(?:Parameters|FixedParameters): (.*)$",
                      tfm.read_text(), re.M)
    rounded = " ".join(f"{float(x):.9g}" for line in nums for x in line.split())
    return hashlib.sha1(rounded.encode()).hexdigest()


def same_outputs(review: Dict[str, Any], current: Dict[str, Any]) -> bool:
    """Was this review made on the slice's current registration? By the
    transform fingerprint; reviews made before it existed by final stage +
    final NMI (identical whenever the transform is)."""
    if review.get("transform_sha"):
        return review["transform_sha"] == current["transform_sha"]
    return (review.get("final_stage") == current["final_stage"] and
            review.get("final_nmi") == current["final_nmi"])


def load_reviews() -> List[Dict[str, Any]]:
    if not SCORES.exists():
        return []
    return json.load(open(SCORES))["reviews"]


def append_review(entry: Dict[str, Any]) -> None:
    """Append one review; atomic rewrite so a crash cannot truncate it."""
    with _lock:
        reviews = load_reviews()
        reviews.append(entry)
        SCORES.parent.mkdir(parents=True, exist_ok=True)
        tmp = SCORES.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump({"reviews": reviews}, f, indent=1)
        os.replace(tmp, SCORES)


class Handler(BaseHTTPRequestHandler):
    """GET / (page), /api/slices, /img/<slice>; POST /api/score."""

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/slices":
            commit = outputs_commit()
            metrics = slice_metrics()
            latest = {}                 # last score on the current outputs
            for r in load_reviews():
                cur = metrics.get(r["slice"])
                if cur and same_outputs(r, cur):
                    latest[r["slice"]] = {"score": r["score"],
                                          "note": r.get("note", ""),
                                          "kept": r["outputs_commit"] != commit}
            self._json({"commit": commit, "slices": list(metrics),
                        "scores": latest})
        elif self.path.startswith("/img/"):
            name = self.path[len("/img/"):]
            if name not in slice_metrics():     # only known slice names
                self._send(404, b"unknown slice", "text/plain")
                return
            png = image_path(name)
            self._send(200, png.read_bytes(), "image/png")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/api/score":
            self._send(404, b"not found", "text/plain")
            return
        try:
            data = json.loads(self.rfile.read(
                int(self.headers.get("Content-Length", 0))))
            name, score = data["slice"], int(data["score"])
        except (ValueError, KeyError, TypeError):
            self._json({"error": "bad request"}, 400)
            return
        metrics = slice_metrics()
        if name not in metrics or not 1 <= score <= 5:
            self._json({"error": "unknown slice or score"}, 400)
            return
        entry = {"slice": name, "score": score,
                 "note": str(data.get("note", ""))[:500],
                 "time": datetime.now().isoformat(timespec="seconds"),
                 "outputs_commit": outputs_commit(), **metrics[name]}
        append_review(entry)
        logger.info("%s: %d %s", name, score, entry["note"])
        self._json({"ok": True})

    def log_message(self, fmt: str, *args: Any) -> None:
        logger.debug(fmt, *args)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--kind", choices=("overlay", "neurites"), default="overlay")
    args = ap.parse_args()
    use_kind(args.kind)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    logger.info("%s review on %s (%d slices, outputs %s); scores -> %s",
                KIND, url, len(slice_metrics()), outputs_commit(), SCORES)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

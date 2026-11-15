"""Build the arbor-axis review page (axis_review/axis_review.html): a stratified random sample of neurons, each shown as a gray-image crop around the soma
with the detected labels as an optional overlay, to be scored by eye.

The estimate under review is the one the statistics used: the neuron's own label skeleton within orient_radius_um (100 um) of the soma, doubled-angle mean of the ridge
direction (neurites.orientation.local_axis).  Cortex: the stored pipeline axis (orient_axis_deg, from the full label stack).  Hippocampus: the same estimator applied to the
composite QA label image (as in script 17), because the pipeline stores no axis beyond 2 mm from the pia.  For every neuron the composite-label axis is also recorded.
The page shows no animal, group, region or section (anonymous ids N001...); those fields sit in the exported file for the analysis (30_axis_review_summary.py).

Strata (default 60 / 60 / 40 / 40 / 40): SSp-hl, other cortex (PL, ILA, Cg1, Cg2), CA1, CA3, DG; animals take turns within a stratum.
Angles: neurites convention, axis vector (d_row, d_col) = (cos phi, sin phi) in scene pixels; the crop has the scene orientation (rows down, cols right).
Run from neurites/:  OMP_NUM_THREADS=1 uv run python ../analysis-output/regions/29_axis_review_build.py [--seed 0] [--n 60,60,40,40,40]
Writes axis_review/axis_review.html and axis_review/items_meta.json (the estimates and hidden fields)."""
import argparse, base64, io, json, random
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image

from neurites.config import REPO_ROOT, load_config
from neurites.conditions import load_conditions
from neurites.orientation import local_axis
from neurites.soma import Soma

HERE = Path(__file__).parent
OUTDIR = HERE / "axis_review"
CFG = load_config()
NEUR = REPO_ROOT / CFG.io.out_dir
T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
TILE_UM = 0.3465 / 0.5                       # um per QA tile pixel (scene 0.3465 um/px, read scale 0.5)
RAD = max(1, int(round(CFG.stats.orient_radius_um / TILE_UM)))      # 144 tile px
CROP_R = int(round(150 / TILE_UM))           # crop radius 150 um (216 px)
STRATA = {"SSp-hl": [423], "PL/ILA/ACA": [405, 413, 411, 10], "CA1": [98], "CA3": [95], "DG": [96]}
HIPPO = {"CA1", "CA3", "DG"}
COLS = ["tile_iy", "tile_ix", "soma_id", "scene_y", "scene_x", "soma_radius_um", "parcel_id", "near_boundary", "orient_axis_deg", "depth_um"]


def candidates(rng: random.Random, n_each: dict[str, int]) -> pd.DataFrame:
    frames = []
    for f in sorted(NEUR.glob("*_neurons.csv")):
        sec = f.name[:-12]
        if T.get(sec.split("_")[0], {}).get("model") not in ("MIA", "SNL", "BTZ"):
            continue
        d = pd.read_csv(f, usecols=lambda c: c in COLS); d.insert(0, "section", sec); frames.append(d)
    A = pd.concat(frames, ignore_index=True); A["animal"] = A.section.str.split("_").str[0]
    out = []
    for name, ids in STRATA.items():
        S = A[A.parcel_id.isin(ids)]
        if name not in HIPPO:
            S = S[S.orient_axis_deg.notna() & ~S.near_boundary.astype(bool)]
        by = {a: g.sample(frac=1, random_state=rng.randrange(1 << 30)) for a, g in S.groupby("animal")}
        take, i = [], 0
        while len(take) < 2 * n_each[name] and by:      # animals take turns; 2x oversample, the invalid ones are dropped later
            for a in list(by):
                g = by[a]
                if i < len(g):
                    take.append(g.iloc[i])
                if i >= len(g):
                    by.pop(a)
            i += 1
        D = pd.DataFrame(take); D["stratum"] = name; out.append(D)
    return pd.concat(out, ignore_index=True)


def jpeg_uri(a: np.ndarray) -> str:
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=82); return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def png_uri(a: np.ndarray) -> str:
    b = io.BytesIO(); Image.fromarray(a, "RGBA").save(b, "PNG", optimize=True); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def crop(a: np.ndarray, py: int, px: int, fill) -> np.ndarray:
    p = np.pad(a, CROP_R, constant_values=fill)
    return p[py:py + 2 * CROP_R, px:px + 2 * CROP_R]        # padded by CROP_R, so the window centred on (py, px) starts at py


def one_section(args):
    sec, rows = args
    zeros_cache, out = {}, []
    for (iy, ix), g in rows.groupby(["tile_iy", "tile_ix"]):
        qa = NEUR / sec / "qa" / f"tile_{int(iy):02d}_{int(ix):02d}.npz"
        if not qa.exists():
            continue
        z = np.load(qa); lab, gray = z["labels"], z["gray_min"]; (y0, x0), sc = z["origin"], float(z["scale"])
        zeros = zeros_cache.setdefault(lab.shape, np.zeros(lab.shape, dtype=np.float32)); fill = int(np.median(gray))
        for r in g.itertuples():
            py, px = int(round((r.scene_y - y0) * sc)), int(round((r.scene_x - x0) * sc))
            if not (0 <= py < lab.shape[0] and 0 <= px < lab.shape[1]):
                continue
            ax = local_axis([lab], Soma(int(r.soma_id), 0, float(py), float(px), r.soma_radius_um, 2), zeros, RAD, CFG.stats.orient_min_skel_px)
            comp = float(np.degrees(ax.phi)) if ax else np.nan
            stored = float(r.orient_axis_deg) if pd.notna(r.orient_axis_deg) else np.nan
            est, src = (stored, "stored") if r.stratum not in HIPPO else (comp, "composite")
            if np.isnan(est):
                continue
            L = crop(lab, py, px, 0); own = L == int(r.soma_id)
            if own.sum() < 50:
                continue
            ovl = np.zeros(L.shape + (4,), np.uint8)
            ovl[(L > 0) & ~own] = (255, 200, 0, 70); ovl[own] = (0, 220, 255, 120)
            out.append(dict(section=sec, tile_iy=int(iy), tile_ix=int(ix), soma_id=int(r.soma_id), stratum=r.stratum, parcel_id=int(r.parcel_id), animal=r.animal,
                            depth_um=float(r.depth_um), soma_r_um=float(r.soma_radius_um), est_deg=est, est_src=src, comp_deg=comp, stored_deg=stored,
                            coh=float(ax.coherence) if ax else np.nan, n_px=int(len(ax.rows)) if ax else 0,
                            img=jpeg_uri(crop(gray, py, px, fill)), ovl=png_uri(ovl)))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--n", default="60,60,40,40,40"); a = ap.parse_args()
    n_each = dict(zip(STRATA, map(int, a.n.split(","))))
    rng = random.Random(a.seed); C = candidates(rng, n_each)
    with Pool(8) as p:
        res = [r for sec_out in p.imap_unordered(one_section, [(s, g) for s, g in C.groupby("section")]) for r in sec_out]
    R = pd.DataFrame(res); keep = []
    for name, n in n_each.items():                                   # first n valid per stratum, in a seeded random order
        S = R[R.stratum == name].sample(frac=1, random_state=a.seed)
        keep.append(S.head(n))
    R = pd.concat(keep).sample(frac=1, random_state=a.seed + 1).reset_index(drop=True); R.insert(0, "id", [f"N{i + 1:03d}" for i in range(len(R))])
    OUTDIR.mkdir(exist_ok=True)
    meta = R.drop(columns=["img", "ovl"]); meta.to_json(OUTDIR / "items_meta.json", orient="records", indent=1)
    ring_px = RAD
    items = [dict(id=r.id, img=r.img, ovl=r.ovl, est=round(r.est_deg, 2)) for r in R.itertuples()]
    ds_id = f"axisreview-seed{a.seed}-n{len(R)}"
    tpl = (HERE / "29_axis_review_template.html").read_text()
    page = (tpl.replace("__DATASET_ID__", ds_id).replace("__ITEMS__", json.dumps(items)).replace("__CROP__", str(2 * CROP_R))
            .replace("__RING_PX__", str(ring_px)).replace("__UM_PER_PX__", f"{TILE_UM:.4f}"))
    (OUTDIR / "axis_review.html").write_text(page)
    print(f"{len(R)} neurons ({R.stratum.value_counts().to_dict()}); animals {R.animal.nunique()}; sections {R.section.nunique()}; "
          f"estimate source {R.est_src.value_counts().to_dict()}; page {(OUTDIR / 'axis_review.html').stat().st_size / 1e6:.1f} MB; dataset {ds_id}")
    print("composite vs stored axis (cortex), axial difference deg: median",
          np.round(np.nanmedian(np.degrees(np.abs((np.radians(R.comp_deg) - np.radians(R.stored_deg) + np.pi / 2) % np.pi - np.pi / 2))[R.est_src == "stored"]), 1))

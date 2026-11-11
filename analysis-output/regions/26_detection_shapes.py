"""What are the hippocampal detections with tangential arbor axes?  Shape of each neuron's label in the QA composite label image, within the 100 um window the
orientation estimator uses: aspect = sqrt(l1 / l2) of the pixel covariance and extent = sqrt(12 * l1) (length of a line with the same variance, um).
Streak = aspect >= STREAK_ASPECT and extent >= STREAK_UM: a long thin label, as along a fibre bundle.  Seen first in a by-eye gallery of CA1 detections of the
traced sections (tangential axes were mostly such streaks); this script counts them.
 (a) random tile sample of hippocampal and SSp-hl neurons with an arbor axis (/tmp/qa_orient_hip.pkl, /tmp/qa_orient_ctl.pkl): share of streaks per class;
 (b) the neurons within range of the traced fissure lines (script 24): arbor deviation from the traced normal for streaks and for the rest.
Run from neurites/:  uv run python ../analysis-output/regions/26_detection_shapes.py | tee ../analysis-output/regions/detection_shapes.txt
Env: DS_TILES_PER_CLASS (default 150), DS_SEED (0)."""
import importlib.util, os
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from neurites.config import REPO_ROOT, load_config

STREAK_ASPECT, STREAK_UM, RADIUS_UM, TILE_PX_UM = 4.0, 150.0, 100.0, 0.693       # tile pixel = 2 scene px = 0.693 um (QA scale 0.5)
KEY = ["section", "tile_iy", "tile_ix", "soma_id"]
OUT = REPO_ROOT / load_config().io.out_dir
HIPPO = {98: "CA1", 97: "CA2", 95: "CA3", 96: "DG", 423: "SSp-hl"}


def tile_shapes(args):
    sec, iy, ix, rows = args
    z = np.load(OUT / sec / "qa" / f"tile_{int(iy):02d}_{int(ix):02d}.npz"); lab, sc = z["labels"], float(z["scale"]); y0, x0 = z["origin"]
    R = int(round(RADIUS_UM / TILE_PX_UM)); out = []
    for key, sy, sx in rows:
        cy, cx = int(round((sy - y0) * sc)), int(round((sx - x0) * sc))
        ya, xa = max(cy - R, 0), max(cx - R, 0); win = lab[ya:cy + R + 1, xa:cx + R + 1] == key[3]
        yy, xx = np.nonzero(win); keep = (yy + ya - cy) ** 2 + (xx + xa - cx) ** 2 <= R ** 2; yy, xx = yy[keep], xx[keep]
        if len(yy) < 5:
            out.append((*key, len(yy), np.nan, np.nan)); continue
        l = np.sort(np.linalg.eigvalsh(np.cov(np.vstack([yy, xx]))))[::-1]
        out.append((*key, len(yy), float(np.sqrt(l[0] / max(l[1], 1e-6))), float(np.sqrt(12 * l[0]) * TILE_PX_UM)))
    return out


def shapes(df: pd.DataFrame) -> pd.DataFrame:
    jobs = [(s, iy, ix, [(tuple(r[k] for k in KEY), r.scene_y, r.scene_x) for _, r in g.iterrows()]) for (s, iy, ix), g in df.groupby(KEY[:3])]
    with Pool(6) as p:
        res = [r for chunk in p.imap_unordered(tile_shapes, jobs, chunksize=2) for r in chunk]
    S = pd.DataFrame(res, columns=KEY + ["n_lab", "aspect", "extent_um"])
    S["streak"] = (S.aspect >= STREAK_ASPECT) & (S.extent_um >= STREAK_UM)
    return df.merge(S, on=KEY, how="inner", validate="one_to_one")


def tile_sample(df: pd.DataFrame, n_tiles: int, seed: int) -> pd.DataFrame:
    g = [x for _, x in df.groupby(KEY[:3])]; rng = np.random.default_rng(seed)
    return pd.concat([g[i] for i in rng.permutation(len(g))[:n_tiles]])


if __name__ == "__main__":
    nt, seed = int(os.environ.get("DS_TILES_PER_CLASS", 150)), int(os.environ.get("DS_SEED", 0))
    pd.set_option("display.width", 200)
    H = pd.read_pickle("/tmp/qa_orient_hip.pkl"); C = pd.read_pickle("/tmp/qa_orient_ctl.pkl")
    A = pd.concat([tile_sample(d[d.axis_deg.notna()], nt, seed) for d in (H, C)]); A = shapes(A); A["class"] = A.parcel_id.map(HIPPO)
    print(f"(a) random tile sample ({nt} tiles per class), neurons with an arbor axis: {len(A)}; streak = aspect >= {STREAK_ASPECT:g} and extent >= {STREAK_UM:g} um")
    t = A.groupby("class").agg(n=("streak", "size"), streak_share=("streak", "mean"), median_extent_um=("extent_um", "median"), median_aspect=("aspect", "median"),
                              coh_median=("coh", "median"), coh_ge05=("coh", lambda s: (s >= .5).mean()))
    print(t.round(3).to_string()); print("share of streaks among neurons with coherence >= 0.5:")
    print(A[A.coh >= .5].groupby("class").streak.agg(["size", "mean"]).round(3).to_string())
    spec = importlib.util.spec_from_file_location("ev", Path(__file__).parent / "24_layer_trace_evaluate.py"); ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
    N, _ = ev.evaluate(set()); N = N[N.arbor.notna()].copy(); N = shapes(N)
    print(f"\n(b) neurons within range of the traced lines with an arbor axis: {len(N)} ({N.section.nunique()} sections; arbor = deviation from the traced layer normal, random = 45)")
    for sf in ["CA1", "CA3", "DG"]:
        g = N[N.subfield == sf]
        print(f"\n{sf}: n {len(g)}, streaks {g.streak.sum()} ({100 * g.streak.mean():.0f} %)")
        print(g.groupby("streak").arbor.agg(n="size", mean="mean", median="median", share_gt70=lambda s: (s > 70).mean(), share_lt30=lambda s: (s < 30).mean()).round(2).to_string())
        print("  coherence >= 0.5:"); print(g[g.coh >= .5].groupby("streak").arbor.agg(n="size", mean="mean", median="median", share_gt70=lambda s: (s > 70).mean(), share_lt30=lambda s: (s < 30).mean()).round(2).to_string())
    g = N[N.subfield.isin(["CA1", "CA3", "DG"])]
    print("\nall three subfields, arbor deviation without streaks, by section (mean, n):")
    print(g[~g.streak].groupby("section").arbor.agg(["mean", "size"]).round(1).to_string())
    print("arbor deviation without streaks, bootstrap over neurons (95 %):", end=" ")
    rng = np.random.default_rng(0); v = g[~g.streak].arbor.to_numpy(); m = rng.choice(v, (2000, len(v))).mean(1); print(f"{v.mean():.1f} [{np.percentile(m, 2.5):.1f}, {np.percentile(m, 97.5):.1f}]  (n {len(v)})")
    print("\nsensitivity to the elongation cut-off (aspect only, no extent condition):")
    for a in (2.0, 3.0, 4.0):
        sh = A.assign(el=A.aspect >= a).groupby("class").el.mean().round(3).to_dict()
        gg = N[N.subfield.isin(["CA1", "CA3", "DG"])]; gg = gg.assign(el=gg.aspect >= a)
        r = gg.groupby("el").arbor.agg(n="size", mean="mean", median="median", share_gt70=lambda s: (s > 70).mean(), share_lt30=lambda s: (s < 30).mean()).round(2)
        print(f"aspect >= {a:g}: share of detections per class {sh}\n{r.to_string()}")
    g = N[N.subfield.isin(["CA1", "CA3", "DG"]) & (N.coh >= .5)]
    print("\ncoherence >= 0.5 (CA1, CA3, DG), by arbor-axis group, median aspect / extent / label pixels:")
    print(g.assign(grp=pd.cut(g.arbor, [0, 30, 60, 90], include_lowest=True)).groupby("grp", observed=True)[["aspect", "extent_um", "n_lab"]].agg(["size", "median"]).round(1).to_string())

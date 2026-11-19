"""Feasibility of a basal-dendrite-only orientation (exploratory, not part of the 1,207 tests).

For a sample of SSp-hl neurons (one section per animal, MIA/SNL/BTZ, thickness check, not near a
parcel boundary, with a pipeline orientation) the neuron's own label in the stored QA tile is split
into primary processes ("stems") at the soma:
  - soma disk = soma radius + 3 um around the soma centre; stem roots = connected pieces of the
    label in a ring 3-15 um outside it; the rest of the label outside the disk is flooded from the
    roots (each pixel to the root it reaches first through the label);
  - stem width = median of 2 x distance-to-background over the stem's skeleton 3-20 um from the disk;
  - apical candidate = the WIDEST stem, chosen without any angle (so the pia test below is not circular);
    "distinct" when it is at least 1.3 x as wide as the next stem.
Validation: the apical candidate's direction (soma -> its skeleton within 60 um) against the pia
normal, signed 0-180 deg (0 = toward the pia). If thickness finds the apical dendrite, the candidate
points to the pia in L2/3-L5; a random other stem gives the baseline.
Basal readouts (all non-apical stems, skeleton within 100 um of the soma): axial deviation from the pia
normal (0-90, as the main readout but basal only), and the signed mean direction (0-180) with its
resultant length.
Writes basal_feasibility.txt, basal_feasibility.csv and a gallery in /tmp/methods_fig_cache/.
Run from neurites/:  OMP_NUM_THREADS=2 uv run python ../analysis-output/regions/38_basal_dendrite_feasibility.py
"""
from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from aicspylibczi import CziFile
from neurites.conditions import load_conditions
from neurites.config import REPO_ROOT, load_config
from neurites.czi_io import scene_ref
from neurites.inputs import load_section_inputs
from neurites.orientation import _ridge_phi
from neurites.pia import cortical_mask
from scipy import ndimage
from skimage.morphology import skeletonize
from skimage.segmentation import watershed

HERE = Path(__file__).resolve().parent
CFG = load_config()
NEUR = REPO_ROOT / CFG.io.out_dir
UM = 0.3465 / 0.5                                  # QA tile um/px
R_CROP = int(round(160 / UM))
PER_SECTION = 70
BANDS = [(0.10, 0.35, "L2/3"), (0.35, 0.50, "L4"), (0.50, 0.75, "L5"), (0.75, 1.0, "L6")]


def axial(a: np.ndarray | float) -> np.ndarray | float:
    return np.abs((a + np.pi / 2) % np.pi - np.pi / 2)


def signed(a: np.ndarray | float) -> np.ndarray | float:
    return np.abs((a + np.pi) % (2 * np.pi) - np.pi)


def section_frame(sec: str):
    rec = json.load(open(NEUR / "scene_map.json"))[sec]
    ref = scene_ref(CziFile(rec["czi"]), Path(rec["czi"]), rec["scene"])
    inp = load_section_inputs(sec, CFG, rec, ref.um_per_px)
    wpx = inp.gridmap.um_per_tiff_px * inp.tissue_tiff.shape[0] / inp.labels.shape[0]
    noncort = inp.tissue_work & ~cortical_mask(inp.labels)
    d_nc = ndimage.distance_transform_edt(~noncort) * wpx
    gr, gc = np.gradient(inp.dist_work_um)
    return inp, d_nc, gr, gc


def stems_of(own: np.ndarray, rs: float, dark: np.ndarray) -> dict | None:
    c = own.shape[0] // 2
    yy, xx = np.ogrid[:own.shape[0], :own.shape[1]]
    d = np.hypot(yy - c, xx - c)
    disk = d <= rs + 3 / UM
    ring = own & ~disk & (d <= rs + 15 / UM)
    roots, n = ndimage.label(ring, structure=np.ones((3, 3)))
    if n == 0:
        return None
    outside = own & ~disk
    terr = watershed(np.zeros(own.shape), markers=roots, mask=outside, connectivity=2)
    skel = skeletonize(own) & ~disk
    edt = ndimage.distance_transform_edt(own) * UM
    phi_px = _ridge_phi(own)
    out = []
    for k in range(1, n + 1):
        sk = skel & (terr == k)
        ys, xs = np.nonzero(sk)
        if len(ys) < 5:
            continue
        dd = d[ys, xs]
        near = (dd > rs + 3 / UM) & (dd < rs + 20 / UM)
        width = float(np.median(2 * edt[ys[near], xs[near]])) if near.any() else 0.0
        band = (terr == k) & (d > rs + 3 / UM) & (d < rs + 20 / UM)
        mass = float(dark[band].sum() * UM / max(near.sum(), 1))       # stain per um of stem: caliber proxy
        init = dd < rs + 60 / UM
        dvec = np.arctan2((xs[init] - c).mean(), (ys[init] - c).mean()) if init.any() else np.nan
        out.append(dict(k=k, width=width, mass=mass, n_px=len(ys), length_um=len(ys) * UM, dir=dvec,
                        ys=ys, xs=xs, phis=phi_px[ys, xs], d=dd))
    return {"stems": out, "c": c} if out else None


def one(args) -> list[dict]:
    sec, rows = args
    inp, d_nc, gr, gc = section_frame(sec)
    rng = np.random.default_rng(abs(hash(sec)) % 2**32)
    res = []
    for (iy, ix), g in rows.groupby(["tile_iy", "tile_ix"]):
        z = np.load(NEUR / sec / "qa" / f"tile_{int(iy):02d}_{int(ix):02d}.npz")
        lab, (y0, x0), sc = z["labels"], z["origin"], float(z["scale"])
        gray = z["gray_min"].astype(np.float32); bg = float(np.percentile(gray[::4, ::4], 90))
        P = np.pad(lab, R_CROP); G = np.pad(np.clip((bg - gray) / bg, 0, 1), R_CROP)
        for r in g.itertuples():
            py, px = int(round((r.scene_y - y0) * sc)), int(round((r.scene_x - x0) * sc))
            own = P[py:py + 2 * R_CROP + 1, px:px + 2 * R_CROP + 1] == r.soma_id
            dark = G[py:py + 2 * R_CROP + 1, px:px + 2 * R_CROP + 1]
            wy, wx = inp.gridmap.scene_to_work(np.array([r.scene_y]), np.array([r.scene_x]))
            iy_, ix_ = int(np.clip(round(wy[0]), 0, d_nc.shape[0] - 1)), int(np.clip(round(wx[0]), 0, d_nc.shape[1] - 1))
            pia = float(np.arctan2(-gc[iy_, ix_], -gr[iy_, ix_]))
            dp = float(inp.dist_work_um[iy_, ix_]); rel = dp / (dp + d_nc[iy_, ix_])
            row = dict(section=sec, animal=r.animal, model=r.model, role=r.role, soma_id=r.soma_id,
                       tile=(int(iy), int(ix)), soma_r_um=r.soma_radius_um, rel=rel, thick=dp + d_nc[iy_, ix_],
                       dev_all=r.orient_dev_deg, pia=pia, n_stems=0)
            S = stems_of(own, r.soma_radius_um / UM, dark)
            rs = r.soma_radius_um / UM; cc = own.shape[0] // 2
            yy, xx = np.ogrid[:own.shape[0], :own.shape[1]]; dd0 = np.hypot(yy - cc, xx - cc)
            ringm = (dd0 > rs + 3 / UM) & (dd0 < rs + 15 / UM) & (dark > 0.35)
            row["ring_cov"] = float(own[ringm].mean()) if ringm.any() else np.nan     # stained ring pixels in own label
            sk = skeletonize(own) & (dd0 > rs + 3 / UM) & (dd0 <= 100 / UM)
            ys0, xs0 = np.nonzero(sk)
            if len(ys0) >= 20:
                ph0 = _ridge_phi(own)[ys0, xs0]
                away = np.cos(np.arctan2(xs0 - cc, ys0 - cc) - pia) < 0        # pixel lies on the side away from the pia
                for name, m in (("lower", away), ("upper", ~away)):
                    if m.sum() >= 20:
                        cm, sm = np.cos(2 * ph0[m]).mean(), np.sin(2 * ph0[m]).mean()
                        row[f"dev_{name}"] = np.degrees(axial(0.5 * np.arctan2(sm, cm) - pia))
            if S is not None:
                st = sorted(S["stems"], key=lambda s: s["width"], reverse=True)
                ap = st[0]
                row.update(n_stems=len(st), w_apical=ap["width"], w_next=st[1]["width"] if len(st) > 1 else np.nan,
                           apical_to_pia=np.degrees(signed(ap["dir"] - pia)),
                           longest_to_pia=np.degrees(signed(max(st, key=lambda s: s["n_px"])["dir"] - pia)),
                           apical_len_um=ap["length_um"])
                hv = sorted(st, key=lambda s: s["mass"], reverse=True)
                row.update(heaviest_to_pia=np.degrees(signed(hv[0]["dir"] - pia)),
                           mass_ratio=hv[0]["mass"] / hv[1]["mass"] if len(hv) > 1 and hv[1]["mass"] > 0 else np.nan,
                           same_choice=hv[0]["k"] == ap["k"])
                if len(st) > 1:
                    other = st[1 + rng.integers(len(st) - 1)]
                    row["random_to_pia"] = np.degrees(signed(other["dir"] - pia))
                    bas = [s for s in st[1:]]
                    ys = np.concatenate([s["ys"] for s in bas]); xs = np.concatenate([s["xs"] for s in bas])
                    ph = np.concatenate([s["phis"] for s in bas]); dd = np.concatenate([s["d"] for s in bas])
                    m = dd <= 100 / UM
                    if m.sum() >= 20:
                        cm, sm = np.cos(2 * ph[m]).mean(), np.sin(2 * ph[m]).mean()
                        row["dev_basal"] = np.degrees(axial(0.5 * np.arctan2(sm, cm) - pia))
                        row["coh_basal"] = float(np.hypot(cm, sm))
                        vy, vx = ys[m] - S["c"], xs[m] - S["c"]
                        nrm = np.hypot(vy, vx); vy, vx = vy / nrm, vx / nrm
                        row["basal_dir_to_pia"] = np.degrees(signed(np.arctan2(vx.mean(), vy.mean()) - pia))
                        row["basal_resultant"] = float(np.hypot(vx.mean(), vy.mean()))
                        row["basal_len_um"] = float(m.sum() * UM)
            res.append(row)
    return res


def sample() -> pd.DataFrame:
    T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
    R = pd.read_pickle("/tmp/rel_depth_hemi.pkl")
    R = R[(R.parcel_id == 423) & R.thick_um.between(1200, 2600) & R.orient_dev_deg.notna() & ~R.near_boundary]
    c = R.groupby("section").size()
    secs = pd.DataFrame({"section": c.index, "n": c.values})
    secs["animal"] = secs.section.str.split("_").str[0]
    secs = secs[secs.animal.map(lambda a: T[a]["model"]).isin(["MIA", "SNL", "BTZ"])]
    pick = secs.sort_values("n", ascending=False).groupby("animal").head(1)
    rows = []
    for sec, an in zip(pick.section, pick.animal, strict=True):
        d = pd.read_csv(NEUR / f"{sec}_neurons.csv")
        d = d[(d.parcel_id == 423) & d.orient_dev_deg.notna() & ~d.near_boundary.astype(bool)]
        d = d.sample(min(len(d), PER_SECTION * 3), random_state=0)
        d["animal"] = an; d["model"] = T[an]["model"]; d["role"] = T[an]["role"]; d["section"] = sec
        rows.append(d)
    return pd.concat(rows)


def report(D: pd.DataFrame) -> str:
    D = D[D.thick.between(1200, 2600) & (D.rel >= 0.10)].copy()
    D["band"] = pd.cut(D.rel, [b[0] for b in BANDS] + [1.0001], labels=[b[2] for b in BANDS], right=False)
    L = [f"neurons {len(D)} from {D.section.nunique()} sections / animals; models {D.model.value_counts().to_dict()}"]
    L.append(f"stems per neuron: median {D.n_stems.median():.0f}; 0 stems {np.mean(D.n_stems == 0):.0%}, "
             f"1 stem {np.mean(D.n_stems == 1):.0%}, >= 3 stems {np.mean(D.n_stems >= 3):.0%}")
    big = D.soma_r_um > 15
    L.append(f"soma diameter > 30 um (likely merged blobs or non-neuronal): {big.mean():.0%}")
    D = D[D.n_stems >= 2]
    D["distinct"] = D.w_apical >= 1.3 * D.w_next
    L.append(f"with >= 2 stems: {len(D)}; widest stem distinct (>= 1.3 x next): {D.distinct.mean():.0%}; "
             f"widths apical median {D.w_apical.median():.1f} um, next {D.w_next.median():.1f} um")
    L.append("\nValidation, direction of a stem relative to the pia (0 toward, 180 away); share within 30 deg of the pia:")
    pyr = D.soma_r_um.between(6, 15) & (D.n_stems >= 3)
    L.append(f"{'band':6s} {'n':>5s} {'widest':>8s} {'distinct':>9s} {'heaviest':>9s} {'both agree':>11s} "
             f"{'longest':>8s} {'random other':>13s} | {'pyramidal-size somata: n':>25s} {'heaviest':>9s} {'mass>=1.5x':>11s}")
    f = lambda x: f"{np.mean(x < 30):.0%}" if len(x) else "-"
    for _, _, b in BANDS:
        g = D[D.band == b]; h = g[pyr[g.index]]
        L.append(f"{b:6s} {len(g):5d} {f(g.apical_to_pia):>8s} {f(g[g.distinct].apical_to_pia):>9s} "
                 f"{f(g.heaviest_to_pia):>9s} {f(g[g.same_choice].heaviest_to_pia):>11s} "
                 f"{f(g.longest_to_pia):>8s} {f(g.random_to_pia.dropna()):>13s} | {len(h):>25d} {f(h.heaviest_to_pia):>9s} "
                 f"{f(h[h.mass_ratio >= 1.5].heaviest_to_pia):>11s}")
    L.append(f"(both agree: widest and heaviest are the same stem, {D.same_choice.mean():.0%} of neurons; "
             f"mass >= 1.5 x next stem in {np.mean(D.mass_ratio >= 1.5):.0%})")
    L.append("(chance for a random direction: 17 %)")
    B = D.dropna(subset=["dev_basal"])
    L.append(f"\nBasal readouts ({len(B)} neurons with >= 20 basal skeleton pixels within 100 um):")
    L.append(f"{'band':6s} {'n':>5s} {'dev_all':>8s} {'dev_basal':>10s} {'basal dir':>10s} {'resultant':>10s} {'r(all,basal)':>13s}")
    for _, _, b in BANDS:
        g = B[B.band == b]
        if len(g) < 10:
            continue
        L.append(f"{b:6s} {len(g):5d} {g.dev_all.mean():8.1f} {g.dev_basal.mean():10.1f} "
                 f"{g.basal_dir_to_pia.median():10.0f} {g.basal_resultant.median():10.2f} {g[['dev_all', 'dev_basal']].corr().iloc[0, 1]:13.2f}")
    per = B[B.band.isin(["L5", "L6"])].groupby("animal").size()
    L.append(f"\nStained pixels (darkness > 0.35) in the 3-15 um ring around the soma that belong to the neuron's label: "
             f"median {D.ring_cov.median():.0%} (IQR {D.ring_cov.quantile(.25):.0%}-{D.ring_cov.quantile(.75):.0%})")
    H = D.dropna(subset=["dev_lower", "dev_upper"])
    L.append(f"\nHalf-arbor readout, no apical identification ({len(H)} neurons with >= 20 skeleton px in each half):")
    L.append(f"{'band':6s} {'n':>5s} {'dev_all':>8s} {'dev_upper':>10s} {'dev_lower':>10s} {'r(all,lower)':>13s} {'r(upper,lower)':>15s}")
    for _, _, b in BANDS:
        g = H[H.band == b]
        if len(g) >= 10:
            L.append(f"{b:6s} {len(g):5d} {g.dev_all.mean():8.1f} {g.dev_upper.mean():10.1f} {g.dev_lower.mean():10.1f} "
                     f"{g[['dev_all', 'dev_lower']].corr().iloc[0, 1]:13.2f} {g[['dev_upper', 'dev_lower']].corr().iloc[0, 1]:15.2f}")
    L.append(f"\nL5+L6 neurons with a basal readout per animal in this sample: median {per.median():.0f} "
             f"(sample of {PER_SECTION * 3} SSp-hl neurons from one section per animal)")
    return "\n".join(L)


def main() -> None:
    S = sample()
    with Pool(6) as p:
        out = [r for rs in p.imap_unordered(one, list(S.groupby("section"))) for r in rs]
    D = pd.DataFrame(out)
    D.drop(columns=["tile"]).to_csv(HERE / "basal_feasibility.csv", index=False)
    txt = report(D)
    (HERE / "basal_feasibility.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()

"""Case vs control in relative-depth bands (animal = replication unit, exact permutation test)."""
import itertools, numpy as np, pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions
from neurites.group_stats import bh_adjust
T = load_conditions(REPO_ROOT / "config" / "animals.yaml")
R = pd.read_pickle("/tmp/rel_depth.pkl")
R["animal"] = R.section.str.split("_").str[0]
R = R[R.animal.isin(T)]
R["model"] = R.animal.map(lambda a: T[a]["model"]); R["role"] = R.animal.map(lambda a: T[a]["role"])
R = R[R.model != "CCI"]
NAMES = {405: "PL", 413: "ILA", 411: "Cg1", 10: "Cg2", 423: "SSp-hl", 417: "SSp-fl", 420: "SSp-f",
         425: "SSp-bf", 429: "SSp-tr", 418: "SSp-dz", 422: "SSs"}
R["region"] = R.parcel_id.map(NAMES)
THICK = (1200, 2600)       # QC: plausible pia-to-white-matter thickness (um)
q = R[(R.thick_um >= THICK[0]) & (R.thick_um <= THICK[1])]
print(f"thickness QC keeps {len(q)/len(R):.1%} of neurons")
SSP = ["SSp-bf", "SSp-dz", "SSp-f", "SSp-fl", "SSp-hl", "SSp-tr"]
FAM = {"SSp-hl": ["SSp-hl"], "SSp (all)": SSP, "PL": ["PL"], "ILA": ["ILA"], "ACA (Cg1+Cg2)": ["Cg1", "Cg2"]}
BANDS = [("L1", 0, .10), ("L2/3", .10, .35), ("L4", .35, .50), ("L5", .50, .75), ("L6", .75, 1.0001)]
EQUAL = [(f"d{i}", i / 10, (i + 1) / 10 + (1e-4 if i == 9 else 0)) for i in range(10)]
MINN = 20

def perm_p(a, b):
    x = np.concatenate([a, b]); n = len(a); obs = abs(a.mean() - b.mean()); c = t = 0
    for comb in itertools.combinations(range(len(x)), n):
        m = np.zeros(len(x), bool); m[list(comb)] = True
        t += 1; c += abs(x[m].mean() - x[~m].mean()) >= obs - 1e-12
    return c / t
rng = np.random.default_rng(0)
def run(d, metric):
    d = d.assign(v=(d.orient_dev_deg < 30).astype(float) if metric == "frac_orthogonal" else d.orient_dev_deg)
    g = d.groupby(["animal", "role"]).v.agg(["mean", "size"]).reset_index(); g = g[g["size"] >= MINN]
    a = g[g.role == "case"]["mean"].to_numpy(); b = g[g.role == "control"]["mean"].to_numpy()
    if min(len(a), len(b)) < 3: return dict(n_case=len(a), n_ctrl=len(b))
    bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(3000)]
    sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
    return dict(n_case=len(a), n_ctrl=len(b), mean_case=a.mean(), mean_ctrl=b.mean(), diff=a.mean()-b.mean(),
                ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), g=(a.mean()-b.mean())/sp, p=perm_p(a, b))
rows = []
for model in ["MIA", "BTZ", "SNL"]:
    dm = q[q.model == model]
    for fam, regs in FAM.items():
        dd = dm[dm.region.isin(regs) & dm.orient_dev_deg.notna() & ~dm.near_boundary.astype(bool)]
        for kind, bands in (("layer", BANDS), ("decile", EQUAL)):
            for name, lo, hi in bands:
                for metric in ("orient_dev_deg", "frac_orthogonal"):
                    rows.append(dict(model=model, region=fam, kind=kind, band=name, metric=metric,
                                     **run(dd[(dd.rel_depth >= lo) & (dd.rel_depth < hi)], metric)))
        # thickness itself (soma-level, QC-free) as a structural readout
Rz = pd.DataFrame(rows)
Rz["p_bh"] = Rz.groupby(["model", "region", "kind", "metric"]).p.transform(lambda s: bh_adjust(s.to_numpy()))
Rz.to_csv("../analysis-output/regions/layer_tests.csv", index=False)
# thickness per arm (SSp-hl and PL), animal level
th = R[R.region.isin(["SSp-hl", "PL"])].groupby(["model", "region", "role", "animal"]).thick_um.median().reset_index()
th_out = []
for (m, r), g in th.groupby(["model", "region"]):
    a = g[g.role == "case"].thick_um.to_numpy(); b = g[g.role == "control"].thick_um.to_numpy()
    if min(len(a), len(b)) >= 3:
        th_out.append(dict(model=m, region=r, n_case=len(a), n_ctrl=len(b), thick_case=a.mean(), thick_ctrl=b.mean(), p=perm_p(a, b)))
th_out = pd.DataFrame(th_out); th_out.to_csv("../analysis-output/regions/thickness_tests.csv", index=False)
pd.set_option("display.width", 250)
c = ["model", "region", "band", "n_case", "n_ctrl", "mean_case", "mean_ctrl", "diff", "ci_lo", "ci_hi", "g", "p", "p_bh"]
print(Rz[(Rz.region == "SSp-hl") & (Rz.kind == "layer") & (Rz.metric == "orient_dev_deg")][c].round(3).to_string(index=False))
print(th_out.round(3).to_string(index=False))
print(Rz[Rz.p.notna()].groupby(["region", "kind", "metric"]).agg(tests=("p", "size"), lt05=("p", lambda s: (s < .05).sum()), min_p=("p", "min"), min_pbh=("p_bh", "min")).round(3).to_string())
print(Rz[Rz.p < .05][["model", "region", "kind", "band", "metric", "n_case", "n_ctrl", "diff", "g", "p", "p_bh"]].round(3).to_string(index=False))

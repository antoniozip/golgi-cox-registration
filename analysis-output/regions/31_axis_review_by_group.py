"""Do the blind axis-review ratings (axis_review/axis_review_scores.json) differ between case and control arms?  Per model (MIA, SNL, BTZ): share rated Wrong, share
marked 'no dominant axis', and median axial difference of the drawn axes, each averaged per animal and compared case vs control by exact permutation (animal = unit;
20000 random permutations when the arms have more than 16 animals in all).  Strata: all, cortex (SSp-hl, PL/ILA/ACA), hippocampus.  Uncorrected p; about 21 comparisons.
Run from neurites/:  OMP_NUM_THREADS=1 uv run python ../analysis-output/regions/31_axis_review_by_group.py | tee ../analysis-output/regions/axis_review_by_group.txt"""
import json, itertools, numpy as np, pandas as pd
from neurites.conditions import load_conditions
from neurites.config import REPO_ROOT
R=REPO_ROOT/"analysis-output/regions/axis_review"
S=pd.DataFrame(json.load(open(R/"axis_review_scores.json"))["items"]); M=pd.DataFrame(json.load(open(R/"items_meta.json")))
D=S.merge(M,on="id"); T=load_conditions(REPO_ROOT/"config"/"animals.yaml")
D["model"]=D.animal.map(lambda a:T[a]["model"]); D["role"]=D.animal.map(lambda a:T[a]["role"])
D=D[D.rating.notna()].copy(); D["wrong"]=(D.rating==3).astype(int); D["noax"]=(D.status=="none").astype(int)
D["cortex"]=~D.stratum.isin(["CA1","CA3","DG"])
print(D.groupby(["model","role"]).agg(n=("id","size"),animals=("animal","nunique"),wrong=("wrong","mean"),noax=("noax","mean"),err=("err_deg","median")).round(3))
def perm(a,b):
    x=np.r_[a,b]; n=len(a); obs=a.mean()-b.mean(); 
    if len(x)>16: rng=np.random.default_rng(0); d=[ (lambda p:(x[p[:n]].mean()-x[p[n:]].mean()))(rng.permutation(len(x))) for _ in range(20000)]
    else: d=[x[list(c)].mean()-np.delete(x,list(c)).mean() for c in itertools.combinations(range(len(x)),n)]
    return obs,float(np.mean(np.abs(d)>=abs(obs)-1e-12))
for lab,sub in (("all",D),("cortex",D[D.cortex]),("hippocampus",D[~D.cortex])):
  for m in ["MIA","SNL","BTZ"]:
    for met in ("wrong","noax"):
      A=sub[sub.model==m].groupby(["animal","role"])[met].mean().reset_index()
      a=A[A.role=="case"][met].to_numpy(); b=A[A.role=="control"][met].to_numpy()
      if len(a)>=3 and len(b)>=3: o,p=perm(a,b); print(f"{lab:12s}{m} {met:5s} case {a.mean():.3f} (n={len(a)}) ctrl {b.mean():.3f} (n={len(b)}) diff {o:+.3f} p={p:.3f}")
print("neurons per animal: median",D.groupby("animal").size().median())
e=D[D.status=="axis"]
for m in ["MIA","SNL","BTZ"]:
    A=e[e.model==m].groupby(["animal","role"]).err_deg.median().reset_index(); a=A[A.role=="case"].err_deg.to_numpy(); b=A[A.role=="control"].err_deg.to_numpy()
    if len(a)>=3 and len(b)>=3: o,p=perm(a,b); print(f"median err deg {m}: case {a.mean():.1f} ctrl {b.mean():.1f} diff {o:+.1f} p={p:.3f}")

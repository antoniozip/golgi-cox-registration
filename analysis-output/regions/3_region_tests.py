import itertools, numpy as np, pandas as pd
from neurites.group_stats import bh_adjust
N = pd.read_pickle("/tmp/target_neurons2.pkl")
N = N[N.orient_dev_deg.notna() & ~N.near_boundary.astype(bool) & (N.depth_um <= 2000)]
SSP = ["SSp-bf","SSp-dz","SSp-f","SSp-fl","SSp-hl","SSp-tr"]
GROUPS = {"SSp (all)":SSP, "SSp-hl":["SSp-hl"], "PL":["PL"], "ILA":["ILA"], "ACA (Cg1+Cg2)":["Cg1","Cg2"]}
SUB = {r:[r] for r in SSP if r!="SSp-hl"} | {"Cg1":["Cg1"], "Cg2":["Cg2"]}
MINN = 30   # neurons per animal-region cell
def cell_means(d, metric):
    if metric=="frac_orthogonal": v = (d.orient_dev_deg<30).astype(float)
    else: v = d.orient_dev_deg
    g = d.assign(v=v).groupby(["animal","role"]).v.agg(["mean","size"]).reset_index()
    return g[g["size"]>=MINN]
def perm_p(a,b):
    x=np.concatenate([a,b]); n=len(a); obs=a.mean()-b.mean()
    idx=range(len(x)); cnt=tot=0
    for c in itertools.combinations(idx,n):
        m=np.zeros(len(x),bool); m[list(c)]=True
        diff=x[m].mean()-x[~m].mean(); tot+=1; cnt+= abs(diff)>=abs(obs)-1e-12
    return cnt/tot
def hedges(a,b):
    sp=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2))
    return (a.mean()-b.mean())/sp*(1-3/(4*(len(a)+len(b))-9)) if sp>0 else np.nan
rng=np.random.default_rng(0)
def boot_ci(a,b,B=4000):
    d=[rng.choice(a,len(a)).mean()-rng.choice(b,len(b)).mean() for _ in range(B)]
    return np.percentile(d,[2.5,97.5])
def test(d, metric):
    g=cell_means(d,metric); a=g[g.role=="case"]["mean"].to_numpy(); b=g[g.role=="control"]["mean"].to_numpy()
    if min(len(a),len(b))<3: return dict(n_case=len(a),n_ctrl=len(b),p=np.nan)
    lo,hi=boot_ci(a,b)
    return dict(n_case=len(a),n_ctrl=len(b),mean_case=a.mean(),mean_ctrl=b.mean(),diff=a.mean()-b.mean(),ci_lo=lo,ci_hi=hi,g=hedges(a,b),p=perm_p(a,b))
rows=[]
for model in ["MIA","BTZ","SNL"]:
    dm=N[N.model==model]
    for fam,defs in (("primary",GROUPS),("secondary",SUB)):
        for name,regs in defs.items():
            for metric in ["orient_dev_deg","frac_orthogonal"]:
                rows.append(dict(model=model,family=fam,region=name,band="all",metric=metric,**test(dm[dm.region.isin(regs)],metric)))
    # depth bands, SSp-hl and SSp (all), PL
    for name,regs in {"SSp-hl":["SSp-hl"],"SSp (all)":SSP,"PL":["PL"],"ACA (Cg1+Cg2)":["Cg1","Cg2"]}.items():
        dd=dm[dm.region.isin(regs)]
        for lo in range(0,1750,250):
            band=dd[(dd.depth_um>=lo)&(dd.depth_um<lo+250)]
            for metric in ["orient_dev_deg","frac_orthogonal"]:
                rows.append(dict(model=model,family="depth",region=name,band=f"{lo}-{lo+250}",metric=metric,**test(band,metric)))
R=pd.DataFrame(rows)
R["p_bh"]=R.groupby(["model","family","metric"]).p.transform(lambda s: bh_adjust(s.to_numpy()))
R.to_csv("../analysis-output/regions/region_tests.csv",index=False)
pd.set_option("display.width",250)
cols=["model","region","band","metric","n_case","n_ctrl","mean_case","mean_ctrl","diff","ci_lo","ci_hi","g","p","p_bh"]
print(R[(R.family=="primary")&(R.metric=="orient_dev_deg")][cols].round(3).to_string(index=False))
print(R[(R.family=="secondary")&(R.metric=="orient_dev_deg")][cols].round(3).to_string(index=False))

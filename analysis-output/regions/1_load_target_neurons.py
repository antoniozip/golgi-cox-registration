import pandas as pd, glob, os
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions
T = load_conditions(REPO_ROOT/"config"/"animals.yaml")
IDS = {405:"PL",413:"ILA",411:"Cg1",10:"Cg2",423:"SSp-hl",417:"SSp-fl",420:"SSp-f",425:"SSp-bf",429:"SSp-tr",418:"SSp-dz",422:"SSs"}
cols=["parcel_id","depth_um","rel_angle_deg","orient_dev_deg","orient_coherence","orient_n_px","length_um","near_boundary","has_vector","soma_id","tile_iy","tile_ix"]
fr=[]
for f in sorted(glob.glob(str(REPO_ROOT/"v4/neurites/*_neurons.csv"))):
    sec=os.path.basename(f)[:-12]
    animal=sec.split("_")[0]
    if animal not in T: continue
    d=pd.read_csv(f,usecols=lambda c:c in cols)
    d=d[d.parcel_id.isin(IDS)]
    if len(d)==0: continue
    d["section"]=sec; d["animal"]=int(animal); fr.append(d)
N=pd.concat(fr,ignore_index=True)
N["region"]=N.parcel_id.map(IDS)
N.to_pickle("/tmp/target_neurons.pkl")
print(N.shape)

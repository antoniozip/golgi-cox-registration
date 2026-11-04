import pandas as pd
from neurites.config import REPO_ROOT
from neurites.conditions import load_conditions
T=load_conditions(REPO_ROOT/"config"/"animals.yaml")
N=pd.read_pickle("/tmp/target_neurons.pkl")
N["model"]=N.animal.astype(str).map(lambda a:T[a]["model"]); N["role"]=N.animal.astype(str).map(lambda a:T[a]["role"])
N=N[N.model!="CCI"]
print(N.groupby("region").depth_um.describe(percentiles=[.05,.5,.95]).round(0).to_string())
print(N[["has_vector","near_boundary"]].mean())
print(N[["rel_angle_deg","orient_dev_deg","orient_coherence"]].describe().round(1).to_string())
g=N.groupby(["model","region","role"]).agg(animals=("animal","nunique"),neurons=("soma_id","size")).unstack("role")
print(g.to_string())
N.to_pickle("/tmp/target_neurons2.pkl")

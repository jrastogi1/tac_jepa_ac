"""Held-out persistent belief and recursive physical prediction diagnostics."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from jepa_tactile.tactile_gawm.model import distance,matrix
from scripts.tactile_gawm.train import Corpus,load_world

HORIZONS=(1,3,5,10,15,20,30)

def summary(values):
    finite=np.asarray(values)
    if not len(finite):
        return dict(n=0)
    return dict(n=len(finite),median=float(np.median(finite)),mean=float(finite.mean()),
                p90=float(np.quantile(finite,.9)),p95=float(np.quantile(finite,.95)))


def run(a):
    torch.set_num_threads(2)
    world=load_world(a.world,"cuda")
    data=Corpus(a.dataset)
    pool=[(p,i) for p,indices in data.indices["test"].items() for i in indices]
    rng=np.random.default_rng(665132)
    selected=[pool[i] for i in rng.choice(len(pool),128,replace=False)]
    current=[]
    latent=[]
    errors={h:[] for h in HORIZONS}
    persist={h:[] for h in HORIZONS}
    with torch.inference_mode():
        for p,lane in selected:
            raw=data.read(p)
            steps=int(raw["alive"][:,lane].sum())
            s=torch.as_tensor(raw["state"][:steps,lane],device="cuda")[None]
            touch=torch.as_tensor(raw["touch"][:steps,lane],device="cuda")[None]
            actions=torch.as_tensor(raw["action"][:steps,lane],device="cuda",dtype=torch.float32)[None]
            prev=torch.as_tensor(raw["previous"][:steps,lane],device="cuda",dtype=torch.float32)[None]
            extra=torch.cat((s[...,15:47],s[...,:6]),-1) if world.information not in ("strict","slots-zero") else None
            z,_=world.observe(touch,prev,extra=extra)
            observed=world.physical(torch.cat((z[:,:1],z[:,:-1]),1),z)
            truth=matrix(s[...,:6])
            estimate=matrix(observed[...,:6])
            current.extend(distance(estimate,truth)[0].rad2deg().cpu().tolist())
            latent.append(z[0,::16].cpu().numpy())
            for t in range(0,steps-1,30):
                ix=torch.tensor([max(0,t-2),max(0,t-1),t],device="cuda")
                ctx=z[:,ix]
                cmd=actions[:,ix]
                for horizon in range(1,min(30,steps-t-1)+1):
                    future=world.transition(ctx,cmd)
                    pred=matrix(world.physical(ctx[:,-1],future)[...,:6])
                    if horizon in errors:
                        err=distance(pred,truth[:,t+horizon]).rad2deg()
                        errors[horizon].append(float(err))
                        persist[horizon].append(float(distance(estimate[:,t],truth[:,t+horizon]).rad2deg()))
                    ctx=torch.cat((ctx[:,1:],future[:,None]),1)
                    cmd=torch.cat((cmd[:,1:],actions[:,t+horizon:t+horizon+1]),1)
    allz=np.concatenate(latent,axis=0)
    eigen=np.linalg.eigvalsh(np.cov(allz.T)).clip(min=0)
    p=eigen/eigen.sum().clip(min=1e-12)
    rank=np.exp(-(p*np.log(np.maximum(p,1e-12))).sum())
    result=dict(n=len(selected),checkpoint=str(a.world),current_angle_deg=summary(current),
                rollout_angle_deg={h:summary(x) for h,x in errors.items()},
                persistence_angle_deg={h:summary(x) for h,x in persist.items()},
                latent_effective_rank=float(rank),latent_variance=allz.var(0).tolist())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(".pending")
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(a.output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    run(p.parse_args())

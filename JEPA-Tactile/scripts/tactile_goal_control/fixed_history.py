"""Replay held-out physical histories under eight requested rotation commands."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.precision_stock_ppo.task_math import multiply, relative_goal
from scripts.relative_touch.policy import load_policy
from scripts.spatial_tactile.models import load_student

R87=Path("runs/tactile-tracking-followup/relative-encoding/quat/step-000191.pt")
SHARDS=Path("runs/spatial-tactile-online-distillation/data/fixed")
GOALS=(("y",0),("y",45),("y",-45),("y",90),("y",-90),("y",180),("x",90),("z",90))
CONJ=(1,-1,-1,-1)


def run(checkpoints,destination,device="cuda",histories=256):
    torch.set_num_threads(2)
    paths=sorted(SHARDS.glob("*/transitions.npz"))[-3:]
    records=[]
    for path in paths:
        with np.load(path) as data:
            fields={key:data[key] for key in ("active","common","F6","F1","privileged")}
        candidates=np.flatnonzero(fields["active"][-1])
        for lane in candidates:
            records.append((path,int(lane)))
    if len(records)<histories:
        raise ValueError("Fewer than 256 complete untouched physical histories in final three shards")
    retained=records[:histories]
    models={name:(load_student(p,device)[0] if name=="oracle" else load_policy(p,device))
            for name,p in checkpoints.items()}
    sums=np.zeros((len(models),28,2))
    used=0
    with torch.inference_mode():
        for path in paths:
            lanes=[i for p,i in retained if p==path]
            if not lanes:
                continue
            with np.load(path) as data:
                arrays=[torch.as_tensor(data[k][:,lanes],device=device,dtype=torch.float)
                        for k in ("common","F6","F1","privileged")]
            common,touch,force,oracle=arrays
            for t in range(0,len(lanes),16):
                chunk=slice(t,t+16)
                c,x,f,o=(v[:,chunk] for v in arrays)
                n=x.shape[1]
                q0=c[0,:,66:70]
                identity=q0.new_tensor([1,0,0,0]).expand(n,4)
                targets=[]
                for direction,degree in GOALS:
                    axis=torch.eye(3,device=device)["xyz".index(direction)].expand(n,3)
                    targets.append(relative_goal(identity,axis,q0.new_full((n,),np.radians(degree))))
                elapsed=torch.arange(len(x),device=device).view(-1,1,1).expand(-1,n,1)/600.
                for mid,(name,model) in enumerate(models.items()):
                    action_latents=[]
                    for target in targets:
                        if name=="oracle":
                            goal=multiply(target,q0)
                            context=c.clone()
                            context[...,70:74]=goal
                            rel=multiply(o[...,35:39],(goal*goal.new_tensor(CONJ)).expand(len(o),n,4))
                            y=model.sequence(torch.cat((context,f,rel),-1),model.initial(n,device))[0]
                            action_latents.append((y[0],y[2]))
                        else:
                            state,_=model.latent(x,c[...,32:48],target.expand(len(x),n,4),elapsed)
                            action_latents.append((model.readout(state),state))
                    for j,(a,b) in enumerate(itertools.combinations(action_latents,2)):
                        sums[mid,j]+=[float((u-v).square().mean(-1).sum()) for u,v in zip(a,b)]
                used+=n*len(x)
    destination.parent.mkdir(parents=True,exist_ok=True)
    tmp=destination.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(histories=len(retained), frames=used, goals=GOALS, sources=list(checkpoints.values()),
                                   sensitivity={name:(sums[i]/used).tolist() for i,name in enumerate(models)}),indent=2))
    tmp.replace(destination)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("matrix",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--histories",type=int,default=256)
    a=p.parse_args()
    run(json.loads(a.matrix.read_text()),a.output,a.device,a.histories)

"""Collect a fixed clean-oracle R87 reference bank of actual physical histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from r87 import R87, atomic, launch, sim, Contact, load_student, observed
from scripts.relative_touch.evaluate import bank

@torch.inference_mode()
def run(a):
    torch.set_num_threads(2)
    n=a.envs
    env,vec=sim(n,a.seed,True,600)
    env.excursion_limit=.1
    actor,_=load_student(R87,env.device)
    sensor=Contact(env,{"F1"})
    a.output.mkdir(parents=True,exist_ok=True)
    total=0
    paths=[]
    for shard in range(16):
        path=a.output/f"shard-{shard:02d}.npz"
        if path.exists():
            with np.load(path) as data:
                total+=int(data["valid"].sum())
            paths.append(str(path))
            if total>=a.frames:
                break
            continue
        seed=a.seed+shard
        axes,deg,_=bank(n//4,seed)
        deg[:n//16]=0
        deg[n//16:n//8]=np.linspace(1.,7.,n//16)
        env.evaluation=(torch.as_tensor(axes,device=env.device,dtype=torch.float32),
                        torch.as_tensor(np.deg2rad(deg),device=env.device,dtype=torch.float32))
        vec.seed(seed)
        vec.reset()
        alive=torch.ones(n,device=env.device,dtype=torch.bool)
        reset=alive.clone()
        hidden=actor.initial(n,env.device)
        rows=[]
        for t in range(600):
            obs=vec.get_observations()["policy"]
            x=observed(env,obs,sensor.sample(),reset)
            action,hidden=actor.sequence(x[None],hidden)
            command=action[0][0].clamp(-1,1)
            rows.append((x.cpu().numpy(),command.cpu().numpy(),alive.cpu().numpy()))
            _,_,done,_=vec.step(command)
            reset=done.bool()
            alive=alive&~reset
            hidden=hidden.masked_fill(reset[None,:,None],0)
        obs,cmd,valid=map(np.stack,zip(*rows))
        temp=path.with_suffix(".pending")
        with temp.open("wb") as f:
            np.savez_compressed(f,observation=obs,reference=cmd,valid=valid,seed=seed,
                                half_span=((env.hand_dof_upper_limits-env.hand_dof_lower_limits)/2).cpu().numpy())
        temp.replace(path)
        total+=int(valid.sum())
        paths.append(str(path))
        print(f"Published {total} valid R87 reference frames",flush=True)
        if total>=a.frames:
            break
    if total<a.frames:
        raise RuntimeError("Insufficient published reference data")
    atomic(a.output/"complete.json",dict(frames=total,shards=paths,teacher=str(R87)))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--envs",type=int,default=512)
    p.add_argument("--frames",type=int,default=500000)
    p.add_argument("--seed",type=int,default=955721)
    launch(run,p.parse_args())

"""Frozen probe reliability with independent readout validation and cached histories."""
import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch

from scripts.active_tactile_stage1.model import degrees, matrix, symmetry
from scripts.ap_teacher.runtime import PRIOR
from scripts.progressive_masking_lewm.offline import DATA, atomic, read, write_pt, sha
from .continue_campaign import holdout, models
from .data import AP, COHORTS, episode, held_episode, labels, pools
from .evaluate import encode, errors, score
from .model import Heads, losses

BUDGETS=(200,500,1000,2000)
SEEDS=(23871,39283,57301)


def selections():
    train=[]
    validation=[]
    for i,c in enumerate(COHORTS):
        for split,n,dst in (("train",64,train),("validation",8,validation)):
            candidates=pools(split)[i]
            rng=np.random.default_rng(68021+i+(100 if split=="validation" else 0))
            groups={}
            for j in rng.permutation(len(candidates)):
                r=candidates[j]
                groups.setdefault(r["reset_seed"],[]).append(r)
            ordered=[]
            for j in range(max(map(len,groups.values()))):
                ordered.extend(g[j] for g in groups.values() if j<len(g))
            assert len(ordered)>=n,(split,c,len(ordered))
            dst.extend((c,r["path"],r["reset_seed"]) for r in ordered[:n])
    final=[]
    for i,c in enumerate(COHORTS):
        meta=read(AP/"offline"/f"{i}-01.json")
        final.extend((c,p,meta["seed"]) for p in meta["paths"])
    banks=[train,validation,final]
    for i,left in enumerate(banks):
        for right in banks[i+1:]:
            for field in (1,2):
                assert not ({row[field] for row in left}&{row[field] for row in right})
    return banks


def features(root,model,selection,split,level):
    path=root/f"{split}.pt"
    if path.exists():
        payload=torch.load(path,weights_only=True)
        assert payload["paths"]==[row[1] for row in selection]
        return payload["rows"]
    rows=[]
    for i,(cohort,path,_) in enumerate(selection):
        raw=(held_episode if split=="final" else episode)(path)
        z=encode(model,raw,level,139911+i)["context"].cpu()
        target=labels(raw)
        inc=target["incremental"]
        # Labels and latents retain the same causal tick indexing.
        assert len(z)==len(inc)
        observations=dict(f6=raw["f6"],world=raw["world"])
        from scripts.active_tactile_stage1.model import rotation
        rows.append(dict(cohort=cohort,raw=observations,z=z,labels=target,accum=rotation(raw["accum"])))
    write_pt(root/f"{split}.pt",dict(paths=[v[1] for v in selection],rows=rows))
    return rows


def validate_head(head,rows,stats,syms):
    with torch.no_grad():
        cumulative={}
        count=0
        for row in rows:
            y={k:v.cuda() for k,v in row["labels"].items()}
            z=row["z"].cuda()
            result=losses(head(z),y,torch.ones(len(z),device=z.device,dtype=torch.bool),stats,syms)
            for k,v in result.items():
                cumulative[k]=cumulative.get(k,0)+float(v)*len(z)
            count+=len(z)
    return {k:v/count for k,v in cumulative.items()}


@torch.no_grad()
def metrics(head,rows,stats,syms):
    values=[]
    for item in rows:
        p=head(item["z"].cuda())
        y={k:v.cuda() for k,v in item["labels"].items()}
        e=errors(p,y,item["accum"].cuda(),stats)
        # The common change of frame from world to palm preserves chordal distance.
        e["geometry_from_absolute"]=degrees(matrix(p["absolute"]),y["absolute"],syms)
        values.append((item["cohort"],item["raw"],e))
    return score(values)


def fit(train,val,final,stats,seed):
    torch.manual_seed(seed)
    head=Heads(True,True).cuda()
    syms=symmetry().cuda()
    opt=torch.optim.AdamW(head.parameters(),lr=.001,fused=True)
    z=torch.cat([x["z"] for x in train]).cuda()
    target={k:torch.cat([x["labels"][k] for x in train]).cuda() for k in train[0]["labels"]}
    rng=torch.Generator(device="cuda").manual_seed(16641)
    lengths=torch.tensor([len(x["z"]) for x in train],device="cuda")
    offsets=lengths.cumsum(0)-lengths
    allvalid=torch.ones(512,device="cuda",dtype=torch.bool)
    best=None
    best_state=None
    trace=[]
    fixed={}
    running={}
    for step in range(1,2001):
        lane=torch.randint(len(train),(512,),generator=rng,device="cuda")
        idx=offsets[lane]+(torch.rand(512,generator=rng,device="cuda")*lengths[lane]).long()
        terms=losses(head(z[idx]),{k:v[idx] for k,v in target.items()},allvalid,stats,syms)
        opt.zero_grad(set_to_none=True)
        sum(terms.values()).backward()
        opt.step()
        for k,v in terms.items():
            running[k]=running.get(k,0)+v.detach()
        if step%100==0:
            hold=validate_head(head,val,stats,syms)
            objective=sum(hold.values())
            trace.append(dict(step=step,training={k:float(v)/100 for k,v in running.items()},validation=hold))
            running={}
            if best is None or objective<best["objective"]:
                best=dict(step=step,objective=objective,validation=hold)
                best_state={k:v.detach().clone() for k,v in head.state_dict().items()}
        if step in BUDGETS:
            fixed[str(step)]=dict(validation=trace[-1]["validation"],final=metrics(head,final,stats,syms))
    head.load_state_dict(best_state)
    best["final"]=metrics(head,final,stats,syms)
    return dict(seed=seed,history=trace,fixed=fixed,early_selected=best)


def main(source,out,arm):
    torch.set_num_threads(2)
    started=time.time()
    stats=read(DATA/"stats.json")
    prior=torch.load(PRIOR,map_location="cpu",weights_only=True)["model"]
    splits=selections()
    root=out/"reliability"/arm
    root.mkdir(parents=True,exist_ok=True)
    atomic(root/"config.json",dict(job=os.getenv("SLURM_JOB_ID"),gpu=torch.cuda.get_device_name(),arm=arm,
         train=splits[0],validation=splits[1],final=splits[2],budgets=list(BUDGETS),
         sizes=[48,128,256],seeds=list(SEEDS),repeated_size=128,mask_quarters=[0,4]))
    for step in (2000,5000):
        model,native,_,_=models(source,arm,step,stats,prior)
        checkpoint_sha=sha(source/arm/f"step-{step:05}.pt")
        for q in (0,4):
            work=root/f"{step}-{q}"
            work.mkdir(exist_ok=True)
            manifest=work/"identity.json"
            if manifest.exists():
                assert read(manifest)["checkpoint_sha256"]==checkpoint_sha
            atomic(manifest,dict(checkpoint_sha256=checkpoint_sha,quarters=q))
            train,val,final=[features(work,model,rows,split,q) for split,rows in zip(("train","validation","final"),splits)]
            syms=symmetry().cuda()
            atomic(work/"native.json",dict(validation=metrics(native,val,stats,syms),final=metrics(native,final,stats,syms)))
            for n in (48,128,256):
                subset=[r for i,r in enumerate(train) if i%64<n//4]
                for seed in SEEDS if n==128 else SEEDS[:1]:
                    path=work/f"fit-{n}-{seed}.json"
                    if not path.exists():
                        atomic(path,fit(subset,val,final,stats,seed))
                    print(f"{arm} checkpoint={step} quarters={q} episodes={n} seed={seed}",flush=True)
    atomic(root/"complete.json",dict(arm=arm,seconds=time.time()-started))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("arm",choices=("S0","J1"))
    a=p.parse_args()
    main(a.source,a.out,a.arm)

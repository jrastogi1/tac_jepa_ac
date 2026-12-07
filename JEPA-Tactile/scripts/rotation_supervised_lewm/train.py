"""Resumable lane-parallel offline and learner-replay training."""
from concurrent.futures import ThreadPoolExecutor
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.active_tactile_stage1.data import load
from scripts.active_tactile_stage1.model import chord, rotation
from scripts.progressive_masking_lewm.offline import atomic, deadline, log, restore_rng, rng_state, write_pt
from .model import CONTEXT, SENSORS, WIDTH, sigreg

FIELDS=(*SENSORS,"action","accum","increment","position","excursion","excursion_valid","valid","reset","drop","arrived")


def episode(row):
    d=load(row["path"])
    n=row["frames"]
    assert n==len(d["valid"]) and d["reset"][0] and not d["reset"][1:].any()
    assert np.array_equal(d["previous"][1:],d["action"][:-1])
    assert not d["terminal"][:-1].any() and not d["drop"][:-1].any()
    d["drop"]=d["drop"].astype(bool)
    d["arrived"]=np.zeros(n,dtype=bool)
    d["excursion_valid"]=np.full(n,"excursion" in d)
    if "excursion" not in d:
        d["excursion"]=np.zeros(n,dtype=np.float32)
    return d


def batch(episodes, offsets, length, device):
    result={}
    for key in FIELDS:
        base=episodes[0][key]
        data=np.zeros((len(episodes),length,*base.shape[1:]),dtype=base.dtype)
        if key in ("accum","increment"):
            data[...,0]=1
        for i,(d,t) in enumerate(zip(episodes,offsets)):
            x=d[key][t:t+length]
            data[i,:len(x)]=x
        result[key]=torch.from_numpy(data).to(device)
    return result


def masked(x,keep):
    return (x*keep).sum()/keep.sum().clamp_min(1)


def physical(model,z,b,valid,failure,failure_valid):
    r=model.decode(z)
    accum=masked(chord(r["accum"],rotation(b["accum"]))/8,valid & ~b["reset"])
    step=8*math.sin(math.radians(5))**2
    inc=masked(chord(r["increment"],rotation(b["increment"]))/step,valid & ~b["reset"])
    xyz=masked((r["position"]-model.encoder.norm("position",b["position"])).square().mean(-1),valid)
    excursion=masked((r["excursion"]-b["excursion"]/.1).square(),valid & b["excursion_valid"])
    outcome=masked(F.binary_cross_entropy_with_logits(r["fail"],failure.float(),reduction="none",
                   pos_weight=z.new_tensor(20.)),failure_valid)
    return 2*inc+5*accum+xyz+excursion+outcome


def windows(data):
    return data.unfold(1,CONTEXT,1).transpose(-1,-2).contiguous() if data.ndim==3 else data.unfold(1,CONTEXT,1)


def loss(model,dynamics,z,b,carry,step):
    h,a,v=carry
    history=torch.cat((h,z),1)
    commands=torch.cat((a,b["action"]),1)
    validity=torch.cat((v,b["valid"]),1)
    zw,aw,vw=(windows(x) for x in (history,commands,validity))
    # Context ending at t−1 predicts the observation at t. The last
    # additional context supports failure supervision after the last action.
    predicted=dynamics(zw,aw,vw)
    prediction,after=predicted[:,:-1],predicted[:,1:]
    transition=b["valid"] & ~b["reset"] & vw[:,:-1,-1]
    mse=masked((prediction-z).square().mean(-1),transition)
    encoded=physical(model,z,b,b["valid"],b["arrived"],b["valid"] & ~b["reset"])
    onestep=physical(model,prediction,b,transition,b["arrived"],transition)
    terminal=masked(F.binary_cross_entropy_with_logits(model.heads["fail"](after).squeeze(-1),
                    torch.ones_like(b["excursion"]), reduction="none"),b["drop"])
    reg=sigreg(z,b["valid"])
    total=mse+.1*reg+encoded+onestep+terminal
    values=dict(latent=mse,sigreg=reg,encoded=encoded,predicted=onestep,terminal=terminal)
    if step>1000:
        horizon=16 if step>5000 else 8
        length=z.shape[1]
        horizon=min(horizon,length-2)
        if horizon>=2:
            # Anchor cycles through the chunk without relabeling the reset.
            anchor=step % (length-horizon)
            actions=b["action"][:,anchor:anchor+horizon]
            rolled=model.imagine(zw[:,anchor+1],aw[:,anchor+1,:-1],vw[:,anchor+1],actions,recompute=True)
            sl=slice(anchor+2,anchor+1+horizon)
            target={k:x[:,sl] for k,x in b.items() if k not in SENSORS}
            keep=b["valid"][:,sl] & b["valid"][:,anchor,None]
            predicted_future=rolled[:,1:]
            # A missing terminal observation is excluded from state losses,
            # with its observed failure trained against the imagined arrival.
            drops=b["drop"][:,anchor+1:anchor+horizon]
            future_physics=physical(model,predicted_future,target,keep,drops,keep|drops)
            future_latent=masked((predicted_future-z[:,sl]).square().mean(-1),keep)
            ramp=min(1.,(step-1000)/1000)
            total=total+.5*ramp*(future_physics+future_latent)
            values.update(multistep_physical=future_physics,multistep_latent=future_latent)
    updated=(history[:,-CONTEXT:].detach(),commands[:,-CONTEXT:],validity[:,-CONTEXT:])
    return total,values,updated


def fit(model,rows,out,updates,*,lanes=16,chunk=32,validate=None,overfit=False,phase=0,
        load_episode=episode, objective_step=None):
    out.mkdir(parents=True,exist_ok=True)
    path=out/"latest.pt"
    device=next(model.parameters()).device
    optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4,fused=device.type=="cuda")
    rng=np.random.default_rng(219012+phase)
    index=[None]*lanes
    offset=[0]*lanes
    hidden=model.encoder.initial(lanes)
    carry=(hidden.new_zeros(lanes,CONTEXT,WIDTH),hidden.new_zeros(lanes,CONTEXT,16),
           torch.zeros(lanes,CONTEXT,dtype=torch.bool,device=device))
    best=best_latent=float("inf")
    start=0
    if path.exists():
        state=torch.load(path,map_location=device,weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        restore_rng(state["rng"])
        rng.bit_generator.state=state["sampler"]
        start,index,offset,hidden,carry,best,best_latent=(state[k] for k in
            ("step","rows","offset","hidden","carry","best","best_latent"))
    pair=device.type=="cuda" and torch.cuda.device_count()==2
    encoder=torch.nn.DataParallel(model.encoder,[0,1]) if pair else model.encoder
    dyn=torch.nn.DataParallel(model.dynamics,[0,1]) if pair else model.dynamics
    model.train()

    def save(step):
        write_pt(path,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                           rng=rng_state(),sampler=rng.bit_generator.state,step=step,
                           rows=index,offset=offset,hidden=hidden,carry=carry,best=best,best_latent=best_latent))

    def select():
        if isinstance(rows[0],tuple):
            prob,pools=zip(*rows)
            pool=pools[int(rng.choice(len(pools),p=prob))]
            return pool[int(rng.integers(len(pool)))]
        return rows[int(rng.integers(len(rows)))]

    t0=time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as pool:
        data=[load_episode(r) if r else None for r in index]
        for step in range(start+1,updates+1):
            if deadline():
                save(step-1)
                raise SystemExit(75)
            replace=[i for i,d in enumerate(data) if d is None or offset[i]>=len(d["valid"])]
            jobs={}
            for i in replace:
                if not overfit or data[i] is None:
                    index[i]=select()
                    jobs[i]=pool.submit(load_episode,index[i])
                offset[i]=0
                hidden[i]=0
                carry[2][i]=False
            for i,future in jobs.items():
                data[i]=future.result()
            b=batch(data,offset,chunk,device)
            z,hidden=encoder(*(b[k] for k in SENSORS),hidden)
            total,values,carry=loss(model,dyn,z,b,carry,objective_step if objective_step is not None else (step if not phase else 25000))
            warm=min(500,max(1,updates//5))
            lr=1e-4 if phase else min(step/warm,1.)*(3e-5+2.7e-4*.5*(1+math.cos(
                    math.pi*max(0,step-warm)/max(1,updates-warm))))
            optimizer.param_groups[0]["lr"]=lr
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            hidden=hidden.detach()
            offset=[o+chunk for o in offset]
            if step==1 or step%100==0 or step==updates:
                log(out/"loss.jsonl",dict(update=step,seconds=time.monotonic()-t0,total=float(total.detach()),
                    grad=float(norm),lr=lr,peak_vram=[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())],
                    **{k:float(v.detach()) for k,v in values.items()}))
            if validate and (step%1000==0 or step==updates):
                score=validate(model,step)
                model.train()
                if score["selection"]<best:
                    best=score["selection"]
                    write_pt(out/"best.pt",dict(model=model.state_dict(),step=step,score=score))
                if score["latent_mse"]<best_latent:
                    best_latent=score["latent_mse"]
                    write_pt(out/"best-latent.pt",dict(model=model.state_dict(),step=step,score=score))
            if step%100==0 or step==updates:
                save(step)
    atomic(out/"complete.json",dict(updates=updates))

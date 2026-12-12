"""Frozen causal feature extraction, matched probes and held-out scoring."""
import math
import torch

from scripts.active_tactile_stage1.model import degrees, matrix, rotation, symmetry
from scripts.progressive_masking_lewm.offline import atomic, read
from scripts.reorientation_diagnostics.probe import columns
from .data import AP, COHORTS, banks, episode, held_episode, labels, pools, tensor_batch
from .model import Heads, jepa, losses, masks


@torch.inference_mode()
def encode(model,data,level,seed,predictor=None,ema=None):
    device=next(model.parameters()).device
    branches={"context":[]}
    if ema is not None:
        branches["ema"]=[]
    if predictor is not None:
        branches["predicted"]=[]
    states=[None,None]
    mask=masks([seed],[level],device)
    full=masks([seed],[0],device)
    for start in range(0,len(data["world"]),64):
        n=min(64,len(data["world"])-start)
        batch,_=tensor_batch([data],[start],n,device)
        kin=torch.cat([batch[k] for k in ("joint_pos","joint_vel","previous")],-1)
        args=(batch["rgb"],batch["f6"],kin)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            z,states[0]=model(*args,mask,states[0])
            branches["context"].append(z[0].float())
            if ema is not None:
                target,states[1]=ema(*args,full,states[1])
                branches["ema"].append(target[0].float())
            if predictor is not None:
                branches["predicted"].append(predictor(z)[0].float())
    return {k:torch.cat(v) for k,v in branches.items()}


def rank(z):
    centered=z-z.mean(0)
    eig=torch.linalg.eigvalsh(centered.T@centered/max(len(z),1)).clamp_min(0)
    p=eig/eig.sum().clamp_min(1e-12)
    effective=float((-p*p.clamp_min(1e-12).log()).sum().exp()) if eig.sum()>0 else 0
    return dict(rank=effective,variance=centered.square().mean(0).tolist(),
                variance_spectrum=p.flip(0).tolist(),singular_values=(eig.flip(0)*len(z)).sqrt().tolist())


def summary(x):
    if not len(x):
        return None
    return dict(n=len(x),mean=float(x.mean()),median=float(x.quantile(.5)),p90=float(x.quantile(.9)),
                rmse=float(x.square().mean().sqrt()),within={str(k):float((x<=k).float().mean()) for k in (5,10,20)})


def errors(out,truth,accum,stats):
    sym=symmetry().cuda()
    r=matrix(out["absolute"])
    relative=r@r[:1].transpose(-1,-2)
    result=dict(absolute=degrees(r,truth["absolute"]), geometry=degrees(matrix(out["geometry"]),truth["geometry"],sym),
                accumulated=degrees(relative,accum), incremental=degrees(matrix(out["incremental"]),truth["incremental"]),
                identity_accumulated=degrees(torch.eye(3,device="cuda"),accum),
                zero_incremental=degrees(torch.eye(3,device="cuda"),truth["incremental"]))
    for k,factor in (("position",1000),("angular",1),("linear",1)):
        if k in out:
            x=out[k]
            scale=x.new_tensor(stats.get(k,{}).get("std",[1]*3)).clamp_min(1e-4)
            x=x*scale
            if k=="position":
                x=x+x.new_tensor(stats[k]["mean"])
            result[k]=(x-truth[k]).norm(dim=-1)*factor
    return result


def score(rows):
    all_values={}
    for cohort,raw,e in rows:
        contact=(raw["f6"]!=0).reshape(len(raw["f6"]),96,6).any(-1)
        transition=torch.cat((torch.zeros(1,dtype=torch.bool), (contact[1:]!=contact[:-1]).any(-1))).cuda()
        for key,val in e.items():
            for label,x in (("all",val),(cohort,val),("contact_transition",val[transition])):
                all_values.setdefault(label,{}).setdefault(key,[]).append(x)
            for tick in (0,8,16,32,64,128,256,"final"):
                if tick=="final" or tick<len(val):
                    all_values.setdefault(str(tick),{}).setdefault(key,[]).append(val[-1 if tick=="final" else tick].reshape(1))
    return {label:{k:summary(torch.cat(v)) for k,v in fields.items()} for label,fields in all_values.items()}


@torch.no_grad()
def validate(root,step,model,heads,predictor,ema,stats):
    rows=[]
    quality=[]
    for c,pool in zip(COHORTS,pools("validation")):
        for i,row in enumerate(pool[:2]):
            raw=episode(row["path"])
            z=encode(model,raw,0,31337+i,predictor,ema)
            truth=labels({k:v.cuda() for k,v in raw.items()})
            if heads is not None:
                rows.append((c,raw,errors(heads(z["context"]),truth,rotation(raw["accum"].cuda()),stats)))
            if ema is not None:
                quality.append(z)
    result={"native_heads":score(rows)}
    if quality:
        a,b=[torch.cat([q[k] for q in quality]) for k in ("predicted","ema")]
        m,s=jepa(a,b,torch.ones(len(a),dtype=torch.bool,device=a.device))
        result.update(matched=float(m),shuffled=float(s),context=rank(torch.cat([x["context"] for x in quality])))
    atomic(root/f"validation-{step:05}.json",result)


def evaluate(root,step,model,predictor,ema,stats):
    train,test=banks()
    references={}
    for i in range(4):
        d=torch.load(AP/"offline"/f"{i}-00.pt",weights_only=True)
        for k,j in (("geometry",2),("accumulated",3),("incremental",4)):
            references.setdefault(k,[]).append(d["error"][:,j].cuda())
    result={"mask_protocol":"integer-quarters-v2","ap_teacher_same_episodes":{k:summary(torch.cat(v)) for k,v in references.items()},"conditions":{}}
    sym=symmetry().cuda()
    full_ema={}
    for level in range(5):
        def collect(selection,held):
            result=[]
            for i,(c,path,_) in enumerate(selection):
                raw=held_episode(path) if held else episode(path)
                f=encode(model,raw,level,79878+i,predictor,ema if path not in full_ema else None)
                if ema is not None:
                    if "ema" in f:
                        full_ema[path]=f["ema"]
                    else:
                        f["ema"]=full_ema[path]
                y=labels({k:v.cuda() for k,v in raw.items()})
                result.append((c,raw,{k:v.clone() for k,v in f.items()},y))
            return result
        train_data=collect(train,False)
        test_data=collect(test,True)
        conditions={}
        for branch in train_data[0][2]:
            if branch=="ema" and level:
                conditions[branch]=result["conditions"]["0"][branch]
                continue
            x=torch.cat([r[2][branch] for r in train_data])
            truth={k:torch.cat([r[3][k] for r in train_data]) for k in train_data[0][3]}
            tests=torch.cat([r[2][branch] for r in test_data])
            group={"diagnostics":rank(tests)}
            if branch=="predicted":
                target=torch.cat([r[2]["ema"] for r in test_data])
                measured=jepa(tests,target,torch.ones(len(tests),dtype=torch.bool,device=tests.device))
                group.update(matched=float(measured[0]),shuffled=float(measured[1]))
            for nonlinear in (False,True):
                torch.manual_seed(23871)
                probe=Heads(nonlinear,True).cuda()
                optimizer=torch.optim.AdamW(probe.parameters(),lr=.001,fused=True)
                gen=torch.Generator(device="cuda").manual_seed(23451)
                for _ in range(200):
                    indices=torch.randint(len(x),(512,),device="cuda",generator=gen)
                    loss=sum(losses(probe(x[indices]),{k:v[indices] for k,v in truth.items()},
                                    torch.ones(512,device="cuda",dtype=torch.bool),stats,sym).values())
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                with torch.no_grad():
                    rows=[(c,raw,errors(probe(features[branch]),y,rotation(raw["accum"].cuda()),stats))
                          for c,raw,features,y in test_data]
                    group["mlp" if nonlinear else "linear"]=score(rows)
            conditions[branch]=group
        result["conditions"][format(level/4,"g")]=conditions
        atomic(root/f"probes-{step:05}.json",result)
        print(f"probes step={step} mask={level}",flush=True)

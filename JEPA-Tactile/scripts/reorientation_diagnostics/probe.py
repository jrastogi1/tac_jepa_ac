"""Small paired-observation and privileged-dynamics probes for R-LeWM."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.progressive_masking_lewm.offline import DATA, atomic, log, read, write_pt
from scripts.active_tactile_stage1.data import load
from scripts.active_tactile_stage1.model import Teacher, chord, degrees, matrix, mlp, rotation, symmetry

DIVERSE=Path("/fs/nexus-scratch/shane10j/rotation-supervised-lewm/diverse-manifest.json")


def columns(r):
    return r[..., :2].transpose(-1,-2).flatten(-2)


def row_samples(row, seed, lag, count, include_images):
    episode=load(row["path"])
    rng=np.random.default_rng(seed)
    n=len(episode["world"])
    if n<=lag+2:
        return None
    q=rotation(torch.from_numpy(episode["world"])).numpy()
    time0=np.arange(n-lag)
    time1=time0+lag
    relative=q[time1] @ q[time0].transpose(0,2,1)
    motion=np.rad2deg(np.arccos(np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1)))
    samples=[rng.choice(time0,min(count//2,len(time0)),replace=False)]
    for lo,hi in [(1,5),(5,15),(15,45),(45,180.001)]:
        ids=time0[(motion>=lo)&(motion<hi)]
        if len(ids):
            samples.append(rng.choice(ids,min(max(1,count//4),len(ids)),replace=False))
    idx=np.unique(np.concatenate(samples))
    end=idx+lag
    starts=np.stack((idx,end),1)
    kin=np.concatenate([episode[k][starts] for k in ("joint_pos","joint_vel","previous")],-1)
    output=dict(kin=kin,touch=episode["f6"][starts],pose=q[starts],relative=relative[idx],
                lag=np.full(len(idx),lag,np.float32),episode=np.full(len(idx),row["reset_seed"]),
                position=episode["position"][starts],
                action=episode["action"][idx[:,None]+np.arange(8)] if lag>=8 else None)
    if include_images:
        output["rgb"]=episode["rgb"][starts]
    else:
        # This model is explicitly privileged. The previous physical pose
        # already exists at t and makes angular changes observable.
        prev=np.maximum(idx-1,0)
        output["state"]=np.concatenate((q[idx].reshape(-1,9),q[prev].reshape(-1,9),
             episode["position"][idx],episode["position"][idx]-episode["position"][prev],
             kin[:,0],episode["f6"][idx].astype(np.float32)),1)
    return output


def dataset(rows,seed,lags,include_images,count):
    # Assign a single lag per episode and split entirely by reset seed.
    args=[(r,seed+i,lags[i%len(lags)],count,include_images) for i,r in enumerate(rows)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        pieces=[d for d in pool.map(lambda a:row_samples(*a),args) if d]
    return {k:torch.from_numpy(np.concatenate([d[k] for d in pieces])) for k in pieces[0] if pieces[0][k] is not None}


class PoseProbe(nn.Module):
    def __init__(self, stats, paired):
        super().__init__()
        teacher=Teacher(stats,reconstruct=False)
        self.paired=paired
        self.visual=teacher.visual.to(memory_format=torch.channels_last)
        self.touch=teacher.touch
        self.hand=teacher.proprio
        self.project=nn.Sequential(nn.Linear(448,256),nn.LayerNorm(256),nn.SiLU())
        self.pose=mlp(256,256,6)
        self.relative=mlp(769,512,256,6) if paired else None
        for k in ("rgb","f6"):
            self.register_buffer(k+"_mean",getattr(teacher,k+"_mean"))
            self.register_buffer(k+"_std",getattr(teacher,k+"_std"))
        self.register_buffer("kin_mean",torch.cat([getattr(teacher,k+"_mean") for k in ("joint_pos","joint_vel","previous")]))
        self.register_buffer("kin_std",torch.cat([getattr(teacher,k+"_std") for k in ("joint_pos","joint_vel","previous")]))
        for head in (self.pose,self.relative):
            if head is not None:
                with torch.no_grad():
                    head[-1].bias.copy_(torch.tensor([1.,0.,0.,0.,1.,0.]))

    def features(self,rgb,touch,kin):
        x=((rgb.float()/255-self.rgb_mean)/self.rgb_std).reshape(-1,128,128,3).permute(0,3,1,2)
        vision=self.visual(x.contiguous(memory_format=torch.channels_last)).reshape(*rgb.shape[:-4],256)
        tactile=self.touch((touch.float()-self.f6_mean)/self.f6_std)
        hand=self.hand((kin-self.kin_mean)/self.kin_std)
        return self.project(torch.cat((vision,tactile,hand),-1))

    def forward(self,b,shuffle=False):
        rgb=b["rgb"].roll(1,0) if shuffle else b["rgb"]
        z=self.features(rgb,b["touch"],b["kin"])
        pose=self.pose(z).float()
        if self.relative is None:
            r=matrix(pose)
            rel=r[:,1] @ r[:,0].transpose(-1,-2)
            return pose, rel, None
        first,last=z.unbind(1)
        delta=self.relative(torch.cat((first,last,last-first,b["lag"][:,None]/128),-1)).float()
        return pose,matrix(delta),delta


class Oracle(nn.Module):
    def __init__(self, train):
        super().__init__()
        self.register_buffer("mean",train["state"].mean(0))
        self.register_buffer("std",train["state"].std(0).clamp_min(.01))
        self.predict=mlp(train["state"].shape[1]+128,512,256,128,6)
        with torch.no_grad():
            self.predict[-1].bias.copy_(torch.tensor([1.,0,0,0,1,0]))

    def forward(self,b,shuffle=False):
        command=b["action"].roll(1,0) if shuffle else b["action"]
        prediction=self.predict(torch.cat(((b["state"]-self.mean)/self.std,command.flatten(1)),-1)).float()
        return None,matrix(prediction),prediction


def sample(data,ids,device):
    return {k:v[ids].to(device) for k,v in data.items() if k!="episode"}


def update(model,b,kind):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        pose,rel,raw=model(b)
    target=b["relative"]
    if kind=="absolute":
        return (pose-columns(b["pose"])).square().mean()+.5*chord(matrix(pose),b["pose"]).mean()/8
    scale=.08 if kind=="oracle" else .25
    loss=F.smooth_l1_loss((raw-columns(target))/scale,torch.zeros_like(raw))
    loss=loss+.5*chord(rel,target).mean()
    if pose is not None:
        loss=loss+.25*F.mse_loss(pose,columns(b["pose"]))
    return loss


@torch.no_grad()
def evaluate(model,data,kind,device):
    model.eval()
    errors=[]; amounts=[]; shuffle=[]; sym_errors=[]; world=[]
    for start in range(0,len(data["relative"]),48):
        b=sample(data,slice(start,start+48),device)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.device(device).type=="cuda"):
            pose,rel,_=model(b)
            _,wrong,_=model(b,shuffle=True)
        truth=b["relative"]
        errors.extend(degrees(rel,truth).tolist())
        amounts.extend(degrees(torch.eye(3,device=device),truth).tolist())
        shuffle.extend(degrees(wrong,truth).tolist())
        if pose is not None:
            result=matrix(pose)
            world.extend(degrees(result,b["pose"]).flatten().tolist())
            sym_errors.extend(degrees(result,b["pose"],symmetry().to(device)).flatten().tolist())
    x,y,s=np.asarray(errors),np.asarray(amounts),np.asarray(shuffle)
    groups={}
    for k,keep in {"all":np.ones(len(x),bool),"moving":y>=5,"large":y>=30,"quiet":y<1,
                   **{f"lag_{h}":data["lag"].numpy()==h for h in sorted(set(data["lag"].tolist()))}}.items():
        if keep.any():
            groups[k]=dict(n=int(keep.sum()),mean=float(x[keep].mean()),median=float(np.median(x[keep])),
                           p90=float(np.quantile(x[keep],.9)),within_5=float((x[keep]<=5).mean()),
                           persistence=float(y[keep].mean()),shuffled=float(s[keep].mean()))
    if world:
        groups["absolute"]=dict(mean=float(np.mean(world)),median=float(np.median(world)),
                                  symmetry_mean=float(np.mean(sym_errors)))
    return groups


def main(args):
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.manual_seed(54221122)
    rng=np.random.default_rng(54122451)
    train=read(DATA/"train-split.json")
    validation=read(DATA/"validation-split.json")
    if args.diverse and args.kind=="absolute":
        additional=read(DIVERSE)
        train=list(rng.choice(train,280,replace=False))+list(rng.choice(additional["train"],240,replace=False))
        validation=list(rng.choice(validation,64,replace=False))+additional["validation"]
        rng.shuffle(train)
        rng.shuffle(validation)
        lags=(8,32,128)
    elif args.kind=="oracle":
        additional=read(DIVERSE)
        train=additional["train"]+list(rng.choice(train,160,replace=False))
        validation=additional["validation"]+list(rng.choice(validation,48,replace=False))
        lags=(8,)
    else:
        train=list(rng.choice(train,320,replace=False))
        validation=list(rng.choice(validation,96,replace=False))
        lags=(8,32,128)
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    atomic(out/"design.json",dict(kind=args.kind,train=[r["episode"] for r in train],
                                  validation=[r["episode"] for r in validation],lags=lags,
                                  train_groups=dict(Counter(r["group"] for r in train))))
    begin=time.monotonic()
    xy=dataset(train,121,lags,args.kind!="oracle",18 if args.diverse else 28)
    test=dataset(validation,750,lags,args.kind!="oracle",24)
    print(f"{len(xy['relative'])} train and {len(test['relative'])} validation pairs in {time.monotonic()-begin:.1f}s",flush=True)
    device="cuda:0"
    model=Oracle(xy) if args.kind=="oracle" else PoseProbe(read(DATA/"stats.json"),args.kind=="relative")
    if args.prior:
        state=torch.load(args.prior,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"])
    model.to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=1.5e-4 if args.prior else 3e-4,fused=True,weight_decay=1e-4)
    rng=torch.Generator().manual_seed(93112)
    # Keep a meaningful fraction of moving pairs in every minibatch.
    moved=degrees(torch.eye(3),xy["relative"])>=5
    groups=[torch.where(moved)[0],torch.where(~moved)[0]]
    best=float("inf")
    for step in range(1,args.updates+1):
        model.train()
        b=min(96, len(xy["relative"]))
        ids=torch.cat([g[torch.randint(len(g),(b//2,),generator=rng)] for g in groups if len(g)])
        x=sample(xy,ids,device)
        loss=update(model,x,args.kind)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
        optim.step()
        if step==1 or step%100==0 or step==args.updates:
            log(out/"loss.jsonl",dict(step=step,loss=float(loss.detach()),seconds=time.monotonic()-begin))
        if step%200==0 or step==args.updates:
            evaluation=evaluate(model,test,args.kind,device)
            atomic(out/f"validation-{step:04}.json",evaluation)
            score=evaluation["moving"]["mean"]
            if score<best:
                best=score
                write_pt(out/"best.pt",dict(model=model.state_dict(),step=step,results=evaluation))
    state=torch.load(out/"best.pt",weights_only=True,map_location="cpu")
    atomic(out/"complete.json",dict(step=state["step"],results=state["results"],seconds=time.monotonic()-begin))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("kind",choices=("absolute","relative","oracle"))
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--updates",type=int,default=800)
    parser.add_argument("--diverse",action="store_true")
    parser.add_argument("--prior",type=Path)
    main(parser.parse_args())

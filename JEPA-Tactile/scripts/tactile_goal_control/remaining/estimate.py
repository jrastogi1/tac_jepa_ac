"""Supervise hand configuration and SO(3) displacement from causal tactile histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def product(a,b):
    a,b=torch.broadcast_tensors(a,b)
    aw,av=a[...,:1],a[...,1:]
    bw,bv=b[...,:1],b[...,1:]
    return torch.cat((aw*bw-(av*bv).sum(-1,keepdim=True),aw*bv+bw*av+torch.cross(av,bv,dim=-1)),-1)


def inv(q):
    return q*q.new_tensor([1,-1,-1,-1])


def identity(x):
    q=x.new_zeros(*x.shape[:-1],4)
    q[...,0]=1
    return q


def exponential(x):
    half=x.norm(dim=-1,keepdim=True)*.5
    return torch.cat((half.cos(),.5*torch.sinc(half/torch.pi)*x),-1)


def qloss(a,b):
    return torch.minimum((a-b).square().sum(-1),(a+b).square().sum(-1))


class Hand(nn.Module):
    def __init__(self,touch):
        super().__init__()
        self.touch=touch
        self.encode=nn.Sequential(nn.Linear(592 if touch else 16,128),nn.SiLU())
        self.gru=nn.GRU(128,256)
        self.out=nn.Linear(256,32)

    def forward(self,touch,command,h=None):
        x=torch.cat((touch,command),-1) if self.touch else command
        hiddens,h=self.gru(self.encode(x),h)
        return self.out(hiddens),h


class Rotation(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.encode=nn.Sequential(nn.Linear(592+(32 if mode in ("estimated-hand","true-hand") else 0),128),nn.SiLU())
        self.gru=nn.GRU(128,256)
        self.out=nn.Linear(256,4) if mode=="direct" else nn.Sequential(nn.Linear(260,64),nn.SiLU(),nn.Linear(64,3))
        if mode!="direct":
            nn.init.zeros_(self.out[-1].weight)
            nn.init.zeros_(self.out[-1].bias)

    def forward(self,touch,command,hand=None,h=None,start=None):
        x=torch.cat((touch,command,hand),-1) if hand is not None else torch.cat((touch,command),-1)
        states,h=self.gru(self.encode(x),h)
        if self.mode=="direct":
            return F.normalize(self.out(states)+identity(states),dim=-1),None,h
        q=identity(states[0]) if start is None else start
        rotations,increments=[],[]
        for state in states:
            delta=exponential(self.out(torch.cat((state,q),-1)))
            q=F.normalize(product(delta,q),dim=-1)
            increments.append(delta)
            rotations.append(q)
        return torch.stack(rotations),torch.stack(increments),h


class OnlineEstimator:
    def __init__(self,path,full):
        package=torch.load(path,map_location=full.device,weights_only=True)
        self.hand_net=Hand(True).to(full.device).eval()
        self.hand_net.load_state_dict(package["hand"])
        self.rotation_net=Rotation("estimated-hand").to(full.device).eval()
        self.rotation_net.load_state_dict(package["rotation"])
        self.hand_h=self.rot_h=None
        self.pose=identity(full)

    def step(self,touch,command,reset):
        if self.hand_h is not None:
            self.hand_h=self.hand_h.masked_fill(reset[None,:,None],0)
            self.rot_h=self.rot_h.masked_fill(reset[None,:,None],0)
        self.pose=torch.where(reset[:,None],identity(touch),self.pose)
        hand,self.hand_h=self.hand_net(touch[None],command[None],self.hand_h)
        rotation,_,self.rot_h=self.rotation_net(touch[None],command[None],hand,self.rot_h,self.pose)
        self.pose=torch.where(reset[:,None],identity(touch),rotation[0])
        return hand[0],self.pose


class Corpus:
    def __init__(self,extra):
        motion=Path("runs/tactile-motion-tracking-and-control/corpus-full/F6")
        fixed=Path("runs/spatial-tactile-online-distillation/data/fixed")
        sources=[*(motion/f"shard-{i:03d}"/"observations.npz" for i in (100,101,102)),
                 *(fixed/f"shard-{i:03d}"/"transitions.npz" for i in (0,1,2)),*extra]
        self.rows=[]
        self.paths=[]
        self.lower=self.upper=None
        self.finger_group=None
        for path in sources:
            with np.load(path) as z:
                if "touch" in z:
                    data=[z[k] for k in ("touch","command","hand","rotation","active")]
                    self.lower,self.upper=z["lower"],z["upper"]
                    self.velocity_scale=float(z["velocity_scale"])
                    self.finger_group=z["finger_group"]
                else:
                    x=z["common"].astype(np.float32)
                    if path.name=="observations.npz":
                        with np.load(path.with_name("supervision.npz")) as sup:
                            q=sup["q"]
                    else:
                        q=z["state"][...,:4]
                    data=[z["F6"],x[...,32:48],x[...,:32],q,z["active"]]
                lanes=np.arange(data[-1].shape[1])
                if len(lanes)<8 or tuple(data[0].shape[:2])!=tuple(data[-1].shape):
                    raise ValueError(f"Incompatible episode bank {path}")
                self.rows.append(data)
                self.paths.append(str(path))
        if self.lower is None:
            with np.load(sources[3]) as z:
                self.lower,self.upper=z["lo"][0],z["hi"][0]
            self.velocity_scale=.2

    def batch(self,rng,length,device,holdout=False,full_prefix=False,source=None,persistent=False):
        choices=[]
        for i,(_,_,_,_,active) in enumerate(self.rows):
            if source is not None and source!=i:
                continue
            n=active.shape[1]
            split=n//5
            lanes=np.arange(split) if holdout else np.arange(split,n)
            limit=active[:,lanes].sum(0)
            if (limit>=length).any():
                choices.append((i,lanes[limit>=length],limit[limit>=length]))
        if not choices:
            return None
        i,pool,limits=choices[rng.integers(len(choices))]
        touch,cmd,joint,q,active=self.rows[i]
        if persistent:
            # Run a causal prefix from the original reset before recording the
            # next truncated gradient window. No labels enter the state.
            shared=int(rng.integers(0,min(256,int(np.median(limits)-length))+1))
            pool=pool[limits>=length+shared]
            lanes=rng.choice(pool,1024//length)
            starts=np.full(len(lanes),shared)
        else:
            lanes=rng.choice(pool,1024//length)
            limit=active[:,lanes].sum(0)-length
            starts=(rng.random(len(lanes))*(limit+1)).astype(int)
            if full_prefix:
                starts*=0
        idx=starts+np.arange(length)[:,None]
        tensors=[torch.as_tensor(v[idx,lanes].astype(np.float32),device=device) for v in (touch,cmd,joint,q)]
        q0=torch.as_tensor(q[0,lanes],device=device)
        anchor=torch.as_tensor(q[np.maximum(starts-1,0),lanes],device=device)
        burn=None
        if persistent and shared:
            burn=tuple(torch.as_tensor(v[:shared,lanes].astype(np.float32),device=device) for v in (touch,cmd,joint))
        return (*tensors,product(tensors[-1],inv(q0)),product(anchor,inv(q0)),burn)


@torch.no_grad()
def evaluate(model,hand,a,corpus,device):
    rng=np.random.default_rng(a.seed+381)
    scores={}
    span=torch.tensor((corpus.upper-corpus.lower)/2,device=device)
    for source,path in enumerate(corpus.paths):
        values=[]
        for _ in range(8):
            batch=corpus.batch(rng,a.length,device,holdout=True,full_prefix=True,source=source)
            if batch is None:
                break
            t,c,j,q,target,_,_=batch
            est=None if hand is None else hand(t,c)[0]
            if a.arm in ("command","touch","last","filter","actuator"):
                pred=predict_hand(a.arm,model,t,c,span,corpus.velocity_scale)
                pos=((pred[...,:16]-j[...,:16])*span).square()
                vel=((pred[...,16:]-j[...,16:])/corpus.velocity_scale).square()
                contact=t.reshape(*t.shape[:2],-1,4)[...,3].bool().any(-1)
                changes=torch.cat((contact[:1],contact[1:]!=contact[:-1]))
                values.append(dict(joint_rad=pos.mean().sqrt().item(),
                                   joint_deg=pos.mean().sqrt().rad2deg().item(),
                                   finger_rad={label:pos[...,corpus.finger_group==idx].mean().sqrt().item()
                                               for idx,label in enumerate(("index","middle","ring","thumb"))}
                                   if corpus.finger_group is not None else None,
                                   velocity_rad_s=vel.mean().sqrt().item(),
                                   in_contact=pos[contact].mean().sqrt().item() if contact.any() else None,
                                   contact_transitions=pos[changes].mean().sqrt().item() if changes.any() else None,
                                   elapsed_quarters=[x.mean().sqrt().item() for x in pos.chunk(4)]))
            else:
                rotation=model(t,c,j if a.arm=="true-hand" else est)[0]
                angular=2*torch.acos((rotation*target).sum(-1).abs().clamp(0,1)).rad2deg()
                values.append(dict(mean_deg=angular.mean().item(),endpoint_deg=angular[-1].mean().item()))
        scores[path]=values or {"insufficient_heldout_trajectories":True}
    return scores


def predict_hand(arm,model,t,c,span,velocity_scale):
    if arm in ("command","touch"):
        return model(t,c)[0]
    x=c[0]
    rows=[]
    for target in c:
        if arm=="last":
            x=target
        elif arm=="filter":
            x=.8*x+.2*target
        else:
            x=x+model(torch.cat((x,target),-1)).tanh()*.1
        rows.append(x)
    q=torch.stack(rows)
    vel=torch.cat((torch.zeros_like(q[:1]),(q[1:]-q[:-1])*span*(30*velocity_scale)))
    return torch.cat((q,vel),-1)


def atomic(path,value):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False))
    tmp.replace(path)


def run(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    device="cuda"
    rng=np.random.default_rng(a.seed)
    train_hand=a.arm in ("command","touch","last","filter","actuator")
    corpus=Corpus(a.corpus)
    span=torch.as_tensor((corpus.upper-corpus.lower)/2,device=device)
    if a.arm=="actuator":
        model=nn.Linear(32,16).to(device)
    elif train_hand:
        model=Hand(a.arm=="touch").to(device)
    else:
        model=Rotation(a.arm).to(device)
    hand=None
    if a.arm=="estimated-hand":
        hand=Hand(True).to(device).eval()
        hand.load_state_dict(torch.load(a.hand,map_location=device,weights_only=True)["model"])
    opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    a.output.mkdir(parents=True,exist_ok=True)
    checkpoint=a.output/"latest.pt"
    start=0
    if checkpoint.is_file():
        state=torch.load(checkpoint,map_location=device,weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start=state["updates"]
        rng.bit_generator.state=state["rng"]
    def promising(step):
        if a.updates!=25000 or a.length!=64 or a.arm not in ("recursive","estimated-hand"):
            return False
        def endpoints(n):
            report=json.loads((a.output/f"heldout-{n}.json").read_text())
            return [row["endpoint_deg"] for block in report.values() if isinstance(block,list) for row in block]
        before,after=endpoints(10000),endpoints(step)
        return bool(before and after and np.mean(after)<=10. and np.mean(after)<.8*np.mean(before))
    planned=a.updates
    extension=a.output/"extension.json"
    if extension.exists() and json.loads(extension.read_text())["extend"]:
        planned=50000
    step=start
    while step<planned:
        step+=1
        persistent=step>10000
        batch=corpus.batch(rng,a.length,device,persistent=persistent and not train_hand,
                           full_prefix=persistent and train_hand)
        if batch is None:
            raise RuntimeError("Every training source lacks viable sequences")
        t,c,j,q,target,anchor,burn=batch
        if train_hand:
            loss=F.mse_loss(predict_hand(a.arm,model,t,c,span,corpus.velocity_scale),j)
        else:
            h=hand_h=None
            position=None if persistent or a.arm=="direct" else anchor
            with torch.no_grad():
                if burn:
                    bt,bc,bj=burn
                    assisted_prefix=bj if a.arm=="true-hand" else None
                    if hand is not None:
                        assisted_prefix,hand_h=hand(bt,bc)
                    path,_,h=model(bt,bc,assisted_prefix)
                    if a.arm!="direct":
                        position=path[-1]
                assisted=j if a.arm=="true-hand" else hand(t,c,hand_h)[0] if hand is not None else None
            pred,delta,_=model(t,c,assisted,h=h,start=position)
            loss=qloss(pred,target).mean()+.25*qloss(pred[-1],target[-1]).mean()
            if delta is not None:
                truth=product(q[1:],inv(q[:-1]))
                loss=loss+.5*qloss(delta[1:],truth).mean()
                loss=loss+.25*qloss(product(pred[8:],inv(pred[:-8])),
                                      product(target[8:],inv(target[:-8]))).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step%1000==0 or step==planned:
            tmp=checkpoint.with_suffix(".pending")
            torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),updates=step,
                            rng=rng.bit_generator.state),tmp)
            tmp.replace(checkpoint)
            print(a.arm,a.length,step,loss.item(),flush=True)
        if step in (10000,25000,50000):
            atomic(a.output/f"heldout-{step}.json",evaluate(model,hand,a,corpus,device))
        if step==25000:
            extend=promising(step)
            atomic(extension,dict(extend=extend,criteria="64-step recursive endpoint <=10 deg and >=20% improvement over update 10,000"))
            if extend:
                planned=50000
    if a.arm=="estimated-hand":
        torch.save(dict(hand=hand.state_dict(),rotation=model.state_dict()),a.output/"substitution.pt")
    atomic(a.output/"complete.json",dict(updates=step,checkpoint=str(checkpoint) if checkpoint.is_file() else None,
           arm=a.arm,length=a.length,heldout=evaluate(model,hand,a,corpus,device),
           split="first 20% of independent reset lanes held out within each archived physical source"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--arm",choices=("last","filter","actuator","command","touch","direct","recursive","estimated-hand","true-hand"),required=True)
    p.add_argument("--length",type=int,default=64,choices=(32,64,128))
    p.add_argument("--updates",type=int,default=25000)
    p.add_argument("--seed",type=int,default=954712)
    p.add_argument("--hand",type=Path)
    p.add_argument("--corpus",nargs="*",type=Path,default=[])
    run(p.parse_args())

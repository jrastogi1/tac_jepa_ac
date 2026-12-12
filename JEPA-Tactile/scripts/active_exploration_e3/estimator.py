"""Tactile-proprioceptive causal state estimator and offline bootstrap."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"active_tactile_stage1"))
from model import chord, degrees, matrix, mlp, rotation, symmetry
from stage1_paths import atomic, read
from train import write_pt

ROOT=Path("runs/active-tactile-distillation/active-exploration-e3")
DATA=ROOT.parent/"stage1/dataset"
INPUTS=("f6","joint_pos","joint_vel","previous")
WEIGHTS=dict(initial_orientation=5.,initial_position=1.,geometric=5.,position=1.,
             accum=5.,increment=2.,angular=1.,linear=.5)
ROTATIONS=("initial_orientation","geometric","accum","increment")
HORIZON=128


class Estimator(nn.Module):
    def __init__(self,stats):
        super().__init__()
        self.stats=stats
        for k in (*INPUTS,"position","angular","linear"):
            for field in ("mean","std"):
                self.register_buffer(f"{k}_{field}",torch.tensor(stats[k][field],dtype=torch.float32))
        self.register_buffer("symmetry",symmetry())
        self.touch=nn.Sequential(mlp(576,256,128,128),nn.LayerNorm(128))
        self.hand=mlp(48,128,64)
        self.fuse=nn.Sequential(nn.Linear(192,256),nn.LayerNorm(256),nn.SiLU())
        self.condition=nn.Sequential(nn.Linear(512,256),nn.LayerNorm(256),nn.SiLU())
        self.gru=nn.GRU(256,256,batch_first=True)
        self.project=nn.Linear(256,128)
        self.heads=nn.ModuleDict({k:mlp(128,128,6 if k in ROTATIONS else 3) for k in WEIGHTS})
        for k in ROTATIONS:
            with torch.no_grad(): self.heads[k][-1].bias.copy_(torch.tensor([1,0,0,0,1,0]))

    def normalize(self,k,x):
        k="position" if k=="initial_position" else k
        return (x.float()-getattr(self,k+"_mean"))/getattr(self,k+"_std")

    def features(self,obs):
        return self.fuse(torch.cat((self.touch(self.normalize("f6",obs["f6"])),
                self.hand(torch.cat([self.normalize(k,obs[k]) for k in INPUTS[1:]],-1))),-1))

    def initialize_reference(self,initial):
        return self.features(initial)

    def forward(self,obs,reference,hidden=None):
        x=self.features(obs)
        r=reference[:,None].expand_as(x)
        h,hidden=self.gru(self.condition(torch.cat((x,r),-1)),hidden)
        return self.project(h),hidden

    def predictions(self,z,reset,physical=False):
        p={k:h(z) for k,h in self.heads.items()}
        for k in ROTATIONS: p[k]=matrix(p[k])
        p["accum"]=torch.where(reset[...,None,None],torch.eye(3,device=z.device),p["accum"])
        if physical:
            for k in set(WEIGHTS)-set(ROTATIONS):
                norm="position" if k=="initial_position" else k
                p[k]=p[k]*getattr(self,norm+"_std")+getattr(self,norm+"_mean")
        return p

    def loss(self,b):
        inputs={k:b[k] for k in INPUTS}
        z,_=self(inputs,self.initialize_reference({k:x[:,0] for k,x in inputs.items()}))
        pred=self.predictions(z,b["reset"])
        result={}
        for k in WEIGHTS:
            target=b[k]
            valid=b["valid"] & ~b["reset"] if k in ("accum","increment") else b["valid"]
            if k in ROTATIONS:
                eq=self.symmetry if k in ("initial_orientation","geometric") else None
                error=chord(pred[k],rotation(target),eq)
            else:
                error=(pred[k]-self.normalize(k,target)).square().mean(-1)
            result[k]=(error*valid).sum()/valid.sum().clamp_min(1)
        return result


def load_episode(path):
    with np.load(path) as f:
        n=min(HORIZON,len(f["valid"]))
        assert np.array_equal(f["previous"][1:n],f["action"][:n-1]),path
        data={k:f[k][:HORIZON] for k in (*INPUTS,"valid","reset","accum","increment","geometric","position","angular","linear")}
    return initial_labels(data)


def initial_labels(data):
    n=len(data["valid"])
    data["initial_orientation"]=np.repeat(data["geometric"][:1],n,axis=0)
    data["initial_position"]=np.repeat(data["position"][:1],n,axis=0)
    return data


def batch(streams,device):
    result={}
    for k,v in streams[0].items():
        if k not in (*INPUTS,*WEIGHTS,"valid","reset"): continue
        buf=np.zeros((len(streams),max(len(s[k]) for s in streams),*v.shape[1:]),dtype=v.dtype)
        if k in ROTATIONS: buf[...,0]=1
        for i,s in enumerate(streams): buf[i,:len(s[k])]=s[k]
        result[k]=torch.as_tensor(buf,device=device)
    return result


def train_step(model,opt,b):
    losses=model.loss(b)
    opt.zero_grad(set_to_none=True)
    sum(WEIGHTS[k]*v for k,v in losses.items()).backward()
    norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return {k:float(x.detach()) for k,x in losses.items()},float(norm)


@torch.no_grad()
def validate(model,streams,device):
    items=[]
    for start in range(0,len(streams),16):
        b=batch(streams[start:start+16],device)
        obs={k:b[k] for k in INPUTS}
        z,_=model(obs,model.initialize_reference({k:v[:,0] for k,v in obs.items()}))
        p=model.predictions(z,b["reset"],physical=True)
        items.append(torch.stack([degrees(p[k],rotation(b[k]),model.symmetry)[b["valid"]].mean()
                                  for k in ("initial_orientation","geometric")]+
                                 [(p[k]-b[k]).norm(dim=-1)[b["valid"]].mean()*100 for k in ("initial_position","position")]))
    values=torch.stack(items).mean(0).tolist()
    return dict(zip(("initial_deg","current_deg","initial_cm","current_cm"),values),
                score=(values[0]+values[1])/180+(values[2]+values[3])/10)


def bootstrap(updates,output):
    torch.set_num_threads(2)
    torch.manual_seed(78212)
    assert torch.cuda.device_count()==1
    device="cuda"
    output.mkdir(parents=True,exist_ok=True)
    if (output/"complete.json").exists(): return
    train_rows=read(DATA/"train-split.json")
    train=[load_episode(x["path"]) for x in train_rows]
    val=[load_episode(x["path"]) for x in read(DATA/"validation-split.json")]
    exploratory=[i for i,x in enumerate(train_rows) if x["group"]=="explore"]
    model=Estimator(read(DATA/"stats.json")).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003,weight_decay=.0001,fused=True)
    rng=np.random.default_rng(78212)
    start,best=0,float("inf")
    latest=output/"latest.pt"
    if latest.exists():
        s=torch.load(latest,map_location=device,weights_only=True)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["optimizer"])
        start,best=s["step"],s["best"]
        rng.bit_generator.state=json.loads(s["rng"])
        torch.set_rng_state(s["torch_rng"].cpu())
        torch.cuda.set_rng_state(s["cuda_rng"].cpu())
    else:
        subset=train[:16]
        pilot=Estimator(model.stats).to(device)
        pilot_opt=torch.optim.AdamW(pilot.parameters(),lr=.0003)
        b=batch(subset,device)
        before=validate(pilot,subset,device)
        for _ in range(200): train_step(pilot,pilot_opt,b)
        after=validate(pilot,subset,device)
        atomic(output/"overfit.json",dict(before=before,after=after))
        assert after["score"]<.9*before["score"]
        del pilot,pilot_opt
    for step in range(start+1,updates+1):
        idx=np.r_[rng.choice(len(train),12),rng.choice(exploratory,4)]
        loss,grad=train_step(model,opt,batch([train[i] for i in idx],device))
        if step%50==0 or step==1:
            row=dict(step=step,loss=loss,weighted={k:WEIGHTS[k]*v for k,v in loss.items()},grad=grad,
                     peak_gpu_bytes=torch.cuda.max_memory_allocated())
            with (output/"training.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
            print(json.dumps(row),flush=True)
        check=step%500==0 or step==updates
        if check:
            result=validate(model,val,device)
            atomic(output/f"validation-{step:05}.json",result)
            improved=result["score"]<best
            if improved:best=result["score"]
        if step%100==0 or check:
            s=dict(model=model.state_dict(),optimizer=opt.state_dict(),stats=model.stats,step=step,best=best,
                   rng=json.dumps(rng.bit_generator.state),torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state())
            write_pt(latest,s)
            if check and improved: write_pt(output/"best.pt",s)
            if step==updates: write_pt(output/"final.pt",s)
    atomic(output/"complete.json",dict(updates=updates,best=best,checkpoint=str(output/"best.pt")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--updates",type=int,default=5000)
    p.add_argument("--output",type=Path,default=ROOT/"bootstrap")
    args=p.parse_args()
    bootstrap(args.updates,args.output)

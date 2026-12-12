"""Test whether explicit motion history makes the eight-step action effect learnable."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import torch
from torch import nn

from scripts.progressive_masking_lewm.offline import DATA, atomic, read, write_pt
from scripts.active_tactile_stage1.data import load
from scripts.active_tactile_stage1.model import degrees, matrix, mlp
from .probe import DIVERSE,columns


def extract(row,sensors=None):
    d=load(row["path"])
    return build(d,sensors)


def build(d,sensors=None):
    n=min(len(d["world"]),128)
    if n<=12:
        return None
    t=np.arange(4,n-8,4 if sensors else 2)
    nearest=np.maximum(0,t-8)
    truth=Rotation.from_quat(d["world"][:n],scalar_first=True)
    pose,position=truth,d["position"][:n]
    if sensors:
        encoder,head=sensors
        ids=np.arange(0,n,4)
        rgb=torch.as_tensor(d["rgb"][ids],device="cuda:0")
        touch=torch.as_tensor(d["f6"][ids],device="cuda:0")
        kin=torch.as_tensor(np.concatenate([d[k][ids] for k in ("joint_pos","joint_vel","previous")],-1),device="cuda:0")
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
            features=encoder.features(rgb,touch,kin).float()
            estimate=matrix(encoder.pose(features).float()).cpu().numpy()
            location=head(features).float().cpu().numpy()
        index=np.minimum(np.arange(n)//4,len(ids)-1)
        pose,position=Rotation.from_matrix(estimate[index]),location[index]
    past=pose[t]*pose[t-4].inv()
    past2=pose[t]*pose[nearest].inv()
    constant=Rotation.from_rotvec(np.clip(2*past.as_rotvec(),-np.pi,np.pi)).as_matrix()
    change=(truth[t+8]*truth[t].inv()).as_matrix()
    hand=np.concatenate([d[k][t] for k in ("joint_pos","joint_vel","previous")]+[position[t]],-1)
    tactile=np.concatenate((d["f6"][t],d["f6"][t-4]),-1)
    state=np.concatenate((pose[t].as_matrix().reshape(len(t),9),past.as_rotvec(),past2.as_rotvec(),hand,tactile),-1)
    actions=(d["action"][t[:,None]+np.arange(8)]-d["previous"][t,None]).reshape(len(t),-1)
    return state.astype(np.float32),actions.astype(np.float32),constant.astype(np.float32),change.astype(np.float32)


def bank(rows,sensors=None):
    with ThreadPoolExecutor(max_workers=4) as pool:
        if sensors is None:
            data=[a for a in pool.map(extract,rows) if a is not None]
        else:
            data=[]
            for start in range(0,len(rows),4):
                ready=pool.map(lambda row:load(row["path"]),rows[start:start+4])
                data.extend(a for a in (build(d,sensors) for d in ready) if a is not None)
    return tuple(torch.from_numpy(np.concatenate(x)).cuda(0) for x in zip(*data))


class Oracle(nn.Module):
    def __init__(self,source):
        super().__init__()
        x,_,_,_=source
        self.register_buffer("mean",x.mean(0))
        self.register_buffer("std",x.std(0).clamp_min(.02))
        self.net=mlp(x.shape[1]+128,384,256,128,6)
        self.register_buffer("identity",torch.tensor([[1.,0,0,0,1,0]]))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.zero_()

    def forward(self,x,a,p):
        change=self.net(torch.cat((((x-self.mean)/self.std).clamp(-10,10),a),-1))+self.identity
        return change,matrix(change) @ p


@torch.no_grad()
def diagnose(model,data):
    x,a,p,y=data
    z=torch.eye(3,device=x.device)
    _,pred=model(x,a,p)
    _,wrong=model(x,a.roll(101,0),p)
    motion=degrees(z,y)
    result={}
    for name,cond in (("all",torch.ones_like(motion,dtype=torch.bool)),("moving",motion>=5),("large",motion>=30)):
        if not cond.any():
            continue
        result[name]={}
        for k,r in (("model",pred),("shuffled",wrong),("momentum",p),("persistence",z)):
            error=degrees(r,y)[cond]
            result[name][k]=dict(n=len(error),mean=float(error.mean()),median=float(error.median()),
                                  p90=float(error.quantile(.9)))
    return result


def main(out,sensor_root=None):
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.manual_seed(109451)
    rng=np.random.default_rng(8442917)
    diverse=read(DIVERSE)
    base=[x for x in read(DATA/"train-split.json") if x["group"]=="broad"]
    dev=[x for x in read(DATA/"validation-split.json") if x["group"]=="broad"]
    sensors=None
    if sensor_root is not None:
        from .position import PositionHead
        from .probe import PoseProbe
        stats=read(DATA/"stats.json")
        encoder=PoseProbe(stats,False).cuda(0).eval()
        position=PositionHead(stats).cuda(0).eval()
        encoder.load_state_dict(torch.load(sensor_root/"absolute-diverse"/"best.pt",map_location="cuda:0",weights_only=True)["model"])
        position.load_state_dict(torch.load(sensor_root/"position"/"best.pt",map_location="cuda:0",weights_only=True)["model"])
        sensors=(encoder,position)
    increment=160 if sensors else len(diverse["train"])
    selections=list(rng.choice(base,220 if sensors else 300,replace=False))+list(rng.choice(diverse["train"],increment,replace=False))
    train=bank(selections,sensors)
    test=bank(dev+diverse["validation"],sensors)
    model=Oracle(train).cuda(0)
    opt=torch.optim.AdamW(model.parameters(),lr=5e-4,fused=True)
    out.mkdir(exist_ok=True,parents=True)
    atomic(out/"baseline.json",diagnose(model,test))
    best=float("inf")
    for i in range(1,1601):
        idx=torch.randint(len(train[0]),(384,),device="cuda:0")
        x,a,p,y=(v[idx] for v in train)
        estimate,_=model(x,a,p)
        target=columns(y@p.transpose(-1,-2))
        loss=torch.nn.functional.smooth_l1_loss((estimate-target)/.25,torch.zeros_like(target))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if i%400==0:
            values=diagnose(model,test)
            atomic(out/f"validation-{i:04}.json",values)
            score=values["moving"]["model"]["mean"]
            if score<best:
                best=score
                write_pt(out/"best.pt",dict(model=model.state_dict(),update=i,results=values))
    result=torch.load(out/"best.pt",weights_only=True,map_location="cpu")
    atomic(out/"complete.json",dict(update=result["update"],results=result["results"]))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--sensor-root",type=Path)
    a=p.parse_args()
    main(a.output,a.sensor_root)

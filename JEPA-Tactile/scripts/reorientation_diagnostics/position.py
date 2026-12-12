"""Fit a small visual/tactile palm-relative position readout."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.active_tactile_stage1.model import mlp
from scripts.progressive_masking_lewm.offline import DATA, atomic, read, write_pt
from .probe import DIVERSE, PoseProbe, dataset


class PositionHead(nn.Module):
    def __init__(self,stats):
        super().__init__()
        self.net=mlp(256,128,64,3)
        for k in ("mean","std"):
            self.register_buffer(k,torch.tensor(stats["position"][k]))

    def forward(self,x):
        return self.net(x)*self.std+self.mean


@torch.no_grad()
def embeddings(encoder,data):
    features=[]
    for start in range(0,len(data["position"]),64):
        rgb,touch,kin=(data[k][start:start+64].cuda(0) for k in ("rgb","touch","kin"))
        with torch.autocast("cuda",dtype=torch.bfloat16):
            features.append(encoder.features(rgb,touch,kin).float().flatten(0,1))
    return torch.cat(features),data["position"].cuda(0).flatten(0,1)


def main(args):
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.manual_seed(91430)
    rng=np.random.default_rng(710535)
    stats=read(DATA/"stats.json")
    encoder=PoseProbe(stats,False).cuda(0).eval()
    encoder.load_state_dict(torch.load(args.prior,map_location="cuda:0",weights_only=True)["model"])
    splits=read(DIVERSE)
    source=read(DATA/"train-split.json")
    dev=read(DATA/"validation-split.json")
    source=list(rng.choice(source,250,replace=False))+list(rng.choice(splits["train"],200,replace=False))
    dev=list(rng.choice(dev,64,replace=False))+splits["validation"]
    x,y=embeddings(encoder,dataset(source,432,(8,32),True,12))
    u,v=embeddings(encoder,dataset(dev,1214,(8,32),True,12))
    head=PositionHead(stats).cuda(0)
    opt=torch.optim.AdamW(head.parameters(),lr=5e-4,fused=True)
    best=float("inf")
    args.output.mkdir(parents=True,exist_ok=True)
    for j in range(1,801):
        ix=torch.randint(len(x),(384,),device=x.device)
        err=(head(x[ix])-y[ix])/head.std
        loss=err.square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if j%100==0:
            with torch.no_grad():
                errors=(head(u)-v).norm(dim=-1)*1000
                rmse=float(errors.square().mean().sqrt())
                result=dict(step=j,rmse_mm=rmse,median_mm=float(errors.median()),
                    p90_mm=float(errors.quantile(.9)),n=len(errors))
                atomic(args.output/f"validation-{j:04}.json",result)
                print(result,flush=True)
                if rmse<best:
                    best=rmse
                    write_pt(args.output/"best.pt",dict(model=head.state_dict(),result=result))
    atomic(args.output/"complete.json",torch.load(args.output/"best.pt",weights_only=True,map_location="cpu")["result"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    main(p.parse_args())

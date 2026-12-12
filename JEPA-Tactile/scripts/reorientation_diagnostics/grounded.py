"""Bounded LeWM pilot with absolute visual pose and residual latent dynamics."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from scripts.active_tactile_stage1.model import matrix, mlp
from scripts.progressive_masking_lewm.offline import DATA, atomic, read, write_pt
from scripts.rotation_supervised_lewm.evaluate import evaluate
from scripts.rotation_supervised_lewm.model import Dynamics, Model, WIDTH
from scripts.rotation_supervised_lewm.train import episode, fit
from .probe import DIVERSE, PoseProbe


class GroundedEncoder(nn.Module):
    def __init__(self, stats, prior):
        super().__init__()
        self.sensor=PoseProbe(stats,False)
        self.sensor.load_state_dict(torch.load(prior,map_location="cpu",weights_only=True)["model"])
        self.memory=nn.GRU(256,192,batch_first=True)
        self.latent=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,WIDTH-6))
        for key in ("mean","std"):
            self.register_buffer("position_"+key,torch.tensor(stats["position"][key],dtype=torch.float32))

    def norm(self,key,x):
        return (x-getattr(self,key+"_mean"))/getattr(self,key+"_std")

    def initial(self,n):
        return self.latent[-1].weight.new_zeros(n,1,192)

    def frame(self,rgb,touch,kin):
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=rgb.is_cuda):
            return self.sensor.features(rgb,touch,kin).float()

    def forward(self,rgb,touch,pos,vel,previous,hidden):
        kin=torch.cat((pos,vel,previous),-1)
        x=checkpoint(self.frame,rgb,touch,kin,use_reentrant=False) if self.training else self.frame(rgb,touch,kin)
        h,hidden=self.memory(x,hidden.transpose(0,1).contiguous())
        z=torch.cat((self.sensor.pose(x),self.latent(h)),-1)
        return z,hidden.transpose(0,1).contiguous()


class ResidualDynamics(Dynamics):
    def __init__(self):
        super().__init__()
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self,z,action,valid):
        return z[..., -1,:]+super().forward(z,action,valid)


class Grounded(Model):
    def __init__(self, stats, prior):
        nn.Module.__init__(self)
        self.encoder=GroundedEncoder(stats,prior)
        self.dynamics=ResidualDynamics()
        self.heads=nn.ModuleDict(dict(accum=mlp(WIDTH,256,128,6),increment=mlp(WIDTH,256,128,6),
                                     position=mlp(WIDTH,128,64,4),fail=mlp(WIDTH,128,64,1)))
        with torch.no_grad():
            self.heads["accum"][-1].weight.zero_()
            self.heads["accum"][-1].bias.zero_()
            self.heads["increment"][-1].bias.copy_(torch.tensor([1.,0,0,0,1,0]))
            self.heads["fail"][-1].bias.fill_(-4.)

    def decode(self,z,reset=None):
        xyz,excursion=self.heads["position"](z).split([3,1],-1)
        return dict(accum=matrix(z[...,:6]+self.heads["accum"](z)),
                    increment=matrix(self.heads["increment"](z)),position=xyz,
                    excursion=excursion.squeeze(-1),fail=self.heads["fail"](z).squeeze(-1))


def world_episode(row):
    d=episode(row)
    d["accum"]=d["world"]
    return d


def early_world_episode(row):
    return {k:v[:128] for k,v in world_episode(row).items()}


def run(args):
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.manual_seed(34882)
    stats=read(DATA/"stats.json")
    model=Grounded(stats,args.prior).cuda(0)
    if args.motion_focused:
        # Keep measured pose fixed while fitting action-conditioned motion.
        model.encoder.requires_grad_(False)
        model.heads["accum"].requires_grad_(False)
    load_episode=early_world_episode if args.motion_focused else world_episode
    train=read(DATA/"train-split.json")
    validation=read(DATA/"validation-split.json")
    extra=read(DIVERSE)
    rng=np.random.default_rng(24722)
    # Include genuinely moving and failure-heavy trajectories regularly.
    broad=[r for r in train if r["group"]=="broad"]
    varied=[r for r in extra["train"] if r["group"]!="perturbed"]
    rows=[(.60,broad),(.40,varied)]
    dev=list(rng.choice([r for r in validation if r["group"]=="broad"],24,replace=False))
    # Stratify by collection regime. An earlier validation slice selected only
    # perturbed expert resets and contained no physical failures.
    dev.extend(list(rng.choice([r for r in extra["validation"] if r["group"]!="perturbed"],12,replace=False)))
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    atomic(output/"design.json",dict(variant="motion-focused frozen-pose LeWM" if args.motion_focused else "pose-anchored residual LeWM",
        seed=24722,updates=args.updates,
        dev_episodes=[r["episode"] for r in dev],expected_failures=sum(r["drop"] for r in dev),
        controls="same state with shuffled actions and zero-motion persistence"))
    def assess(step):
        result=evaluate(model,dev,load_episode=load_episode,world_reference=True)
        atomic(output/f"validation-{step:04}.json",result)
        return result
    if not (output/"validation-0000.json").exists():
        assess(0)
    def validate(model,step):
        result=assess(step)
        return dict(selection=result["reset_relative"]["mean"]+result["relative_8"]["mean"],
                    latent_mse=result["latent_mse"]["mean"])
    fit(model,rows,output,args.updates,lanes=8,chunk=24,validate=validate,phase=1,
        load_episode=load_episode,objective_step=5000)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--updates",type=int,default=600)
    p.add_argument("--motion-focused",action="store_true")
    run(p.parse_args())

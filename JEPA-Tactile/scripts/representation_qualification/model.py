"""Matched causal encoders and physical readouts."""
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from scripts.reorientation_diagnostics.probe import PoseProbe, columns
from scripts.active_tactile_stage1.model import chord, matrix, mlp, symmetry


class Encoder(nn.Module):
    def __init__(self, stats, weights):
        super().__init__()
        base = PoseProbe(stats, False)
        self.visual, self.touch, self.hand = base.visual, base.touch, base.hand
        self.visual.load_state_dict({k.removeprefix("visual."): v for k,v in weights.items()
                                     if k.startswith("visual.")})
        for key in ("rgb_mean","rgb_std","f6_mean","f6_std","kin_mean","kin_std"):
            self.register_buffer(key,getattr(base,key))
        self.view = nn.Parameter(torch.randn(2,128)*.02)
        self.fuse = nn.Sequential(mlp(448,256,256),nn.LayerNorm(256))
        self.gru = nn.GRU(256,256,batch_first=True)
        self.latent = nn.Linear(256,128)

    def features(self, rgb, f6, kin, mask):
        b,t = rgb.shape[:2]
        x = (rgb.float()/255-self.rgb_mean)/self.rgb_std
        x = x.masked_fill(mask[:,None,...,None],0)
        x = x.reshape(-1,128,128,3).permute(0,3,1,2).contiguous(memory_format=torch.channels_last)
        vision = (self.visual(x).reshape(b,t,2,128)+self.view).flatten(-2)
        fused = self.fuse(torch.cat((vision,self.touch((f6.float()-self.f6_mean)/self.f6_std),
                                     self.hand((kin-self.kin_mean)/self.kin_std)),-1))
        return fused

    def forward(self, rgb, f6, kin, mask, hidden=None):
        z, state = self.gru(self.features(rgb,f6,kin,mask).float(),hidden)
        return self.latent(z),state


def masks(seeds, quarters, device):
    """Mask 16 spatial patches per quarter in each camera."""
    if not len(seeds) or len(seeds) != len(quarters) or any(
        isinstance(q,bool) or not isinstance(q,Integral) or not 0 <= q <= 4 for q in quarters
    ):
        raise ValueError("Supply one integer quarter count from 0 through 4 per episode")

    orders = []
    for seed in seeds:
        generator = torch.Generator().manual_seed(int(seed))
        orders.append(torch.rand((2,64),generator=generator).argsort(-1))
    ranks = torch.stack(orders)
    pixel = (ranks < torch.as_tensor(quarters)[:,None,None]*16).reshape(-1,2,8,8)
    return pixel.repeat_interleave(16,-1).repeat_interleave(16,-2).to(device)


WIDTHS = {"absolute":6,"geometry":6,"position":3,"incremental":6,"angular":3,"linear":3}


class Heads(nn.Module):
    def __init__(self, nonlinear, all_fields=False):
        super().__init__()
        fields = list(WIDTHS) if all_fields else list(WIDTHS)[:4]
        self.heads = nn.ModuleDict({k:mlp(128,128,WIDTHS[k]) if nonlinear else nn.Linear(128,WIDTHS[k])
                                    for k in fields})
        for k in ("absolute","geometry","incremental"):
            linear = self.heads[k][-1] if nonlinear else self.heads[k]
            with torch.no_grad():
                linear.bias.copy_(torch.tensor([1.,0.,0.,0.,1.,0.]))

    def forward(self,z):
        return {k:h(z).float() for k,h in self.heads.items()}


def losses(pred, truth, valid, stats, sym):
    result = {}
    for key,x in pred.items():
        y = truth[key]
        if key in ("absolute","geometry","incremental"):
            err = chord(matrix(x),y,sym if key=="geometry" else None)
        else:
            scale = x.new_tensor(stats.get(key,{}).get("std",[1]*3)).clamp_min(1e-4)
            if key=="position":
                x = x*scale+x.new_tensor(stats[key]["mean"])
            err = ((x-y)/scale).square().mean(-1)
        result[key] = err[valid].mean()
    return result


def jepa(pred,target,valid):
    a,b = pred.float()[valid],target.float()[valid]
    scale = b.std(0,unbiased=False).clamp_min(.05)
    rng = torch.Generator(device=b.device).manual_seed(916367)
    shuffled = b[torch.randperm(len(b),generator=rng,device=b.device)]
    return ((a-b).abs()/scale).mean(), ((a-shuffled).abs()/scale).mean()

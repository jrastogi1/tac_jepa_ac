"""ViT-Tiny and action-conditioned latent Transformer for R-LeWM."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from scripts.active_tactile_stage1.model import matrix, mlp

CONTEXT = 8
WIDTH = 192
SENSORS = ("rgb", "f6", "joint_pos", "joint_vel", "previous")


class Attention(nn.Module):
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(width, width*3, bias=False)
        self.out = nn.Linear(width, width)

    def forward(self, x, mask=None):
        q, k, v = (y.unflatten(-1, (self.heads, -1)).transpose(-2,-3) for y in self.qkv(x).chunk(3,-1))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                            dropout_p=self.dropout if self.training else 0.)
        return self.out(y.transpose(-2,-3).flatten(-2))


class Block(nn.Module):
    def __init__(self, width, heads, conditional=False):
        super().__init__()
        dropout = .1 if conditional else 0.
        self.norm1 = nn.LayerNorm(width, elementwise_affine=not conditional)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=not conditional)
        self.attention = Attention(width, heads, dropout)
        self.mlp = nn.Sequential(nn.Linear(width,width*4), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(width*4,width), nn.Dropout(dropout))
        self.adaptive = nn.Sequential(nn.SiLU(), nn.Linear(width,6*width)) if conditional else None
        if self.adaptive is not None:
            nn.init.zeros_(self.adaptive[-1].weight)
            nn.init.zeros_(self.adaptive[-1].bias)

    def forward(self, x, condition=None, mask=None):
        if self.adaptive is None:
            x = x + self.attention(self.norm1(x))
            return x + self.mlp(self.norm2(x))
        shift, scale, gate, shift2, scale2, gate2 = self.adaptive(condition).chunk(6,-1)
        x = x + gate*self.attention(self.norm1(x)*(1+scale)+shift,mask)
        return x + gate2*self.mlp(self.norm2(x)*(1+scale2)+shift2)


class Encoder(nn.Module):
    def __init__(self, stats):
        super().__init__()
        for key in ("rgb","f6","joint_pos","joint_vel","previous","position"):
            for name in ("mean","std"):
                self.register_buffer(f"{key}_{name}",torch.tensor(stats[key][name],dtype=torch.float32))
        self.patch = nn.Conv2d(3,WIDTH,14,14).to(memory_format=torch.channels_last)
        self.cls = nn.Parameter(torch.zeros(1,1,WIDTH))
        self.spatial = nn.Parameter(torch.empty(1,101,WIDTH))
        nn.init.trunc_normal_(self.spatial,std=.02)
        self.vit = nn.Sequential(*(Block(WIDTH,3) for _ in range(12)),nn.LayerNorm(WIDTH))
        self.touch = nn.Sequential(mlp(576,256,128,128),nn.LayerNorm(128))
        self.hand = mlp(48,128,64)
        self.fuse = nn.Sequential(nn.Linear(576,256),nn.LayerNorm(256),nn.SiLU(),
                                  nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU())
        self.gru = nn.GRU(256,256,batch_first=True)
        self.project = nn.Sequential(nn.Linear(256,256),nn.LayerNorm(256),nn.GELU(),nn.Linear(256,WIDTH))

    def norm(self,k,x):
        return (x-getattr(self,k+"_mean"))/getattr(self,k+"_std")

    def images(self,rgb):
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=rgb.is_cuda):
            # Normalized channel mean is used for the deterministic padding.
            x = self.norm("rgb",rgb.float()/255).permute(0,3,1,2)
            x = F.pad(x,(0,12,0,12)).contiguous(memory_format=torch.channels_last)
            x = self.patch(x).flatten(2).transpose(1,2)
            x = torch.cat((self.cls.to(x.dtype).expand(len(x),-1,-1), x),1) + self.spatial.to(x.dtype)
            return self.vit(x)[:,0].float()

    def forward(self, rgb, tactile, pos, vel, previous, hidden):
        images = rgb.reshape(-1,128,128,3)
        if self.training and torch.is_grad_enabled():
            vision = torch.cat([checkpoint(self.images,x,use_reentrant=False) for x in images.split(64)])
        else:
            vision = torch.cat([self.images(x) for x in images.split(256)])
        vision = vision.reshape(*tactile.shape[:-1],2*WIDTH)
        touch = self.touch(self.norm("f6",tactile.float()))
        hand = self.hand(torch.cat([self.norm(k,x.float()) for k,x in
                                    zip(("joint_pos","joint_vel","previous"),(pos,vel,previous))],-1))
        y,h = self.gru(self.fuse(torch.cat((vision,touch,hand),-1)),hidden.transpose(0,1).contiguous())
        return self.project(y),h.transpose(0,1).contiguous()

    def initial(self, lanes):
        return self.cls.new_zeros(lanes,1,256)


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.states = nn.Linear(WIDTH,384)
        self.actions = nn.Sequential(nn.Linear(16,384),nn.SiLU(),nn.Linear(384,384))
        self.time = nn.Parameter(torch.empty(CONTEXT,384))
        nn.init.trunc_normal_(self.time,std=.02)
        self.layers = nn.ModuleList(Block(384,8,conditional=True) for _ in range(6))
        self.project = nn.Sequential(nn.LayerNorm(384),nn.Linear(384,WIDTH))
        self.register_buffer("causal",torch.ones(CONTEXT,CONTEXT,dtype=torch.bool).tril(),persistent=False)

    def forward(self,z,action,valid):
        outer=z.shape[:-2]
        z=z.reshape(-1,CONTEXT,WIDTH)
        action=action.reshape(-1,CONTEXT,16)
        valid=valid.reshape(-1,CONTEXT)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=z.is_cuda):
            x = self.states(z)
            x = x + self.time.to(x.dtype)
            condition = self.actions(action)
            # Padded queries can only see themselves and are never used as outputs.
            mask = self.causal & valid[...,None,:]
            mask = mask | (torch.eye(CONTEXT,device=z.device,dtype=torch.bool) & ~valid[...,None])
            mask = mask.unsqueeze(-3)
            for layer in self.layers:
                x = layer(x,condition,mask)
            return self.project(x[..., -1,:]).float().reshape(*outer,WIDTH)


class Model(nn.Module):
    def __init__(self, stats):
        super().__init__()
        self.encoder = Encoder(stats)
        self.dynamics = Dynamics()
        self.heads = nn.ModuleDict(dict(accum=mlp(WIDTH,256,128,6), increment=mlp(WIDTH,256,128,6),
                                       position=mlp(WIDTH,128,64,4), fail=mlp(WIDTH,128,64,1)))
        with torch.no_grad():
            for key in ("accum","increment"):
                self.heads[key][-1].bias.copy_(torch.tensor([1.,0,0,0,1,0]))
            self.heads["fail"][-1].bias.fill_(-4.)

    def decode(self,z,reset=None):
        r = {k:matrix(self.heads[k](z)) for k in ("accum","increment")}
        if reset is not None:
            r = {k:torch.where(reset[...,None,None],torch.eye(3,device=z.device),v) for k,v in r.items()}
        xyz,excursion = self.heads["position"](z).split([3,1],-1)
        r.update(position=xyz, excursion=excursion.squeeze(-1), fail=self.heads["fail"](z).squeeze(-1))
        return r

    def imagine(self,z,prior,valid,sequence,recompute=False):
        output=[]
        for action in sequence.unbind(-2):
            commands=torch.cat((prior,action[...,None,:]),-2)
            estimate=(checkpoint(self.dynamics,z,commands,valid,use_reentrant=False)
                      if recompute else self.dynamics(z,commands,valid))
            output.append(estimate)
            z=torch.cat((z[...,1:,:],estimate[...,None,:]),-2)
            prior=commands[...,1:,:]
            valid=torch.cat((valid[...,1:],torch.ones_like(valid[...,:1])),-1)
        return torch.stack(output,-2)


def sigreg(z,valid,projections=1024):
    """Official LeWM quadrature with valid lanes masked at each decision."""
    z=z.float()
    direction=F.normalize(torch.randn(z.shape[-1],projections,device=z.device),dim=0)
    t=torch.linspace(0,3,17,device=z.device)
    gaussian=(-t.square()/2).exp()
    weights=torch.full_like(t,2*3/16)
    weights[[0,-1]]=3/16
    phase=(z@direction).unsqueeze(-1)*t
    count=valid.sum(0)
    keep=valid[...,None,None]
    cosine=(phase.cos()*keep).sum(0)/count.clamp_min(1)[:,None,None]
    sine=(phase.sin()*keep).sum(0)/count.clamp_min(1)[:,None,None]
    value=(((cosine-gaussian).square()+sine.square())*(weights*gaussian)).sum(-1).mean(-1)
    return (value*count).sum()/(count>0).sum().clamp_min(1)

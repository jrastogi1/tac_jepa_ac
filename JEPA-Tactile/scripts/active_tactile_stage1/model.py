"""Causal recurrent multimodal teacher with a single shared latent."""
import itertools

import torch
from torch import nn
from torch.nn import functional as F

WEIGHTS=dict(visual=1.,tactile=1.,accum=5.,increment=2.,geometric=1.,position=1.,angular=1.,linear=.5)
PHYSICAL=("accum","increment","geometric","position","angular","linear")
WIDTHS=dict(accum=6,increment=6,geometric=6,position=3,angular=3,linear=3)


def rotation(q):
    q=F.normalize(q.float(),dim=-1)
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w),
                        2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w),
                        2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)),-1).unflatten(-1,(3,3))


def matrix(six):
    a,b=six.float().unflatten(-1,(2,3)).unbind(-2)
    a=F.normalize(a,dim=-1)
    b=F.normalize(b-(a*b).sum(-1,keepdim=True)*a,dim=-1)
    return torch.stack((a,b,torch.cross(a,b,dim=-1)),-1)


def symmetry():
    mats=[]
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((-1.,1.),repeat=3):
            m=torch.eye(3)[:,list(order)]*torch.tensor(signs)
            if m.det()>0:
                mats.append(m)
    return torch.stack(mats)


def chord(a,b,sym=None):
    if sym is not None:
        return (a[...,None,:,:]-b[...,None,:,:]@sym).square().sum((-1,-2)).amin(-1)
    return (a-b).square().sum((-1,-2))


def degrees(a,b,sym=None):
    d=chord(a,b,sym)
    return (2*torch.asin((d/8).clamp(0,1).sqrt())).rad2deg()


def mlp(*widths):
    layers=[]
    for i,j in zip(widths,widths[1:]):
        layers.extend((nn.Linear(i,j),nn.SiLU()))
    return nn.Sequential(*layers[:-1])


class Teacher(nn.Module):
    def __init__(self,stats,reconstruct=True):
        super().__init__()
        self.reconstruct=reconstruct
        self.fast_visual=False
        for k,v in stats.items():
            for m in ("mean","std"):
                self.register_buffer(f"{k}_{m}",torch.tensor(v[m],dtype=torch.float32))
        self.register_buffer("cube_symmetries",symmetry())
        blocks=[]
        for i,j,k in ((3,32,5),(32,64,3),(64,128,3),(128,128,3)):
            blocks.extend((nn.Conv2d(i,j,k,2,k//2),nn.GroupNorm(8,j),nn.SiLU()))
        self.visual=nn.Sequential(*blocks,nn.AdaptiveAvgPool2d(4),nn.Flatten(),nn.Linear(2048,128))
        self.touch=nn.Sequential(mlp(576,256,128,128),nn.LayerNorm(128))
        self.proprio=mlp(48,128,64)
        self.fuse=nn.Sequential(nn.Linear(448,256),nn.LayerNorm(256),nn.SiLU())
        self.gru=nn.GRU(256,256,batch_first=True)
        self.project=nn.Linear(256,128)
        self.heads=nn.ModuleDict({k:mlp(128,128,n) for k,n in WIDTHS.items()})
        for k in ("accum","increment","geometric"):
            with torch.no_grad():
                self.heads[k][-1].bias.copy_(torch.tensor([1,0,0,0,1,0]))
        if reconstruct:
            self.image_seed=nn.Linear(128,64*8*8)
            self.image_head=nn.Sequential(
                nn.Upsample(scale_factor=2,mode="nearest"),nn.Conv2d(64,32,3,padding=1),nn.SiLU(),
                nn.Upsample(scale_factor=2,mode="nearest"),nn.Conv2d(32,16,3,padding=1),nn.SiLU(),
                nn.Upsample(scale_factor=2,mode="nearest"),nn.Conv2d(16,8,3,padding=1),nn.SiLU(),
                nn.Upsample(scale_factor=2,mode="nearest"),nn.Conv2d(8,6,3,padding=1),nn.Sigmoid())
            self.touch_head=mlp(128,256,256,576)

    def optimize_training(self):
        self.fast_visual=True
        self.visual.to(memory_format=torch.channels_last)
        if self.reconstruct:
            self.image_head.to(memory_format=torch.channels_last)

    def norm(self,k,x):
        return (x-getattr(self,k+"_mean"))/getattr(self,k+"_std")

    def initial(self,n):
        return self.project.weight.new_zeros(1,n,256)

    def forward(self,rgb_views,tactile,joint_pos,joint_vel,previous_action,hidden_prev=None):
        single=tactile.ndim==2
        if single:
            rgb_views,tactile,joint_pos,joint_vel,previous_action=[x[:,None] for x in
                (rgb_views,tactile,joint_pos,joint_vel,previous_action)]
        n,t=tactile.shape[:2]
        rgb=self.norm("rgb",rgb_views.float()/255)
        views=rgb.reshape(-1,128,128,3).permute(0,3,1,2)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=self.fast_visual and self.training):
            visual=self.visual(views).reshape(n,t,256)
        f6=self.touch(self.norm("f6",tactile.float()))
        hand=self.proprio(torch.cat([self.norm(k,x.float()) for k,x in
               zip(("joint_pos","joint_vel","previous"),(joint_pos,joint_vel,previous_action))],-1))
        fused=self.fuse(torch.cat((visual,f6,hand),-1))
        if self.fast_visual and self.training:
            recurrent,hidden=self.gru(fused,hidden_prev)
        else:
            with torch.backends.cudnn.flags(enabled=False):
                recurrent,hidden=self.gru(fused,hidden_prev)
        latent=self.project(recurrent)
        return (latent[:,0] if single else latent),hidden

    def physical(self,z):
        return {k:h(z) for k,h in self.heads.items()}

    def predictions(self,z):
        result=self.physical(z)
        return {k:matrix(x) if WIDTHS[k]==6 else x*getattr(self,k+"_std")+getattr(self,k+"_mean")
                for k,x in result.items()}


def load(path,device="cpu"):
    state=torch.load(path,map_location=device,weights_only=True)
    model=Teacher(state["stats"],state["reconstruct"]).to(device)
    model.load_state_dict(state["model"])
    return model.requires_grad_(False).eval()


def objective(model,z,b,want_metrics=False,return_totals=False,exact_reset=False):
    keep=b["valid"]
    pred=model.physical(z)
    losses={}
    totals={}
    metric={}
    for k in PHYSICAL:
        target=b[k]
        if WIDTHS[k]==6:
            p,g=matrix(pred[k]),rotation(target)
            sym=model.cube_symmetries if k=="geometric" else None
            err=chord(p,g,sym)
            use=keep & ~b["reset"] if k=="increment" or (k=="accum" and exact_reset) else keep
            if want_metrics:
                metric[k]=(2*torch.asin((err/8).clamp(0,1).sqrt())).rad2deg()
        else:
            err=(pred[k].float()-model.norm(k,target)).square().mean(-1)
            use=keep
            if want_metrics:
                physical=pred[k]*getattr(model,k+"_std")+getattr(model,k+"_mean")
                metric[k]=(physical-target).square().mean(-1)
        total,count=(err*use).sum(),use.sum()
        losses[k]=total/count.clamp_min(1)
        if return_totals:
            totals[k]=torch.stack((total,count))[None]
    if model.reconstruct:
        active=z[keep]
        # Preserve the small reconstruction gradient through the upsampling stack.
        with torch.autocast(device_type=active.device.type,enabled=False):
            seed=model.image_seed(active.float()).reshape(-1,64,8,8)
            if model.fast_visual:
                seed=seed.contiguous(memory_format=torch.channels_last)
            image=model.image_head(seed)
        target=b["rgb"][keep].float().permute(0,1,4,2,3).reshape(-1,6,128,128)/255.
        v=(image.float()-target).square().mean((1,2,3))
        losses["visual"]=v.mean()
        p=model.touch_head(active)
        target=model.norm("f6",b["f6"][keep].float())
        contact=b["f6"][keep].reshape(-1,144,4)[...,3]>.5
        err=(p.float()-target).square().reshape(-1,144,4).mean(-1)
        contact_sum,contact_count=(err*contact).sum(),contact.sum()
        quiet_sum,quiet_count=(err*~contact).sum(),(~contact).sum()
        contact_mse=contact_sum/contact_count.clamp_min(1)
        quiet_mse=quiet_sum/quiet_count.clamp_min(1)
        losses["tactile"]=.5*(contact_mse+quiet_mse)
        if return_totals:
            totals.update(visual=torch.stack((v.sum(),v.new_tensor(v.numel())))[None],
                          contact=torch.stack((contact_sum,contact_count))[None],
                          quiet=torch.stack((quiet_sum,quiet_count))[None])
        if want_metrics:
            metric.update(visual=v,tactile=err.mean(1),contact_mse=contact_mse,quiet_mse=quiet_mse)
    return (totals if return_totals else losses),metric

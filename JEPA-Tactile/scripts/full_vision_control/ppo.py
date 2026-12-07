"""Synchronous asymmetric PPO with the pinned native optimizer settings."""
import hashlib
import torch
from torch import distributed as dist
from torch import nn

STEPS=128
ENVS=256
SEED=381984


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def reduce(x):
    if world()>1:
        dist.all_reduce(x)
    return x


def fingerprint(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Normalization(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.register_buffer("moments",torch.zeros((2,n),dtype=torch.float64))
        self.register_buffer("count",torch.zeros((),dtype=torch.float64))

    def forward(self,x):
        count=self.count.clamp_min(1)
        mean=self.moments[0]/count
        var=(self.moments[1]/count-mean.square()).clamp_min(0)
        std=torch.where(self.count>0,var.sqrt(),torch.ones_like(var))
        return (x-mean.float())/(std.float()+.01)

    @torch.no_grad()
    def update(self,x):
        x=x.double()
        self.moments.add_(reduce(torch.stack((x.sum(0),x.square().sum(0)))))
        self.count.add_(len(x)*world())


def mlp(widths):
    network=[]
    for i,(a,b) in enumerate(zip(widths,widths[1:])):
        network.append(nn.Linear(a,b))
        if i<len(widths)-2:
            network.append(nn.ELU())
    return nn.Sequential(*network)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=mlp((183,256,256,16))
        self.critic=mlp((146,1024,512,256,128,1))
        self.std=nn.Parameter(torch.ones(16))
        self.actor_norm=Normalization(183)
        self.critic_norm=Normalization(146)

    def distribution(self,x):
        return torch.distributions.Normal(self.actor(self.actor_norm(x)),self.std.clamp_min(1e-4))

    def value(self,x):
        return self.critic(self.critic_norm(x)).squeeze(-1)


def gae(reward,done,value,last):
    result=torch.empty_like(reward)
    acc=torch.zeros_like(last)
    for t in reversed(range(len(reward))):
        keep=~done[t]
        acc=reward[t]+.99*last*keep-value[t]+(.99*.95)*keep*acc
        result[t]=acc
        last=value[t]
    return result


def global_advantages(a):
    x=a.double()
    total=reduce(torch.stack((x.sum(),x.square().sum())))
    n=a.numel()*world()
    mean=total[0]/n
    std=((total[1]-n*mean.square())/max(n-1,1)).clamp_min(0).sqrt()
    return (a-mean.float())/(std.float()+1e-8)


def minibatch(policy,opt,batch,adaptive=True,distributed=True):
    from time import perf_counter
    x,c,act,old,old_mean,old_std,old_value,target,adv=batch
    d=policy.distribution(x)
    new=d.log_prob(act).sum(-1)
    val=policy.value(c)
    ratio=(new-old).exp()
    pl=torch.maximum(-adv*ratio,-adv*ratio.clamp(.8,1.2)).mean()
    vl=torch.maximum((val-target).square(),(old_value+(val-old_value).clamp(-.2,.2)-target).square()).mean()
    en=d.entropy().sum(-1).mean()
    kl=(torch.log(d.scale/old_std+1e-5)+(old_std.square()+(old_mean-d.loc).square())/
        (2*d.scale.square())-.5).sum(-1).mean()
    loss=pl+vl-.005*en
    opt.zero_grad(set_to_none=True)
    loss.backward()
    started=perf_counter()
    flat=torch.cat([p.grad.flatten() for p in policy.parameters()])
    if distributed:
        reduce(flat).div_(world())
    i=0
    for p in policy.parameters():
        p.grad.copy_(flat[i:i+p.numel()].view_as(p))
        i+=p.numel()
    metrics=torch.stack((pl,vl,en,kl,((ratio-1).abs()>.2).float().mean(),
        sum(p.grad.square().sum() for p in (*policy.actor.parameters(),policy.std)).sqrt(),
        sum(p.grad.square().sum() for p in policy.critic.parameters()).sqrt())).detach()
    if distributed:
        reduce(metrics).div_(world())
    sync=perf_counter()-started
    if adaptive:
        k=float(metrics[3])
        for g in opt.param_groups:
            g["lr"]=max(1e-5,g["lr"]/1.5) if k>.032 else min(.01,g["lr"]*1.5) if 0<k<.008 else g["lr"]
    torch.nn.utils.clip_grad_norm_(policy.parameters(),1,error_if_nonfinite=True)
    opt.step()
    return metrics,sync

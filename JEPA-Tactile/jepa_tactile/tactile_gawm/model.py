"""Goal-independent recurrent tactile beliefs and grounded action prediction."""
import math

import torch
from torch import nn
from torch.nn import functional as F

LINKS = 16
SITES = 9
LATENT = 192
HIDDEN = 256
WEIGHTS = (4., .5, 1., .25, 1., .5, .25)
HORIZONS = {1: 1., 3: 1., 5: 1., 10: .5, 15: .5}


def columns(rotation):
    return rotation[..., :2].transpose(-2, -1).flatten(-2)


def matrix(six):
    a, b = six.float().reshape(*six.shape[:-1], 2, 3).unbind(-2)
    unit = a.new_tensor([1., 0., 0.])
    u = F.normalize(torch.where(a.norm(dim=-1, keepdim=True) > 1e-6, a, unit), dim=-1)
    residual = b - (u*b).sum(-1, keepdim=True)*u
    axis = F.one_hot(u.abs().argmin(-1), 3).float()
    fallback = axis - (axis*u).sum(-1, keepdim=True)*u
    v = F.normalize(torch.where(residual.norm(dim=-1, keepdim=True) > 1e-6, residual, fallback), dim=-1)
    return torch.stack((u, v, torch.linalg.cross(u, v)), -1)


def quaternion_matrix(q):
    w, x, y, z = F.normalize(q.float(), dim=-1).unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).unflatten(-1, (3, 3))


def relative(current, initial):
    return quaternion_matrix(current) @ quaternion_matrix(initial).transpose(-2, -1)


def distance(a, b):
    delta = a.float() @ b.float().transpose(-2, -1)
    x, y, z = delta[..., 2, 1]-delta[..., 1, 2], delta[..., 0, 2]-delta[..., 2, 0], delta[..., 1, 0]-delta[..., 0, 1]
    sin = torch.stack((x,y,z),-1).norm(dim=-1)*.5
    cos = (delta.diagonal(dim1=-1,dim2=-2).sum(-1)-1)*.5
    return torch.atan2(sin, cos)


def mlp(*sizes, activation=nn.SiLU):
    layers = []
    for i in range(len(sizes)-1):
        layers.append(nn.Linear(sizes[i],sizes[i+1]))
        if i+2<len(sizes):
            layers.append(activation())
    return nn.Sequential(*layers)


class ConditionedBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = nn.LayerNorm(width, elementwise_affine=False)
        self.second = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width,3*width,bias=False)
        self.output = nn.Linear(width,width)
        self.ff = mlp(width,4*width,width)
        self.modulation = nn.Linear(width,6*width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)

    def forward(self, x, action):
        s1,c1,g1,s2,c2,g2 = self.modulation(action).chunk(6,-1)
        q,k,v = self.qkv(self.first(x)*(1+c1)+s1).chunk(3,-1)
        def heads(t):
            return t.unflatten(-1,(6,-1)).transpose(1,2)
        y = F.scaled_dot_product_attention(heads(q),heads(k),heads(v),is_causal=True)
        x = x+g1*self.output(y.transpose(1,2).flatten(-2))
        return x+g2*self.ff(self.second(x)*(1+c2)+s2)


class World(nn.Module):
    def __init__(self, depth=6, information="strict"):
        super().__init__()
        self.depth = depth
        self.information = information
        self.register_buffer("force_scale",torch.ones(3)*.03)
        self.register_buffer("force_mean",torch.zeros(3))
        self.register_buffer("force_std",torch.ones(3))
        self.register_buffer("state_mean",torch.zeros(41))
        self.register_buffer("state_std",torch.ones(41))
        self.link = nn.Embedding(LINKS,16)
        self.sensor = mlp(SITES*4+16,64,64)
        self.global_touch = nn.Sequential(nn.Linear(LINKS*64,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,256))
        self.command = mlp(16,64,64)
        self.missing = nn.Parameter(torch.zeros(64))
        self.gru = nn.GRU(320+(38 if information!="strict" else 0),HIDDEN,batch_first=True)
        self.belief = nn.Sequential(nn.LayerNorm(HIDDEN),nn.Linear(HIDDEN,LATENT))
        self.action = mlp(16,LATENT,LATENT)
        self.position = nn.Parameter(torch.empty(3,LATENT).normal_(std=.02))
        self.blocks = nn.ModuleList(ConditionedBlock(LATENT) for _ in range(depth))
        self.predict = nn.Linear(LATENT,LATENT)
        self.align = mlp(2*LATENT,256,256,64)
        self.inverse = mlp(2*LATENT,512,512,16)
        self.sensory_inverse = mlp(512,512,512,16)

    def tactile(self, touch):
        t = touch.float().reshape(*touch.shape[:-1],LINKS,SITES,4)
        force, mask = t[...,:3], t[...,3:]>.5
        f = torch.sign(force)*torch.log1p(force.abs()/self.force_scale)
        f = torch.where(mask,(f-self.force_mean)/self.force_std,0.)
        masked = torch.cat((f,mask),-1).flatten(-2)
        identities = self.link.weight.expand(*touch.shape[:-1],LINKS,16)
        z = self.sensor(torch.cat((masked,identities),-1))
        return self.global_touch(z.flatten(-2))

    def step_inputs(self, touch_feature, previous, extra=None):
        x = torch.cat((touch_feature,self.command(previous)), -1)
        if self.information == "strict":
            if extra is not None:
                raise ValueError("The strict world cannot receive physical labels")
            return x
        if self.information == "slots-zero":
            return torch.cat((x,x.new_zeros((*x.shape[:-1],38))),-1)
        if extra is None:
            raise ValueError("Missing diagnostics")
        joint, rot = extra[..., :32], extra[..., 32:]
        if self.information == "orient":
            joint = torch.zeros_like(joint)
        elif self.information == "joint":
            rot = torch.zeros_like(rot)
        return torch.cat((x,joint,rot),-1)

    def observe(self,touch,previous,hidden=None,extra=None):
        raw,state=self.gru(self.step_inputs(self.tactile(touch),previous,extra),hidden)
        return self.belief(raw),state

    def transition(self,z,actions):
        n=z.shape[-2]
        if not 1<=n<=3 or actions.shape[:-1]!=z.shape[:-1]:
            raise ValueError("Expected 1 to 3 aligned latent-action pairs")
        x=z+self.position[-n:]
        a=self.action(actions)
        for block in self.blocks:
            x=block(x,a)
        return self.predict(x[...,-1,:])

    def physical(self,previous,current):
        return self.align(torch.cat((previous,current),-1))

    def inverse_prediction(self,raw_current,z_current,tactile_next,diagnostic=None,sensory=False,tactile_current=None):
        if sensory:
            return self.sensory_inverse(torch.cat((tactile_current,tactile_next),-1)).tanh()
        missing=self.missing.expand(*tactile_next.shape[:-1],-1)
        next_input=torch.cat((tactile_next,missing),-1)
        if self.information!="strict":
            # Never pass measured next-state diagnostics into masked IDM.
            next_input=torch.cat((next_input,next_input.new_zeros((*next_input.shape[:-1],38))),-1)
        raw,_=self.gru(next_input.reshape(-1,1,next_input.shape[-1]),raw_current.reshape(1,-1,HIDDEN).contiguous())
        auxiliary=self.belief(raw).reshape_as(z_current)
        return self.inverse(torch.cat((z_current,auxiliary),-1)).tanh()


class Proposal(nn.Module):
    def __init__(self):
        super().__init__()
        self.motor=mlp(LATENT+6+6+3+16+1,256,256,128,16,activation=nn.ELU)

    def forward(self,belief,physical,goal,previous,time):
        rotation=matrix(physical[...,:6])
        error=columns(rotation@goal.transpose(-2,-1))
        x=torch.cat((belief,columns(goal),error,physical[...,9:12],previous,time),-1)
        return self.motor(x).tanh()


def gaussian_projection(z):
    """SIGReg-style characteristic-function Gaussian projection discrepancy."""
    directions=F.normalize(torch.randn(z.shape[-1],128,device=z.device),dim=0)
    angles=torch.linspace(0,3,13,device=z.device)
    phase=(z@directions)[...,None]*angles
    target=torch.exp(-angles.square()/2)
    discrepancy=(phase.cos().mean(0)-target).square()+phase.sin().mean(0).square()
    return torch.trapezoid(discrepancy*target,angles,dim=-1).mean()

"""Factorized teacher and recurrent students with explicit observation boundaries."""
import torch
from torch import nn


def mlp(widths):
    layers=[]
    for i,(d,h) in enumerate(zip(widths,widths[1:])):
        layers.append(nn.Linear(d,h))
        if i<len(widths)-2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def factor_common(obs):
    return torch.cat((obs[...,:32],obs[...,108:124].clamp(-1,1),obs[...,124:142],
                      obs[...,48:52],obs[...,144:146]),-1)


def inherited_common(common):
    return torch.cat((common[...,:66],common[...,70:76]),-1)


class Factorized(nn.Module):
    def __init__(self,latent):
        super().__init__()
        self.latent=latent
        self.register_buffer('mean',torch.zeros(146))
        self.register_buffer('scale',torch.ones(146))
        self.register_buffer('latent_scale',torch.ones(latent))
        allowed=set(range(32))|set(range(108,142))|set(range(48,52))|set(range(144,146))
        self.register_buffer('privileged',torch.tensor([i for i in range(146) if i not in allowed]))
        self.common=mlp([72,256,256])
        self.encoder=mlp([146,256,128,latent])
        self.motor=mlp([256+latent,1024,512,256,128,16])

    def encode(self,obs):
        common=factor_common(obs)
        norm=(obs-self.mean)/self.scale
        x=torch.cat((common,norm.index_select(-1,self.privileged)),-1)
        return common,self.encoder(x)

    def forward(self,obs):
        common,z=self.encode(obs)
        return self.motor(torch.cat((self.common(common),z),-1))


class Student(nn.Module):
    def __init__(self,width,objective='D0',loss='A2',latent=0,mode='M0',temporal='gru',representation='raw'):
        super().__init__()
        self.objective=objective
        self.loss=loss
        self.latent=latent
        self.mode=mode
        self.temporal=temporal
        self.sensor_encoder=None
        if representation!='raw':
            if width<=76:
                raise ValueError('Sensor encoders require actual tactile channels')
            self.sensor_encoder=mlp([width-76,128,32])
            self.sensor_encoder.requires_grad_(representation in ('learned','finetune'))
            width=76+32
        self.embedding=mlp([width,256,256])
        self.memory=(nn.LSTM if temporal=='lstm' else nn.GRU)(256+latent*int(temporal=='ar'),256)
        self.orientation=nn.Linear(256,4)
        self.delta=nn.Linear(256,3)
        self.state=nn.Linear(256,9)
        if latent:
            self.z=mlp([256,256,128,latent])
            self.common=mlp([72,256,256])
            self.motor=mlp([256+latent,1024,512,256,128,16])
        else:
            self.motor=mlp([256,1024,512,256,128,16])

    def inherit(self,teacher):
        self.common.load_state_dict(teacher.common.state_dict())
        if self.mode!='M3':
            self.motor.load_state_dict(teacher.motor.state_dict())
        self.common.requires_grad_(False)
        self.motor.requires_grad_(self.mode not in ('M0','M1'))

    def initial(self,n,device):
        h=torch.zeros((1,n,256),device=device)
        if self.temporal=='lstm':
            return h,h.clone()
        if self.temporal=='ar':
            return h,torch.zeros((1,n,self.latent),device=device)
        return h

    def output(self,x,h):
        z=self.z(h) if self.latent else None
        u=torch.cat((self.common(inherited_common(x[...,:76])),z),-1) if self.latent else h
        raw=self.motor(u)
        if self.loss!='A0':
            raw=torch.tanh(raw)
        return raw,z,h

    def sequence(self,x,h,reset=None):
        feature=x if self.sensor_encoder is None else torch.cat((x[...,:76],self.sensor_encoder(x[...,76:])),dim=-1)
        emb=self.embedding(feature)
        if self.temporal!='ar' and (reset is None or not reset[1:].any()):
            states,h=self.memory(emb,h)
            return self.output(x,states),h
        states=[]
        for t,u in enumerate(emb):
            if reset is not None and t:
                h=mask_hidden(h,reset[t])
            if self.temporal=='ar':
                current,previous=h
                v,current=self.memory(torch.cat((u[None],previous),-1),current)
                h=current,self.z(v)
            else:
                v,h=self.memory(u[None],h)
            states.append(v[0])
        return self.output(x,torch.stack(states)),h


def mask_hidden(h,done):
    if isinstance(h,tuple):
        return tuple(mask_hidden(v,done) for v in h)
    return h.masked_fill(done[None,:,None],0.)


def select_hidden(h,ids):
    return tuple(select_hidden(v,ids) for v in h) if isinstance(h,tuple) else h[:,ids]


def load_factor(path,device):
    payload=torch.load(path,map_location=device,weights_only=True)
    model=Factorized(payload['latent']).to(device)
    model.load_state_dict(payload['model'])
    return model.eval()


def load_student(path,device):
    payload=torch.load(path,map_location=device,weights_only=True)
    model=Student(**payload['model_config']).to(device)
    model.load_state_dict(payload['model'])
    return model.eval(),payload

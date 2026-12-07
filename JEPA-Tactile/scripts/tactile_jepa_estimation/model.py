"""History encoder and executed-action predictors for tactile state estimation."""
import torch
from torch import nn


class HistoryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('center',torch.zeros(116))
        self.register_buffer('scale',torch.ones(116))
        self.embed=nn.Sequential(nn.Linear(116,128),nn.ELU(),nn.Linear(128,64),nn.ELU())
        self.memory=nn.GRU(64,32)

    def forward(self,x,memory=None):
        return self.memory(self.embed(((x-self.center)/self.scale).clamp(-12,12)),memory)


class Predict(nn.Module):
    def __init__(self,form):
        super().__init__()
        self.form=form
        context=0 if form=='observation' else 48 if form=='summary' else 32
        self.horizon=nn.Embedding(41,16)
        self.action=nn.GRU(16,32) if form=='ordered' else None
        if form=='recursive':
            self.step=nn.Sequential(nn.Linear(48,128),nn.ELU(),nn.Linear(128,32))
        else:
            self.model=nn.Sequential(nn.Linear(32+context+16,128),nn.ELU(),nn.Linear(128,32))

    def forward(self,z,a,horizons):
        if self.form=='recursive':
            state=z
            result={}
            for t,command in enumerate(a,1):
                state=state+.25*self.step(torch.cat((state,command),-1))
                if t in horizons:
                    result[t]=state
            return result
        hidden=self.action(a)[0] if self.action is not None else None
        result={}
        for h in horizons:
            e=self.horizon(torch.full((len(z),),h,device=z.device,dtype=torch.long))
            xs=[z,e]
            if hidden is not None:
                xs.append(hidden[h-1])
            elif self.form=='summary':
                xs.extend((a[0],a[:h].mean(0),a[h-1]))
            result[h]=self.model(torch.cat(xs,-1))
        return result

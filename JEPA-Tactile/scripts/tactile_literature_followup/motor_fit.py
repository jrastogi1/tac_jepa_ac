"""Fit a latent physical-action decoder on archived continuous specialist actions."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn


def network(widths):
    layers=[]
    for i,(a,b) in enumerate(zip(widths,widths[1:])):
        layers.append(nn.Linear(a,b))
        if i<len(widths)-2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def train(a):
    torch.set_num_threads(2)
    torch.manual_seed(7631)
    root=Path('runs/tactile-motion-tracking-and-control/corpus-full')
    features={k:[] for k in ('train','test')}
    truth={k:[] for k in features}
    episodes={k:0 for k in features}
    for controller in ('CT0','F6'):
        for meta in sorted((root/controller).glob('*/complete.json')):
            m=json.loads(meta.read_text())
            with np.load(meta.with_name('observations.npz')) as d:
                x=np.concatenate((d['common'][::3],d['F1'][::3]),-1)
                u=d['action'][::3]
                active=d['active'][::3]
                ids=np.asarray([int(hashlib.sha256(k.encode()).hexdigest()[:8],16)%5 for k in m['reset_ids']])
                for key,keep in [('train',ids!=0),('test',ids==0)]:
                    valid=active&keep[None]
                    features[key].append(x[valid].astype(np.float32))
                    truth[key].append(u[valid].astype(np.float32))
                    episodes[key]+=int(keep.sum())
    x={k:torch.as_tensor(np.concatenate(v),device='cuda') for k,v in features.items()}
    y={k:torch.as_tensor(np.concatenate(v),device='cuda') for k,v in truth.items()}
    width=x['train'].shape[-1]
    embed=network([width+16,256,128,16]).cuda()
    prior=network([width,256,128,8]).cuda()
    motor=network([width+8,512,256,16]).cuda()
    opt=torch.optim.AdamW([*embed.parameters(),*prior.parameters(),*motor.parameters()],lr=3e-4)
    begin=time.monotonic()
    for _ in range(a.updates):
        ids=torch.randint(len(x['train']),(1024,),device='cuda')
        inputs,targets=x['train'][ids],y['train'][ids]
        mean,logstd=embed(torch.cat((inputs,targets),-1)).chunk(2,-1)
        logstd=logstd.clamp(-5,2)
        z=mean+logstd.exp()*torch.randn_like(mean)
        estimate=motor(torch.cat((inputs,z),-1)).tanh()
        loss=(estimate-targets).square().mean()+.002*(mean.square()+2*logstd.exp().square()/2-1-2*logstd).mean()
        loss=loss+.05*(prior(inputs)-mean.detach()).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    result=[]
    with torch.inference_mode():
        for inputs,targets in zip(x['test'].split(8192),y['test'].split(8192),strict=True):
            posterior=embed(torch.cat((inputs,targets),-1))[...,:8]
            codes=(posterior,prior(inputs),torch.zeros_like(posterior))
            result.append(torch.stack([(motor(torch.cat((inputs,z),-1)).tanh()-targets).square().mean(-1) for z in codes]))
    a.out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(decoder=motor.state_dict(),posterior=embed.state_dict(),prior=prior.state_dict(),
                    width=width,latent=8),a.out/'motor.pt')
    rmse=torch.cat(result,1).mean(-1).sqrt().tolist()
    report=dict(updates=a.updates,episodes=episodes,samples={k:len(v) for k,v in x.items()},
                normalized_action_rmse=dict(zip(('posterior','prior','zero_code'),rmse)),seconds=time.monotonic()-begin)
    tmp=a.out/'complete.tmp'
    tmp.write_text(json.dumps(report,allow_nan=False)+'\n')
    tmp.replace(a.out/'complete.json')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--updates',type=int,default=2000)
    train(p.parse_args())

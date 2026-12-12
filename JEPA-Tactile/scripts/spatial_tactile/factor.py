"""Train privileged bottleneck controllers from the original physical demonstrations."""
import argparse
import json
from pathlib import Path
import time

from base import OLD, atomic, physical_action
from clone import load
from models import Factorized, load_factor
import torch


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    start=time.monotonic()
    data,_,_=load('P1',0,a.seed,OLD/'data',[])
    train,validation=data['train'],data['validation']
    net=Factorized(a.latent).to(a.device)
    device=a.device
    net.mean.copy_(train[0].mean(0))
    net.scale.copy_(train[0].std(0).clamp_min(.01))
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4)
    a.output.mkdir(parents=True,exist_ok=True)
    step=0
    best=float('inf')

    def loss(batch):
        x,y,lo,hi=(v.to(device) for v in batch)
        pred=net(x)
        raw=(pred-y).square().mean()
        phys=(physical_action(pred,lo,hi)-physical_action(y,lo,hi)).square().mean()
        return (raw if a.loss=='A0' else phys),phys

    while step<a.steps:
        ids=torch.randperm(len(train[0]))
        for idx in ids.split(a.batch):
            obj,_=loss([v[idx] for v in train])
            opt.zero_grad()
            obj.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            step+=1
            if step%1000==0 or step==a.steps:
                with torch.no_grad():
                    result=[loss(b) for b in zip(*(v.split(2048) for v in validation))]
                    score=sum(float(v[0]) for v in result)/len(result)
                    rmse=(sum(float(v[1]) for v in result)/len(result))**.5
                    zs=[net.encode(x.to(device))[1] for x in train[0][::64].split(2048)]
                    z=torch.cat(zs)
                    net.latent_scale.copy_(z.std(0).clamp_min(.01))
                row=dict(step=step,objective=score,target_rmse_rad=rmse,train_objective=float(obj.detach()))
                with (a.output/'learning.jsonl').open('a') as handle:
                    handle.write(json.dumps(row,allow_nan=False)+'\n')
                names=[]
                if score<best:
                    best=score
                    names.append('best')
                if step in (5000,10000,25000,50000,a.steps):
                    names.append(f'step-{step:06d}')
                for name in names:
                    target=a.output/(name+'.pt')
                    pending=target.with_suffix('.tmp')
                    torch.save(dict(model=net.state_dict(),latent=a.latent,step=step,loss=a.loss,
                                    optimizer=opt.state_dict()),pending)
                    load_factor(pending,'cpu')
                    pending.replace(target)
                print(row,flush=True)
            if step>=a.steps:
                break
    atomic(a.output/'complete.json',dict(latent=a.latent,updates=step,loss=a.loss,
            training_transitions=len(train[0]),validation_transitions=len(validation[0]),
            seconds=time.monotonic()-start,checkpoint=str(a.output/'best.pt')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--latent',type=int,choices=(8,16,32),default=32)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--loss',choices=('A0','A2'),default='A0')
    p.add_argument('--steps',type=int,default=50000)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--seed',type=int,default=5501)
    main(p.parse_args())

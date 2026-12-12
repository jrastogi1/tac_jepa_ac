"""Contiguous offline action or privileged-latent student initialization."""
import argparse
import functools
import json
from pathlib import Path
import time

from base import atomic
from dagger import penalties
from models import Student,load_factor
import numpy as np
from sensor import WIDTHS
from sensors import split
import torch


class Replay:
    def __init__(self,root,sensor):
        self.data=[]
        self.sensor=sensor
        for p in sorted(root.glob('*/shard-*/complete.json')):
            meta=json.loads(p.read_text())
            ids=[i for i,key in enumerate(meta['reset_ids']) if split(key)=='train']
            if ids:
                self.data.append((p.parent/'transitions.npz',ids))

    @functools.lru_cache(maxsize=2)
    def load(self,i):
        p,lanes=self.data[i]
        with np.load(p) as f:
            common=f['common'][:,lanes]
            x=np.concatenate((common,f[self.sensor][:,lanes].astype(np.float32)),axis=-1)
            return tuple(torch.from_numpy(v) for v in (x,*(f[k][:,lanes] for k in
                ('privileged','state','raw','target','active')),f['lo'][lanes],f['hi'][lanes]))


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    start=time.monotonic()
    replay=Replay(a.data,a.sensor)
    factor=load_factor(a.factor,a.device) if a.factor else None
    config=dict(width=76+WIDTHS[a.sensor],objective='D0',loss='A2',latent=factor.latent if factor else 0,
                mode=a.motor,temporal='gru')
    student=Student(**config).to(a.device)
    if factor:
        student.inherit(factor)
    optimizer=torch.optim.AdamW(student.parameters(),lr=3e-4)
    a.output.mkdir(parents=True,exist_ok=True)
    step=targets=0
    while step<a.steps:
        for i in torch.randperm(len(replay.data)).tolist():
            x,p,state,y,target,valid,lo,hi=replay.load(i)
            for ids in torch.randperm(x.shape[1]).split(a.batch):
                h=student.initial(len(ids),a.device)
                limits=(lo[ids].to(a.device),hi[ids].to(a.device))
                for t in range(0,len(x),64):
                    select=(slice(t,t+64),ids)
                    mask=valid[select].to(a.device)
                    if not mask.any():
                        break
                    inp,full,labels,command,physical=[z[select].to(a.device) for z in (x,p,state,y,target)]
                    with torch.no_grad():
                        code=factor.encode(full)[1] if factor else full[...,:0]
                    pred,h=student.sequence(inp,h)
                    # Apply per-joint limits to active rows, never to padded tail states.
                    lower,upper=(z.expand(len(inp),-1,-1)[mask] for z in limits)
                    active_pred=tuple(v[mask] if v is not None else None for v in pred)
                    loss,_=penalties(student,active_pred,command[mask],physical[mask],labels[mask],None,
                        code[mask],(lower,upper),factor.latent_scale if factor else None,a.latent_objective)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(),1,error_if_nonfinite=True)
                    optimizer.step()
                    h=h.detach()
                    step+=1
                    targets+=int(mask.sum())
                    if step>=a.steps:
                        break
                if step>=a.steps:
                    break
            if step>=a.steps:
                break
    path=a.output/'student.pt'
    tmp=path.with_suffix('.tmp')
    torch.save(dict(model=student.state_dict(),model_config=config,step=step),tmp)
    tmp.replace(path)
    atomic(a.output/'complete.json',dict(checkpoint=str(path),optimizer_steps=step,labeled_examples=targets,
                seconds=time.monotonic()-start,sensor=a.sensor))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--factor',type=Path)
    p.add_argument('--sensor',choices=WIDTHS,required=True)
    p.add_argument('--latent-objective',choices=('LD0','LD1','LD2','LD3'),default='LD1')
    p.add_argument('--motor',choices=('M0','M1','M2','M3'),default='M0')
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--seed',type=int,default=5501)
    main(p.parse_args())

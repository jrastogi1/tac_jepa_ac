"""Exact privileged BC controls, parametrization and physical loss comparisons."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from common import OLD, FrozenTeacher, physical_action, public
from sensors import split


def inputs(variant,obs,visible,force):
    if variant in ('P1','P2'):
        return obs
    if variant=='P3':
        return torch.cat((visible,obs[...,35:39]),-1)
    if variant=='P4':
        return torch.cat((visible,obs[...,32:39]),-1)
    if variant=='P5':
        return torch.cat((visible,obs[...,32:45]),-1)
    if variant=='P6':
        return torch.cat((visible,force.flatten(-2)),-1)
    return torch.cat((visible,force.flatten(-2),obs[...,32:45]),-1)


class Clone(nn.Module):
    def __init__(self,variant,dim,head):
        super().__init__()
        self.variant=variant
        self.head=head
        self.register_buffer('center',torch.zeros(dim))
        self.register_buffer('scale',torch.ones(dim))
        sizes=[dim,*([1024,512,256,128] if variant=='P1' else [256,128]),16]
        layers=[]
        for i,(a,b) in enumerate(zip(sizes,sizes[1:])):
            layers.append(nn.Linear(a,b))
            if i<len(sizes)-2:
                layers.append(nn.ELU())
        self.net=nn.Sequential(*layers)

    def forward(self,x):
        x=self.net((x-self.center)/self.scale)
        return x.tanh() if self.head=='bounded' else x

    def rollout(self,obs,visible,force):
        return self(inputs(self.variant,obs,visible,force))


def restore(path,device):
    bundle=torch.load(path,map_location=device,weights_only=False)
    m=Clone(**bundle['config']).to(device)
    m.load_state_dict(bundle['model'])
    return m.eval()


def load(variant,nmem,seed,root,aggregation):
    paths=sorted(root.glob('demonstrations-*/shard-*/complete.json'))
    rng=np.random.default_rng(seed)
    targets={}
    candidates=[]
    for p in paths:
        source=json.loads(p.read_text())
        if source['panel']=='successive':
            continue
        entries=source['episodes']
        candidates.extend((p,r['lane']) for r in entries if split(r['reset_hash'])=='train')
    memorize=[candidates[i] for i in rng.permutation(len(candidates))[:nmem]]
    by_file={}
    for p,lane in memorize:
        by_file.setdefault(str(p),[]).append(lane)
    for path in paths:
        rows=json.loads(path.read_text())['episodes']
        with np.load(path.parent/'privileged-labels.npz') as p, np.load(path.parent/'student-inputs.npz') as d, np.load(path.parent/'initial.npz') as initial:
            mask=p['active']; privileged=p['privileged']; teacher=p['teacher_mean']
            visible=d['proprio']; force=d['tactile']; lo,hi=initial['lo'],initial['hi']
            groups=np.array([split(r['reset_hash']) for r in rows])
            for stage in ('train','validation'):
                kept=groups==stage
                if nmem and stage=='train':
                    kept &= np.isin(np.arange(len(kept)),by_file.get(str(path),[]))
                t,i=np.where(mask & kept[None,:])
                if not len(t):
                    continue
                x=inputs(variant,*(torch.from_numpy(z[t,i]) for z in (privileged,visible,force)))
                items=(x,torch.from_numpy(teacher[t,i]),torch.from_numpy(lo[i]),torch.from_numpy(hi[i]))
                targets.setdefault(stage,[]).append(items)
    extra=0
    for p in aggregation:
        with np.load(p) as data:
            t,i=np.where(data['active'])
            x=inputs(variant,*(torch.from_numpy(data[k][t,i]) for k in ('privileged','proprio','force')))
            targets['train'].append((x,torch.from_numpy(data['teacher'][t,i]),
                                     torch.from_numpy(data['lo'][i]),torch.from_numpy(data['hi'][i])))
            extra+=len(t)
    dataset={s:[torch.cat(v) for v in zip(*items)] for s,items in targets.items()}
    return dataset,by_file,extra


def objective(pred,y,lo,hi,which,head):
    if which=='raw':
        return (pred-y).square().mean()
    if which in ('physical','huber'):
        d=physical_action(pred,lo,hi)-physical_action(y,lo,hi)
        return d.square().mean() if which=='physical' else nn.functional.huber_loss(d,torch.zeros_like(d),delta=.1)
    return (pred.clamp(-1,1)-y.clamp(-1,1)).square().mean()


def metrics(model,table,batch,device,which,head):
    totals=np.zeros(3)
    with torch.inference_mode():
        for i in range(0,len(table[0]),batch):
            x,y,lo,hi=[z[i:i+batch].to(device) for z in table]
            pred=model(x)
            command=physical_action(pred,lo,hi)-physical_action(y,lo,hi)
            totals+=len(x)*np.array([float(objective(pred,y,lo,hi,which,head)),
              float((pred.clamp(-1,1)-y.clamp(-1,1)).square().mean()),float(command.square().mean())])
    v=totals/len(table[0])
    return dict(objective=float(v[0]),clipped_rmse=float(np.sqrt(v[1])),target_rmse_rad=float(np.sqrt(v[2])))


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    started=time.monotonic()
    dataset,memorized,additional=load(a.variant,a.memorize,a.seed,a.data,a.aggregate)
    x,y,*_=dataset['train']
    config=dict(variant=a.variant,dim=x.shape[-1],head=a.head)
    model=Clone(**config).to(a.device)
    if a.variant in ('P1','P2'):
        frozen=FrozenTeacher()
        model.center.copy_(frozen.mean.squeeze(0))
        model.scale.copy_(frozen.std.squeeze(0)+.01)
    else:
        model.center.copy_(x.mean(0))
        model.scale.copy_(x.std(0).clamp_min(.01))
    if a.initialize:
        initial=restore(a.initialize,a.device)
        if (initial.variant,initial.head)!=(a.variant,a.head):
            raise ValueError('Warm-start clone has a different input or output schema')
        model.load_state_dict(initial.state_dict())
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0003)
    a.output.mkdir(parents=True,exist_ok=False)
    rng=torch.Generator().manual_seed(a.seed)
    step=epoch=total_seen=0
    best=float('inf')
    stale=0
    while step<a.steps:
        chosen=torch.randperm(len(x),generator=rng)
        epoch+=1
        for i in range(0,len(chosen),a.batch):
            ix=chosen[i:i+a.batch]
            s,t,lo,hi=[z[ix].to(a.device) for z in dataset['train']]
            loss=objective(model(s),t,lo,hi,a.loss,a.head)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            step+=1
            total_seen+=len(ix)
            if step%a.log_interval==0 or step==a.steps:
                val=metrics(model,dataset['validation'],2048,a.device,a.loss,a.head)
                log=dict(step=step,epoch=epoch,targets_seen=total_seen,
                         current_epoch_distinct_windows=i+len(ix),train_objective=float(loss),validation=val)
                with (a.output/'learning.jsonl').open('a') as f:
                    f.write(json.dumps(log,allow_nan=False)+'\n')
                print(json.dumps(log),flush=True)
                bundle=dict(config=config,model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,
                            torch_rng=rng.get_state(),dataset=str(a.data))
                improved=val['objective']<best-1e-6
                if improved:
                    best=val['objective']
                    stale=0
                else:
                    stale+=1
                names=(['best.pt'] if improved else [])+([f'step-{step:06d}.pt'] if step in (5000,10000,25000,50000,100000) or step==a.steps else [])
                for name in names:
                    f=a.output/name
                    tmp=f.with_suffix('.tmp')
                    torch.save(bundle,tmp)
                    restore(tmp,'cpu')
                    tmp.replace(f)
                if step>=min(a.steps,25000) and stale>=8 and not a.memorize:
                    break
            if step>=a.steps:
                break
        if step>=min(a.steps,25000) and stale>=8 and not a.memorize:
            break
    saved=restore(a.output/'best.pt',a.device)
    report=dict(variant=a.variant,head=a.head,loss=a.loss,updates=step,
                targets_seen=total_seen,train_decisions=len(x),validation_decisions=len(dataset['validation'][0]),
                aggregated_decisions=additional,aggregation_files=[str(p) for p in a.aggregate],
                per_window_targets=1,cycles_started=epoch,memorized_lanes=memorized,
                validation=metrics(saved,dataset['validation'],2048,a.device,a.loss,a.head),
                train=metrics(saved,dataset['train'],2048,a.device,a.loss,a.head),
                elapsed_seconds=time.monotonic()-started)
    (a.output/'complete.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',choices=[f'P{i}' for i in range(1,8)],required=True)
    p.add_argument('--head',choices=['bounded','raw'],default='bounded')
    p.add_argument('--loss',choices=['clipped','raw','physical','huber'],default='clipped')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data',type=Path,default=OLD/'data')
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--steps',type=int,default=100000)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--log-interval',type=int,default=1000)
    p.add_argument('--seed',type=int,default=5401)
    p.add_argument('--memorize',type=int,choices=(0,16,64,256),default=0)
    p.add_argument('--aggregate',nargs='*',type=Path,default=[])
    p.add_argument('--initialize',type=Path)
    a=p.parse_args()
    if a.loss=='raw' and a.head!='raw':
        p.error('Unbounded action MSE requires an unbounded head')
    main(a)

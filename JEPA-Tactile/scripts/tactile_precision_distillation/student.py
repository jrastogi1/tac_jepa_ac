"""Causal students, imitation, and matched tactile representation pretraining."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from sensors import split

HORIZONS = (1,5,10,20)


class Normalizer(nn.Module):
    def __init__(self,shape):
        super().__init__()
        self.register_buffer('mean',torch.zeros(shape))
        self.register_buffer('std',torch.ones(shape))

    def forward(self,x):
        return ((x-self.mean)/self.std).clamp(-12,12)


class Encoder(nn.Module):
    def __init__(self,width=32):
        super().__init__()
        self.normalize = Normalizer((16,3))
        self.features = nn.Sequential(nn.Linear(48,128),nn.ELU(),nn.Linear(128,width))

    def forward(self,x):
        return self.features(self.normalize(x).flatten(-2))


class Student(nn.Module):
    def __init__(self,variant,prop_dim=74,width=32):
        super().__init__()
        self.variant = variant
        self.proprio_norm = Normalizer((prop_dim,))
        self.force_norm = Normalizer((16,3))
        self.encoder = Encoder(width) if variant in (5,6,7,8,9) else None
        if self.encoder is not None:
            self.encoder.requires_grad_(variant==9)
        inputs = prop_dim + (0 if variant in (1,3) else 48 if variant in (2,4) else width)
        self.temporal = nn.GRU(inputs,128,batch_first=True) if variant in (3,4,5,6,7,8,9) else None
        self.head = nn.Sequential(nn.Linear(128 if self.temporal is not None else inputs,256),
                                  nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,16),nn.Tanh())

    def forward(self,proprio,forces):
        proprio = self.proprio_norm(proprio)
        if self.variant not in (1,3):
            tactile = self.encoder(forces) if self.encoder is not None else self.force_norm(forces).flatten(-2)
            proprio = torch.cat((proprio,tactile),dim=-1)
        if self.temporal is not None:
            proprio,_ = self.temporal(proprio)
        return self.head(proprio[:,-1])


class Shard:
    def __init__(self,path):
        self.path = path
        panel = json.loads((path.parent/'complete.json').read_text())
        if not panel.get('teacher_collection') or panel['bank']!='teacher':
            raise ValueError(f'Unexpected artifact in imitation data: {path}')
        with np.load(path) as f:
            self.proprio,self.force,self.next_force = (f[k] for k in ('proprio','tactile','next_tactile'))
        with np.load(path.parent/'privileged-labels.npz') as f:
            self.teacher,self.executed,self.active = (f[k] for k in ('teacher_mean','executed','active'))
        with np.load(path.parent/'initial.npz') as f:
            self.span = (f['hi']-f['lo'])/2
        self.episode_splits = np.array([split(row['reset_hash']) for row in panel['episodes']])
        self.lane_indices = {label:np.where(self.active & (self.episode_splits==label)[None])
                             for label in ('train','validation','test')}
        self.teacher = np.clip(self.teacher,-1,1)
        self.executed = np.clip(self.executed,-1,1)

    def batch(self,stage,hist,batch,size,rng,device):
        t,lanes = self.lane_indices[stage]
        order = rng.permutation(len(t))[:batch*size]
        for start in range(0,len(order),batch):
            ix = order[start:start+batch]
            tick,lane = t[ix],lanes[ix]
            ts = np.maximum(tick[:,None]+np.arange(1-hist,1)[None],0)
            yield tick,lane,[torch.as_tensor(x,device=device,dtype=torch.float32)
                            for x in (self.proprio[ts,lane[:,None]],self.force[ts,lane[:,None]],
                                      self.teacher[tick,lane],self.span[lane])]

    def future(self,tick,lane,h,device):
        u = tick+h-1
        exists = u<self.active.shape[0]
        u = np.clip(u,0,self.active.shape[0]-1)
        # Episodes occupy a contiguous active prefix in each lane.
        valid = torch.as_tensor(exists & self.active[u,lane],device=device)
        future = torch.as_tensor(self.next_force[u,lane],device=device)
        offsets = np.minimum(tick[:,None]+np.arange(h)[None],self.active.shape[0]-1)
        action = self.executed[offsets,lane[:,None]]
        context = np.concatenate((action[:,0],action.mean(1),action[:,-1]),axis=-1)
        return valid,future,torch.as_tensor(context,device=device)


def shard_files(roots):
    files = sorted({f for root in roots for f in root.rglob('student-inputs.npz')
                    if (f.parent/'complete.json').is_file()})
    if not files:
        raise ValueError('No completed teacher trajectories')
    return files


def load_shards(roots):
    return [Shard(path) for path in shard_files(roots)]


def fit_normalizers(shards, prop=None, force=None):
    for name,normalizer in [('proprio',prop),('force',force)]:
        if normalizer is None:
            continue
        n = 0
        total = np.zeros(tuple(normalizer.mean.shape),dtype=np.float64)
        square = np.zeros_like(total)
        for shard in shards:
            x = getattr(shard,name)[shard.lane_indices['train']]
            total += x.sum(0,dtype=np.float64)
            square += np.square(x).sum(0,dtype=np.float64)
            n += len(x)
        if not n:
            raise ValueError('Training split is empty')
        mean = total/n
        std = np.sqrt(np.maximum(square/n-mean**2,1e-4))
        normalizer.mean.copy_(torch.as_tensor(mean,device=normalizer.mean.device))
        normalizer.std.copy_(torch.as_tensor(std,device=normalizer.std.device))


def pretrain(args,shards,rng):
    student = Encoder().to(args.device)
    fit_normalizers(shards,force=student.normalize)
    target = copy.deepcopy(student).requires_grad_(False)
    hs = (1,) if args.single_horizon else HORIZONS
    if args.variant == 6:
        decoder = nn.Sequential(nn.Linear(32,128),nn.ELU(),nn.Linear(128,48)).to(args.device)
        heads = None
        params = list(decoder.parameters())
    else:
        heads = nn.ModuleDict({str(h):nn.Sequential(nn.Linear(32+48*int(args.variant==8),128),
                                 nn.ELU(),nn.Linear(128,32)) for h in hs}).to(args.device)
        params = list(heads.parameters())
    optimizer = torch.optim.AdamW([*student.parameters(),*params],lr=3e-4)
    records = []
    steps = 0
    for _ in range(args.epochs):
        summary = {}
        for stage in ('train','validation'):
            metrics = []
            for sh in rng.permutation(shards):
                for tick,lane,(_,f,_,_) in sh.batch(stage,1,args.batch,args.steps,rng,args.device):
                    with torch.set_grad_enabled(stage=='train'):
                        current = f[:,-1]
                        mask = torch.rand((*current.shape[:-1],1),device=current.device)>.25
                        z = student(current*mask) if stage=='train' else student(current)
                        metrics_row = {}
                        if args.variant==6:
                            loss = (decoder(z)-student.normalize(current).flatten(-2)).square().mean()
                            metrics_row['reconstruction'] = float(loss.detach())
                        else:
                            terms = []
                            for h in hs:
                                keep,future,act = sh.future(tick,lane,h,args.device)
                                if not bool(keep.any()):
                                    continue
                                zv = z[keep]
                                tv = target(future[keep]).detach()
                                av = act[keep]
                                x = torch.cat((zv,av),dim=-1) if args.variant==8 else zv
                                prediction = heads[str(h)](x)
                                term = (prediction-tv).square().mean()
                                terms.append(term)
                                metrics_row[f'mse_{h}'] = float(term.detach())
                                if stage=='validation':
                                    persist = target(current[keep]).detach()
                                    metrics_row[f'persistence_{h}'] = float((persist-tv).square().mean())
                                    if args.variant==8:
                                        x = torch.cat((zv,av.roll(1,dims=0)),dim=-1)
                                        metrics_row[f'shuffled_action_{h}'] = float((heads[str(h)](x)-tv).square().mean())
                            if not terms:
                                continue
                            loss = torch.stack(terms).mean()+.1*(1-z.std(dim=0,unbiased=False)).clamp_min(0).mean()
                        if stage=='train':
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()
                            steps += 1
                            with torch.no_grad():
                                for slow,fast in zip(target.parameters(),student.parameters()):
                                    slow.lerp_(fast,.01)
                        else:
                            variance = z.var(0,unbiased=False)
                            eig = torch.linalg.svdvals(torch.cov(z.T)) if len(z)>1 else variance
                            p = eig/eig.sum().clamp_min(1e-9)
                            metrics_row.update(embedding_variance=float(variance.mean()),
                                effective_rank=float(torch.exp(-(p*p.clamp_min(1e-9).log()).sum())),
                                mean_pairwise_cosine=float(nn.functional.cosine_similarity(z,z.roll(1,0)).mean()))
                        metrics_row['loss'] = float(loss.detach())
                        metrics.append(metrics_row)
            summary[stage] = reduce_metrics(metrics)
        records.append(summary)
        print(json.dumps(dict(epoch=len(records),**summary)),flush=True)
    return dict(encoder=student.state_dict(),variant=args.variant,history=1,metrics=records,
                horizons=hs,optimizer_steps=steps)


def reduce_metrics(metrics):
    if not metrics:
        raise ValueError('No batches in the designated split')
    aggregate = {k:float(np.mean([r[k] for r in metrics if k in r])) for k in sorted({k for row in metrics for k in row})}
    if not np.isfinite(list(aggregate.values())).all():
        raise ValueError('Non-finite training or evaluation metric')
    return aggregate


def fit(args,shards,rng):
    model = Student(args.variant).to(args.device)
    if args.warm_start:
        warm = torch.load(args.warm_start,map_location=args.device,weights_only=True)
        if warm['variant']!=args.variant or warm['history']!=args.history:
            raise ValueError('Warm start requires compatible student variant and history')
        model.load_state_dict(warm['model'])
    else:
        fit_normalizers(shards,model.proprio_norm,model.force_norm)
        if args.variant==5:
            model.encoder.normalize.load_state_dict(model.force_norm.state_dict())
        if args.variant>=6:
            if not args.encoder:
                raise ValueError('This student requires a trained encoder')
            enc = torch.load(args.encoder,map_location=args.device,weights_only=True)
            if enc['variant']!=(7 if args.variant==9 else args.variant):
                raise ValueError('Encoder variant does not match the student')
            model.encoder.load_state_dict(enc['encoder'])
    optimize = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
    history = []
    steps = 0
    for _ in range(args.epochs):
        record = {}
        for stage in ('train','validation'):
            model.train(stage=='train')
            metrics = []
            for sh in rng.permutation(shards):
                for _,_,(proprio,forces,action,span) in sh.batch(stage,args.history,args.batch,args.steps,rng,args.device):
                    with torch.set_grad_enabled(stage=='train'):
                        prediction = model(proprio,forces)
                        loss = (prediction-action).square().mean()
                        physical_mse = ((prediction-action)*span).square().mean()
                        if stage=='train':
                            optimize.zero_grad()
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                            optimize.step()
                            steps += 1
                    metrics.append(dict(loss=float(loss.detach()),target_mse_rad2=float(physical_mse.detach())))
            record[stage] = reduce_metrics(metrics)
        print(json.dumps(dict(epoch=len(history)+1,**record)),flush=True)
        history.append(record)
    return dict(model=model.state_dict(),variant=args.variant,history=args.history,
                losses=history,optimizer_steps=steps)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['pretrain','fit'])
    p.add_argument('--data',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--variant',type=int,choices=range(1,10),required=True)
    p.add_argument('--encoder',type=Path)
    p.add_argument('--warm-start',type=Path)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--seed',type=int,default=3801)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--history',type=int,default=8)
    p.add_argument('--steps',type=int,default=24,help='Maximum minibatches per shard and epoch')
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--lr',type=float,default=3e-4)
    p.add_argument('--single-horizon',action='store_true')
    args=p.parse_args()
    if args.command=='pretrain' and args.variant not in (6,7,8):
        p.error('Pretraining is available for variants 6, 7, and 8')
    if args.output.exists():
        p.error('Output already exists')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    started = time.monotonic()
    shards = load_shards(args.data)
    rng = np.random.default_rng(args.seed)
    result = {'pretrain':pretrain,'fit':fit}[args.command](args,shards,rng)
    counts = {stage:dict(lanes=int(sum((s.episode_splits==stage).sum() for s in shards)),
                         decisions=sum(len(s.lane_indices[stage][0]) for s in shards))
              for stage in ('train','validation','test')}
    result.update(seed=args.seed,data=[str(x) for x in args.data],split_counts=counts,
                  elapsed_seconds=time.monotonic()-started)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp = args.output.with_suffix('.tmp')
    torch.save(result,tmp)
    torch.load(tmp,map_location='cpu',weights_only=True)
    tmp.replace(args.output)
    complete={k:v for k,v in result.items() if k not in ('model','encoder')}
    manifest=args.output.with_suffix('.manifest.tmp')
    manifest.write_text(json.dumps(complete,indent=2)+'\n')
    manifest.replace(args.output.with_suffix('.json'))


if __name__=='__main__':
    main()

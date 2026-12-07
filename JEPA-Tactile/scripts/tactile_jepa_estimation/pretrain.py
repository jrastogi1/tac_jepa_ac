"""Causal history JEPA on full executed-action prefixes."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

S=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(S/'tactile_state_estimation'))
from estimator import Corpus
from common import OLD
from model import HistoryEncoder, Predict


def load(root):
    corpus=Corpus(root)
    paths=sorted(root.glob('demonstrations-*/shard-*/privileged-labels.npz'))
    actions=[]
    for p in paths:
        with np.load(p) as f:
            actions.append(f['executed'].clip(-1,1))
    assert len(actions)==len(corpus.shards)
    return corpus.shards,actions


def batch(data,actions,labels,rng,maximum,device,n):
    # Use whole reset identities for the partition. Sample only fully valid causal prefixes.
    eligible=[]
    for i,(x,y,valid,splits,_) in enumerate(data):
        ticks=valid.sum(0)
        for j in np.flatnonzero((ticks>=maximum+32)&(splits==labels)):
            eligible.append((i,j,int(ticks[j])))
    indices=rng.choice(len(eligible),size=n,replace=False)
    x=[]; a=[]
    for k in indices:
        shard,lane,length=eligible[k]
        start=int(rng.integers(0,length-maximum-32+1))
        x.append(data[shard][0][start:start+32+maximum,lane])
        a.append(actions[shard][start+31:start+31+maximum,lane])
    return (torch.as_tensor(np.stack(x,axis=1),device=device),
            torch.as_tensor(np.stack(a,axis=1),device=device))


def score(net,target,predict,data,a,args,horizons,steps):
    stats=[]
    rng=np.random.default_rng(args.seed+5)
    with torch.no_grad():
        for _ in range(steps):
            x,acts=batch(data,a,'validation',rng,max(horizons),args.device,args.batch)
            z=net(x[:32])[0][-1]
            y=target(x)[0]
            real=predict(z,acts,horizons)
            shuffled=predict(z,acts.roll(1,1),horizons)
            zero=predict(z,torch.zeros_like(acts),horizons)
            values={}
            for h in horizons:
                ref=y[31+h]
                for key,m in [('correct',real[h]),('persistence',y[31]),('shuffled',shuffled[h]),('zero',zero[h])]:
                    values[f'{key}-{h}']=float((m-ref).square().mean())
            covariance=torch.cov(z.T)
            eig=torch.linalg.svdvals(covariance)
            var=eig/eig.sum().clamp_min(1e-9)
            values.update(effective_rank=float(torch.exp(-(var*var.clamp_min(1e-9).log()).sum())),
                          covariance=covariance.cpu().tolist(),singular_values=eig.cpu().tolist(),
                          mean_cosine=float(torch.nn.functional.cosine_similarity(z,z.roll(1,0)).mean()))
            stats.append(values)
    return {k:np.asarray([r[k] for r in stats]).mean(0).tolist() for k in stats[0]}


def main(args):
    torch.set_num_threads(2);torch.manual_seed(args.seed)
    data,actions=load(OLD/'data')
    net=HistoryEncoder().to(args.device)
    stat=np.concatenate([x[active & (split=='train')[None]][::16] for x,_,active,split,_ in data])
    net.center.copy_(torch.from_numpy(stat.mean(0)))
    net.scale.copy_(torch.from_numpy(stat.std(0).clip(.01)))
    target=copy.deepcopy(net).requires_grad_(False)
    predictor=Predict(args.form).to(args.device)
    opt=torch.optim.AdamW([*net.parameters(),*predictor.parameters()],lr=3e-4)
    rng=np.random.default_rng(args.seed)
    horizons=tuple(sorted(set(args.horizons)))
    maximum=max(horizons)
    if not 1<=min(horizons)<=maximum<=40:
        raise ValueError('Supported horizons are 1–40 decisions')
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.monotonic()
    report=[]
    for k in range(1,args.steps+1):
        x,a=batch(data,actions,'train',rng,maximum,args.device,args.batch)
        masked=x[:32].clone()
        keep=(torch.rand((1,x.shape[1],16,1),device=args.device)>.25)
        masked[...,68:] *= keep.expand(32,-1,-1,3).reshape(32,x.shape[1],48)
        z=net(masked)[0][-1]
        predictions=predictor(z,a,horizons)
        with torch.no_grad():future=target(x)[0]
        terms=[(predictions[h]-future[31+h]).square().mean() for h in horizons]
        loss=torch.stack(terms).mean()+.1*(1-z.std(0,unbiased=False)).clamp_min(0).mean()
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            for old,new in zip(target.parameters(),net.parameters()):
                old.lerp_(new,.01)
        if k%1000==0 or k==args.steps:
            result=dict(updates=k,training_loss=float(loss.detach()),
                        validation=score(net,target,predictor,data,actions,args,horizons,32))
            report.append(result)
            print(k,result['training_loss'],result['validation']['effective_rank'],flush=True)
    outcome=dict(seed=args.seed,context=32,horizons=horizons,predictor=args.form,updates=args.steps,
                 optimizer_steps=args.steps,train_sampled_contexts=args.steps*args.batch,
                 metrics=report,elapsed_seconds=time.monotonic()-started)
    payload=dict(encoder=net.state_dict(),target=target.state_dict(),predictor=predictor.state_dict(),
                 optimizer=opt.state_dict(),report=outcome)
    temp=args.output/'encoder.tmp';torch.save(payload,temp)
    torch.load(temp,map_location='cpu',weights_only=False)
    temp.replace(args.output/'encoder.pt')
    (args.output/'complete.json').write_text(json.dumps(outcome,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--form',choices=['observation','summary','ordered','recursive'],default='ordered')
    p.add_argument('--horizons',type=int,nargs='+',default=[1,5,10,20,40])
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--seed',type=int,default=5401)
    p.add_argument('--device',default='cuda:0')
    main(p.parse_args())

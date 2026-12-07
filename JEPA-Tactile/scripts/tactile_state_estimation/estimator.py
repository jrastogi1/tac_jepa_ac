"""Causal object-state estimators with episode-persistent memory and SO(3) tracking."""
import argparse
import copy
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tactile_control_diagnostics'))
from common import OLD, quat_conj, state_labels
from sensors import split
from student import Encoder
from task_math import angle, multiply

WINDOWS={'E1':1,'E2':1,'E3':8,'E4':32,'E5':128}
RECURSIVE={'E8','E9'}


def exp_rotation(v):
    n=v.norm(dim=-1,keepdim=True)
    return torch.cat(((n*.5).cos(),.5*torch.sinc(n/(2*math.pi))*v),dim=-1)


def normalize(q):
    return torch.nn.functional.normalize(q,dim=-1)


def integrate(delta,start):
    """Inclusive world-frame quaternion prefix products along time."""
    length=delta.shape[0]
    value=delta
    k=1
    while k<length:
        value=torch.cat((value[:k],multiply(value[k:],value[:-k])),0)
        k*=2
    return normalize(multiply(value,start.unsqueeze(0).expand_as(value)))


def cube_group(device):
    identity=torch.tensor([1.,0,0,0],device=device)
    generators=exp_rotation(torch.eye(3,device=device)*math.pi/2)
    discovered=[identity]
    for q in discovered:
        for g in generators:
            candidate=normalize(multiply(g,q))
            if all((candidate*x).sum().abs().item()<.99999 for x in discovered):
                discovered.append(candidate)
    assert len(discovered)==24
    return torch.stack(discovered)


class Estimate(nn.Module):
    def __init__(self,arch,hidden=256,representation='raw'):
        super().__init__()
        self.arch,self.hidden,self.representation=arch,hidden,representation
        self.history_encoded=representation.startswith('history-')
        if self.history_encoded:
            if arch!='E6':
                raise ValueError('History encoder deployment is implemented with the persistent E6 GRU')
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tactile_jepa_estimation'))
            from model import HistoryEncoder
            self.encoder=HistoryEncoder()
        else:
            self.encoder=Encoder() if representation!='raw' and arch not in ('E1','E9') else None
        if self.encoder is not None and representation not in ('learned','jepa-finetune','action-jepa-finetune'):
            self.encoder.requires_grad_(False)
        dimension=68 if arch in ('E1','E9') else 100 if self.encoder is not None else 116
        self.register_buffer('input_center',torch.zeros(dimension))
        self.register_buffer('input_scale',torch.ones(dimension))
        self.register_buffer('state_center',torch.zeros(9))
        self.register_buffer('state_scale',torch.ones(9))
        self.embedding=nn.Sequential(nn.Linear(dimension,hidden),nn.ELU(),nn.Linear(hidden,hidden),nn.ELU())
        self.memory=(nn.LSTM(hidden,hidden) if arch=='E7' else
                     nn.GRU(hidden,hidden) if arch not in ('E1','E2') else None)
        self.head=nn.Linear(hidden,12 if arch in RECURSIVE else 13)
        nn.init.normal_(self.head.weight,std=.004)
        nn.init.zeros_(self.head.bias)

    def features(self,x):
        if self.arch in ('E1','E9'):
            return x[...,:68]
        if self.encoder is None:
            return x
        if self.history_encoded:
            frames=x if x.ndim==3 else x.unsqueeze(0)
            z=self.encoder(frames)[0]
            return torch.cat((x[...,:68],z if x.ndim==3 else z[0]),-1)
        return torch.cat((x[...,:68],self.encoder(x[...,68:].reshape(*x.shape[:-1],16,3))),-1)

    def forward(self,x,h=None,orientation=None,at_reset=None,force_orientation=None):
        encoder_history=None
        if self.history_encoded:
            None_pair=(None,None)
            h,encoder_history=h if h is not None else None_pair
            code,encoder_history=self.encoder(x,encoder_history)
            feature=torch.cat((x[...,:68],code),-1)
        else:
            feature=self.features(x)
        y=self.embedding(((feature-self.input_center)/self.input_scale).clamp(-12,12))
        if self.memory is not None:
            y,h=self.memory(y,h)
        z=self.head(y)
        calibr=x[...,64:68]
        if self.arch in RECURSIVE:
            delta=exp_rotation(z[...,:3]*.1)
            if at_reset is not None:
                identity=delta.new_tensor([1,0,0,0])
                delta=torch.cat((torch.where(at_reset[:,None],identity,delta[0])[None],delta[1:]),0)
            start=calibr[0] if orientation is None else orientation
            q=integrate(delta,start)
            if force_orientation is not None:
                q=normalize(multiply(delta,force_orientation))
            rest=z[...,3:]
        else:
            delta=None
            q=normalize(multiply(normalize(z[...,:4]+z.new_tensor([1,0,0,0])),calibr))
            rest=z[...,4:]
        if self.history_encoded:
            h=(h,encoder_history)
        return torch.cat((q,rest*self.state_scale+self.state_center),-1),h,delta


class Tracker:
    def __init__(self,model,calibration):
        self.model=model
        self.calibration=calibration.clone()
        self.h=None
        self.q=calibration.clone()
        self.first=torch.ones(len(calibration),device=calibration.device,dtype=torch.bool)
        self.frames=[]
        self.pending=None

    def step(self,value):
        if self.model.arch=='E0':
            p=self.model.state_center.expand(len(value),9).clone()
            p[:,3:]=0
            return torch.cat((value[:,64:68],p),-1)
        if self.pending is not None:
            for frame in self.frames:
                frame[self.pending]=value[self.pending]
            self.pending=None
        window=WINDOWS.get(self.model.arch)
        if window and window>1:
            self.frames.append(value)
            self.frames=self.frames[-window:]
            x=torch.stack(self.frames)
            y,_,_=self.model(x)
        else:
            y,self.h,_=self.model(value[None],self.h,self.q,self.first)
        state=y[-1]
        self.q=state[:,:4]
        self.first.zero_()
        return state

    def reset_lanes(self,done,calibration=None):
        mask=done.bool()
        if calibration is not None:
            self.calibration[mask]=calibration[mask]
        self.q=torch.where(mask[:,None],self.calibration,self.q)
        self.first |= mask
        if self.h is not None:
            h=self.h if isinstance(self.h,tuple) else (self.h,)
            for a in h:
                a[:,mask]=0
        if self.frames:
            # Pad newly reset lanes with their first real post-reset sample.
            self.pending=mask.clone()
            for frame in self.frames:
                frame[mask]=0


def restore(path,device):
    payload=torch.load(path,map_location=device,weights_only=False)
    model=Estimate(**payload['model_config']).to(device)
    model.load_state_dict(payload['model_state_dict'])
    return model.eval()


class Corpus:
    def __init__(self,root):
        self.shards=[]
        for path in sorted(root.glob('demonstrations-*/shard-*/complete.json')):
            meta=json.loads(path.read_text())
            with np.load(path.parent/'student-inputs.npz') as f:
                p,force=f['proprio'],f['tactile']
            with np.load(path.parent/'privileged-labels.npz') as f:
                active=f['active']
                obs=f['privileged']
            x=np.concatenate((p[...,:64],p[...,66:70],force.reshape(*force.shape[:2],48)),axis=-1)
            y=state_labels(torch.from_numpy(obs)).numpy()
            splits=np.array([split(r['reset_hash']) for r in meta['episodes']])
            self.shards.append((x,y,active,splits,meta['episodes']))
        if not self.shards:
            raise ValueError(f'Missing original demonstrations at {root}')

    def groups(self,label,rng,batch,fraction=1.):
        order=rng.permutation(len(self.shards))
        for i in order:
            x,y,valid,splits,rows=self.shards[i]
            lanes=np.flatnonzero(splits==label)
            if fraction<1 and len(lanes):
                fixed=np.random.default_rng(6417+i).permutation(lanes)
                lanes=fixed[:max(1,round(len(fixed)*fraction))]
            lanes=rng.permutation(lanes)
            for offset in range(0,len(lanes),batch):
                pick=lanes[offset:offset+batch]
                yield x[:,pick],y[:,pick],valid[:,pick].copy(),[rows[j] for j in pick]


def losses(pred,truth,mask,scale,delta=None,previous=None):
    r=angle(pred[...,:4],truth[...,:4]).square()
    scaled=((pred[...,4:]-truth[...,4:])/scale).square()
    components=torch.stack((r,scaled[...,:3].mean(-1),scaled[...,3:6].mean(-1),scaled[...,6:].mean(-1)),-1)
    desired=components[mask].mean(0)
    loss=(desired*desired.new_tensor([1,1,.5,1])).sum()
    if delta is not None:
        earlier=torch.cat(((truth[0,:,:4] if previous is None else previous)[None],truth[:-1,:,:4]),0)
        truth_delta=multiply(truth[...,:4],quat_conj(earlier))
        loss=loss+.25*angle(delta[mask],truth_delta[mask]).square().mean()
    return loss,desired


@torch.no_grad()
def configure(model,corpus,device,fraction):
    s=[]
    y=[]
    for x,t,valid,_ in corpus.groups('train',np.random.default_rng(541),24,fraction):
        if model.history_encoded:
            tensor=torch.from_numpy(x).to(device)
            feature=model.features(tensor)
            s.append(feature[torch.from_numpy(valid).to(device)][::16])
        else:
            s.append(model.features(torch.from_numpy(x[valid][::16]).to(device)))
        y.append(torch.from_numpy(t[valid][::16,4:]).to(device))
    f,states=torch.cat(s),torch.cat(y)
    model.input_center.copy_(f.mean(0))
    model.input_scale.copy_(f.std(0).clamp_min(.01))
    model.state_center.copy_(states.mean(0))
    model.state_scale.copy_(states.std(0).clamp_min(.0001))


def iteration(model,corpus,label,args,optimizer=None,updated=0):
    angles=[]
    symmetry_angles=[]
    errors=[]
    times=[]
    magnitudes=[]
    switches=[]
    losses_metric=[]
    symmetry=cube_group(args.device) if optimizer is None else None
    rng=np.random.default_rng(args.seed+updated if optimizer is not None else args.seed+42)
    for ox,oy,active,rows in corpus.groups(label,rng,args.batch,args.fraction if optimizer is not None else 1.):
        x,y,mask=[torch.as_tensor(z,device=args.device) for z in (ox,oy,active)]
        if optimizer is None:
            with torch.no_grad():
                predictions=estimate_sequence(model,x)
                q,z=predictions[...,:4],y[...,:4]
                sample=q[mask]
                observed=z[mask]
                sym=multiply(observed[:,None].expand(-1,24,-1),symmetry[None].expand(len(sample),-1,-1))
                symmetry_angles.extend(torch.rad2deg(angle(sample[:,None].expand_as(sym),sym).min(1).values).cpu().tolist())
                angles.extend(torch.rad2deg(angle(sample,observed)).cpu().tolist())
                errors.extend((predictions[mask][:,4:]-y[mask][:,4:]).square().cpu().tolist())
                t,lane=np.where(active); times.extend((t/30).tolist())
                magnitudes.extend([abs(rows[i]['requested_angle']) for i in lane])
                on=(np.linalg.norm(ox[...,68:].reshape(*ox.shape[:2],16,3),axis=-1)>.05)
                flip=np.zeros(on.shape[:2],bool); flip[1:]=(on[1:]!=on[:-1]).any(-1)
                switches.extend(flip[active].tolist())
                losses_metric.append(float(losses(predictions,y,mask,model.state_scale)[0]))
            continue
        h=q=last=None
        window=WINDOWS.get(model.arch,args.tbptt)
        segment=max(window,16) if window==1 else window
        for start in range(0,len(x),segment):
            m=mask[start:start+segment]
            if not m.any():
                break
            first=torch.full((x.shape[1],),start==0,device=x.device,dtype=torch.bool)
            force=None
            window_model=model.arch in WINDOWS
            if model.arch in RECURSIVE and args.teacher_force and updated < args.teacher_force:
                likelihood=1-updated/max(1,args.teacher_force)
                if np.random.default_rng(updated+args.seed).random()<likelihood:
                    real=y[start:start+segment,:,:4]
                    force=torch.cat(((x[0,:,64:68] if last is None else last)[None],real[:-1]),0)
            z,h,delta=model(x[start:start+segment],None if window_model else h,q,first,force)
            actual=y[start:start+segment]
            loss,parts=losses(z,actual,m,model.state_scale,delta,last)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            updated+=1
            q=z[-1,:,:4].detach()
            last=actual[-1,:,:4]
            if h is not None:
                h=tuple(k.detach() for k in h) if isinstance(h,tuple) else h.detach()
            losses_metric.append(float(loss.detach()))
            if updated>=args.steps:
                return updated,dict(loss=float(np.mean(losses_metric)))
    if optimizer is not None:
        return updated,dict(loss=float(np.mean(losses_metric)))
    e=np.asarray(angles)
    def bins(values,edges):
        return {f'{lo}-{hi}':dict(n=int(mask.sum()),mean_deg=float(e[mask].mean()))
                for lo,hi in zip(edges[:-1],edges[1:]) if (mask:=(values>=lo)&(values<hi)).any()}
    metrics=dict(n=len(e),loss=float(np.mean(losses_metric)),mean_deg=float(e.mean()),
        median_deg=float(np.median(e)),percentiles=dict(zip(('p90','p95','p99'),np.percentile(e,[90,95,99]).tolist())),
        symmetry_aware_mean_deg=float(np.mean(symmetry_angles)),
        fractions={k:float(np.mean(e<=k)) for k in (1,2,5,10)},
        state_rmse=np.sqrt(np.mean(errors,axis=0)).tolist(),
        by_time_seconds=bins(np.asarray(times),[0,1,2,5,10,20.001]),
        by_goal_magnitude=bins(np.asarray(magnitudes),[0,30,60,90,120,150,180.001]))
    switches=np.asarray(switches,bool)
    metrics['contact_switch_mean_deg']=float(e[switches].mean()) if switches.any() else None
    return metrics


def estimate_sequence(model,x):
    if model.arch=='E0':
        pos=model.state_center.expand(*x.shape[:2],9).clone()
        pos[...,3:]=0
        return torch.cat((x[...,64:68],pos),-1)
    window=WINDOWS.get(model.arch)
    if window and window>1:
        track=Tracker(model,x[0,:,64:68])
        return torch.stack([track.step(frame) for frame in x])
    return model(x,at_reset=torch.ones(x.shape[1],device=x.device,dtype=torch.bool))[0]


def main(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    corpus=Corpus(args.data)
    settings=dict(arch=args.arch,hidden=args.hidden,representation=args.representation)
    model=Estimate(**settings).to(args.device)
    if args.encoder:
        state=torch.load(args.encoder,map_location=args.device,weights_only=True)
        model.encoder.load_state_dict(state['encoder'])
    configure(model,corpus,args.device,args.fraction)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0003)
    args.output.mkdir(parents=True,exist_ok=False)
    updates=0
    if args.resume:
        old=torch.load(args.resume,map_location=args.device,weights_only=False)
        if old['model_config']!=settings:
            raise ValueError('Estimator resume requires identical model and representation')
        model.load_state_dict(old['model_state_dict'])
        optimizer.load_state_dict(old['optimizer'])
        torch.set_rng_state(old['torch_rng'].cpu())
        updates=old['report']['updates']
        assert updates<args.steps
    started=time.monotonic()
    if args.arch!='E0':
        while updates<args.steps:
            updates,res=iteration(model,corpus,'train',args,optimizer,updates)
            print('steps',updates,res,flush=True)
    with torch.no_grad():
        val=iteration(model,corpus,'validation',args)
        test=iteration(model,corpus,'test',args)
    report=dict(updates=updates,training_seed=args.seed,model_config=settings,validation=val,test=test,
                elapsed_seconds=time.monotonic()-started,labeled_fraction=args.fraction,
                sequence_length=args.tbptt,teacher_forced_updates=args.teacher_force,
                state_scale=model.state_scale.cpu().tolist(),encoder=str(args.encoder) if args.encoder else None)
    target=args.output/'estimator.pt'
    torch.save(dict(model_config=settings,model_state_dict=model.state_dict(),optimizer=optimizer.state_dict(),
                    report=report,torch_rng=torch.get_rng_state()),target)
    restore(target,'cpu')
    (args.output/'complete.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--data',type=Path,default=OLD/'data')
    p.add_argument('--arch',choices=[f'E{i}' for i in range(10)],required=True)
    p.add_argument('--representation',default='raw')
    p.add_argument('--encoder',type=Path)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--hidden',type=int,default=256)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--steps',type=int,default=5000)
    p.add_argument('--tbptt',type=int,default=64)
    p.add_argument('--teacher-force',type=int,default=0)
    p.add_argument('--resume',type=Path)
    p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--seed',type=int,default=5401)
    main(p.parse_args())

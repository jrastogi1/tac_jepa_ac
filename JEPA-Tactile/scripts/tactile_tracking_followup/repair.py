"""Exact feedforward continuation, masked recurrent controls, and matched action losses."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from shared import FrozenTeacher, OLD, ORIENTATION_WIDTH, atomic, encode_orientation, launch, physical_action, sim
from common import policy_input
from clone import Clone, restore
from dagger import actor_input
from models import Student, load_student, mask_hidden, select_hidden
from sensor import Contact
from sensors import split

SEED=5501
MILESTONES=(8,39,77,191,382)


def blocks(oracle,length,representation='quat'):
    """Non-overlapping contiguous reset-specific blocks from the same expert corpus."""
    data={'train':[], 'validation':[]}
    for path in sorted((OLD/'data').glob('demonstrations-*/shard-*/complete.json')):
        rows=json.loads(path.read_text())['episodes']
        with np.load(path.parent/'privileged-labels.npz') as p, np.load(path.parent/'initial.npz') as limits:
            obs=p['privileged']
            act=p['teacher_mean']
            active=p['active']
            lo,hi=limits['lo'],limits['hi']
            if oracle=='O2':
                with np.load(path.parent/'student-inputs.npz') as public:
                    calibr=public['proprio'][...,66:70]
                    touch=public['tactile'].reshape(*active.shape,48)/20
                orientation=encode_orientation(torch.from_numpy(obs[...,52:56]),torch.from_numpy(obs[...,48:52]),representation)
                obs=np.concatenate((policy_input(torch.from_numpy(obs),torch.from_numpy(calibr)).numpy(),touch,orientation.numpy()),-1)
            for stage in data:
                lanes=np.array([i for i,row in enumerate(rows) if split(row['reset_hash'])==stage],dtype=int)
                for start in range(0,len(obs)-length+1,length):
                    yes=lanes[active[start+length-1,lanes]]
                    if len(yes):
                        data[stage].append(tuple(torch.from_numpy(v) for v in (
                            obs[start:start+length,yes].transpose(1,0,2),
                            act[start:start+length,yes].transpose(1,0,2),lo[yes],hi[yes])))
    if not all(data.values()):
        raise RuntimeError('Contiguous expert corpus has an empty split')
    return {key:tuple(torch.cat(v) for v in zip(*rows)) for key,rows in data.items()}


def components(raw,teacher,lo,hi):
    return ((raw-teacher).square().mean(),(raw.clamp(-1,1)-teacher.clamp(-1,1)).square().mean(),
            (physical_action(raw,lo,hi)-physical_action(teacher,lo,hi)).square().mean())


def loss_value(criterion,z,y,lo,hi,huber):
    if criterion=='L0':
        return (z-y).square().mean()
    if criterion=='L1':
        return (z.tanh()-y.clamp(-1,1)).square().mean()
    if criterion=='L2':
        return (physical_action(z.tanh(),lo,hi)-physical_action(y,lo,hi)).square().mean()
    if criterion=='L3':
        return nn.functional.huber_loss(z,y,delta=huber)
    if criterion=='L4':
        return (physical_action(z.tanh(),lo,hi)-physical_action(y,lo,hi)).square().mean()+.025*((z-y)/huber).square().mean()
    if criterion=='bounded-physical':
        return (physical_action(z,lo,hi)-physical_action(y,lo,hi)).square().mean()
    raise ValueError(criterion)


def train(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    device=a.device
    online=a.iterations>0
    recurrent=a.arch=='gru'
    warm=a.initialize
    if warm and recurrent:
        model,saved=load_student(warm,device)
        model_config=saved['model_config']
        manifest=saved['manifest']
    elif recurrent:
        loss='A2' if a.loss=='bounded-physical' else 'A0'
        model_config=dict(width=124+ORIENTATION_WIDTH[a.representation] if a.oracle=='O2' else 146,objective='D0',loss=loss)
        model=Student(**model_config).to(device)
        manifest=dict(sensor='F1' if a.oracle=='O2' else 'F0',oracle=a.oracle)
    else:
        if a.oracle!='O0':
            raise ValueError('Feedforward privileged comparison requires O0')
        model=restore(warm,device) if warm else Clone('P1',146,'raw').to(device)
        if not warm:
            expert=FrozenTeacher()
            model.center.copy_(expert.mean.squeeze(0))
            model.scale.copy_(expert.std.squeeze(0)+.01)
        model_config=dict(variant='P1',dim=146,head='bounded' if a.loss in ('L1','L2','L4') else 'raw')
        manifest=dict(sensor='F0',oracle='O0')
    model.train()
    expert=FrozenTeacher().to(device).eval() if online else None
    h=None
    if online:
        env,vec=sim(a.envs,a.seed,a.oracle=='O2')
        touch=Contact(env,{'F1'}) if a.oracle=='O2' else None
        vec.reset()
        obs=vec.get_observations()['policy']
        done=torch.ones(a.envs,device=device,dtype=torch.bool)
        h=model.initial(a.envs,device) if recurrent else None
        lo,hi=env.hand_dof_lower_limits.clone(),env.hand_dof_upper_limits.clone()
    length=(a.rollout if online else a.sequence) if recurrent else 1
    if a.representation!='quat':
        if warm:
            raise ValueError('Quaternion checkpoint requires its original input representation')
        manifest=dict(manifest,orientation_representation=a.representation)
    offline=blocks(a.oracle,length,a.representation)
    huber=float(torch.quantile(offline['train'][1][::8].abs().flatten(),.5).clamp_min(1.))
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    start=steps=seen=queries=0
    if a.resume:
        checkpoint=torch.load(a.resume,map_location=device,weights_only=True)
        model.load_state_dict(checkpoint['model'])
        opt.load_state_dict(checkpoint['optimizer'])
        for g in opt.param_groups:
            g['lr']=a.lr
        start,steps,seen,queries=checkpoint['accounting']
    a.output.mkdir(parents=True,exist_ok=True)
    configuration=dict(architecture=a.arch,oracle=a.oracle,loss=a.loss,lr=a.lr,batch=a.batch,replay=a.replay,
                       rollout=a.rollout,envs=a.envs if online else 0,seed=a.seed,sequence_length=length,
                       initialization=str(warm) if warm else None,huber_delta=huber,
                       resumed=str(a.resume) if a.resume else None)
    atomic(a.output/'manifest.json',configuration)
    began=time.monotonic()

    def logged(name,row):
        with (a.output/(name+'.jsonl')).open('a') as output:
            output.write(json.dumps(row,allow_nan=False)+'\n')

    def save(iteration):
        path=a.output/f'step-{(iteration if online else steps):06d}.pt'
        temp=path.with_suffix('.tmp')
        payload=dict(model=model.state_dict(),optimizer=opt.state_dict(),accounting=(iteration,steps,seen,queries),
                     configuration=configuration)
        if recurrent:
            evaluation_config=dict(model_config)
            if a.loss in ('L1','L2','L4'):
                evaluation_config['loss']='A2'
            payload.update(model_config=evaluation_config,manifest=manifest)
        else:
            payload['config']=model_config
        torch.save(payload,temp)
        valid=torch.load(temp,map_location='cpu',weights_only=True)
        assert valid['accounting']==(iteration,steps,seen,queries)
        temp.replace(path)
        return path

    def predict(x,initial=None,reset=None):
        if recurrent:
            return model.sequence(x,model.initial(x.shape[1],device) if initial is None else initial,reset)[0][0]
        # Apply the activation explicitly for each loss while preserving the unbounded parameterization.
        return model.net((x-model.center)/model.scale)

    def applied(x):
        return x.tanh() if a.loss in ('L1','L2','L4') else x

    def offline_pack(source,ids):
        x,y,lo_,hi_=[v[ids].to(device) for v in source]
        return x.transpose(0,1),y.transpose(0,1),lo_,hi_

    def update(x,y,lo_,hi_,initial=None,reset=None):
        nonlocal steps,seen
        param=model.motor[-1].weight if recurrent else model.net[-1].weight
        before=param.detach().clone()
        p=predict(x,initial,reset)
        loss=loss_value(a.loss,p,y,lo_,hi_,huber)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            error=components(applied(p),y,lo_,hi_)
            row=torch.stack((loss.detach(),grad,min_tensor(grad),*(e.detach() for e in error),
                             (param-before).norm(),(applied(p).abs()>=1).float().mean(),
                             (y.abs()>=1).float().mean()))
        steps+=1
        seen+=y.shape[0]*y.shape[1]
        return row

    def min_tensor(x):
        return x.clamp_max(1.)

    @torch.no_grad()
    def validation():
        source=offline['validation']
        ids=torch.arange(len(source[0]))
        if len(ids)>32000:
            ids=ids[::math.ceil(len(ids)/32000)]
        accum=torch.zeros(4,device=device)
        for batch in ids.split(max(1,4096//length)):
            x,y,lo_,hi_=offline_pack(source,batch)
            p=predict(x)
            accum+=len(batch)*torch.stack((loss_value(a.loss,p,y,lo_,hi_,huber),*components(applied(p),y,lo_,hi_)))
        return (accum/len(ids)).cpu().tolist()

    table=offline['train']
    window=min(max(1,a.batch//length),len(table[0]))
    last=None
    if not online:
        for i in range(1,a.steps+1):
            ids=torch.randint(len(table[0]),(window,))
            row=update(*offline_pack(table,ids))
            if i%100==0 or i==a.steps:
                logged('training',dict(optimizer_steps=i,supervised_targets=seen,metrics=row.cpu().tolist()))
            if i in (1000,5000,10000,a.steps):
                path=save(0)
                last=dict(optimizer_steps=i,expert_queries=0,supervised_targets=seen,validation=validation(),
                          checkpoint=str(path),elapsed_seconds=time.monotonic()-began)
                logged('validation',last)
    else:
        for i in range(start+1,a.iterations+1):
            h0=h
            storage=[]
            with torch.no_grad():
                for _ in range(a.rollout):
                    if touch:
                        channels=touch.sample()
                        channels['F1'][done]=0
                        x=actor_input(obs,env.calibrated,channels,'F1','O2')
                        if a.representation!='quat':
                            x=torch.cat((x[:,:-4],encode_orientation(x[:,-4:],obs[:,48:52],a.representation)),-1)
                    else:
                        x=obs
                    teacher=expert(obs)
                    if recurrent:
                        u,h=model.sequence(x[None],h)
                        z=u[0][0]
                    else:
                        z=predict(x)
                    raw=applied(z)
                    storage.append((x,teacher,done,raw))
                    new,_,done,_=vec.step(raw)
                    done=done.bool()
                    if recurrent:
                        h=mask_hidden(h,done)
                    obs=new['policy']
            x,y,resets,commands=tuple(torch.stack(v) for v in zip(*storage))
            queries+=a.rollout*a.envs
            if recurrent and i==start+1:
                with torch.no_grad():
                    predicted=applied(predict(x,h0,resets))
                    torch.testing.assert_close(predicted,commands,atol=3e-5,rtol=2e-5)
            records=[]
            for _ in range(a.epochs):
                if recurrent:
                    batch=max(1,a.batch//a.rollout)
                    for ids in torch.randperm(a.envs,device=device).split(batch):
                        take=round(len(ids)*a.replay)
                        if take:
                            online_ids=ids[:len(ids)-take]
                            ox,oy,ol,ou=offline_pack(table,torch.randint(len(table[0]),(take,)))
                            saved=select_hidden(h0,online_ids)
                            fresh=model.initial(take,device)
                            def merge(first,second):
                                if isinstance(first,tuple):
                                    return tuple(merge(u,v) for u,v in zip(first,second))
                                return torch.cat((first,second),dim=1)
                            reset=torch.cat((resets[:,online_ids],torch.zeros_like(resets[:,:take])),dim=1)
                            records.append(update(torch.cat((x[:,online_ids],ox),dim=1),torch.cat((y[:,online_ids],oy),dim=1),
                                torch.cat((lo[online_ids],ol)),torch.cat((hi[online_ids],ou)),merge(saved,fresh),reset))
                        else:
                            records.append(update(x[:,ids],y[:,ids],lo[ids],hi[ids],select_hidden(h0,ids),resets[:,ids]))
                else:
                    for ids in torch.randperm(len(x)*a.envs,device=device).split(a.batch):
                        current=ids[:len(ids)-round(len(ids)*a.replay)]
                        time_idx,lanes=current//a.envs,current%a.envs
                        xx,yy,lower,upper=x[time_idx,lanes],y[time_idx,lanes],lo[lanes],hi[lanes]
                        replay=len(ids)-len(current)
                        if replay:
                            replay_x,replay_y,replay_lo,replay_hi=offline_pack(table,torch.randint(len(table[0]),(replay,)))
                            xx,yy=torch.cat((xx,replay_x[0])),torch.cat((yy,replay_y[0]))
                            lower,upper=torch.cat((lower,replay_lo)),torch.cat((upper,replay_hi))
                        records.append(update(xx[None],yy[None],lower,upper))
            values=torch.stack(records)
            reward=env.metrics.cpu().tolist()
            env.metrics.zero_()
            env.mode_decisions.zero_()
            last=dict(iteration=i,optimizer_steps=steps,expert_queries=queries,supervised_targets=seen,
                      metrics=values.mean(0).cpu().tolist(),clipped_gradient_fraction=float((values[:,1]>1).float().mean()),
                      environment_counts=reward,padded_targets=0,elapsed_seconds=time.monotonic()-began)
            logged('training',last)
            if i in MILESTONES or i==a.iterations or (i<=8 and i in (1,4)):
                path=save(i)
                last.update(checkpoint=str(path),validation=validation())
                logged('validation',last)
                print(last,flush=True)
    atomic(a.output/'complete.json',last)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--arch',choices=('ff','gru'),default='ff')
    p.add_argument('--oracle',choices=('O0','O2'),default='O0')
    p.add_argument('--representation',choices=ORIENTATION_WIDTH,default='quat')
    p.add_argument('--initialize',type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--loss',choices=('L0','L1','L2','L3','L4','bounded-physical'),default='L0')
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--replay',type=float,default=0.)
    p.add_argument('--batch',type=int,default=2048)
    p.add_argument('--sequence',type=int,default=64)
    p.add_argument('--steps',type=int,default=10000)
    p.add_argument('--iterations',type=int,default=0)
    p.add_argument('--envs',type=int,default=2048)
    p.add_argument('--rollout',type=int,default=64)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--matrix',type=Path)
    a=p.parse_args()
    if a.matrix:
        row=json.loads(a.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
        for key,value in row.items():
            setattr(a,key,Path(value) if key in ('output','initialize','resume') else value)
    if a.iterations:
        launch(train,a)
    else:
        train(a)

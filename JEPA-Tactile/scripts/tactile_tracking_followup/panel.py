"""Matched autonomous panels, corruption tests and oracle stabilization controls."""
import argparse
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from shared import (FrozenTeacher, O2, angle, atomic, encode_orientation, launch, multiply,
                    physical_action, quat_conj, sim)
from analysis import episode, group
from clone import restore
from dagger import actor_input
from models import load_student, mask_hidden
from sensor import Contact
from scripts.tactile_control_diagnostics.evaluate import evaluation_scenario


def isotropic(x,rng):
    return torch.nn.functional.normalize(torch.randn((*x.shape[:-1],3),device=x.device,generator=rng),dim=-1)


class Corruption:
    def __init__(self,mode,amount,x,rng):
        self.mode,self.amount,self.rng=mode,math.radians(amount),rng
        self.fixed=isotropic(x,rng)
        self.walk=self.fixed
        self.history=[]
        self.jump=torch.zeros_like(x[:,0])

    def __call__(self,q):
        mode=self.mode
        if mode=='clean':
            return q
        if mode=='latency':
            self.history.append(q)
            lag=round(math.degrees(self.amount))
            if len(self.history)>lag+1:
                self.history.pop(0)
            return self.history[0]
        bound=q.new_full((len(q),1),self.amount)
        axis=self.fixed
        if mode=='independent':
            axis=isotropic(q,self.rng)
        if mode=='drift':
            self.walk=.98*self.walk+.2*isotropic(q,self.rng)
            axis=torch.nn.functional.normalize(self.walk,dim=-1)
            bound=bound*self.walk.norm(dim=-1,keepdim=True)
        if mode=='jump':
            hit=torch.rand(len(q),device=q.device,generator=self.rng)<.008
            self.jump=torch.where(hit,1.-self.jump,self.jump)
            bound=bound*self.jump[:,None]
        return multiply(torch.cat(((bound/2).cos(),axis*(bound/2).sin()),dim=-1),q)


def main(a):
    index=a.index if a.index is not None else int(os.getenv('SLURM_ARRAY_TASK_ID','0'))
    if a.matrix:
        import json
        spec=json.loads(a.matrix.read_text())[index]
        for key,value in spec.items():
            setattr(a,key,Path(value) if key in ('checkpoint','output') else value)
        index=spec['shard']
    torch.set_num_threads(2)
    out=a.output/f'shard-{index:03d}'
    if (out/'complete.json').is_file():
        return
    out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    seed,ticks,axes,degrees,categories=evaluation_scenario(
        dict(panel=a.panel,shard=index,n=a.envs,ticks=a.ticks,seed_offset=76_000))
    n=len(degrees)
    is_student=a.kind=='student'
    env,vec=sim(n,seed,is_student,ticks,geometry=a.geometry)
    env.evaluation=(torch.as_tensor(axes,device=env.device,dtype=torch.float32),
                    torch.as_tensor(np.deg2rad(degrees),device=env.device,dtype=torch.float32))
    net=None
    if is_student:
        net,saved=load_student(a.checkpoint,env.device)
        h=net.initial(n,env.device)
        cfg=torch.load(a.checkpoint,map_location='cpu',weights_only=True)['manifest']
        sense=cfg['sensor']
        oracle=cfg['oracle']
        contact=Contact(env,{sense})
    elif a.kind=='clone':
        net=restore(a.checkpoint,env.device)
    else:
        net=FrozenTeacher().to(env.device).eval()
    vec.reset()
    obs=vec.get_observations()['policy']
    alive=torch.ones(n,device=env.device,dtype=torch.bool)
    done=alive.clone()
    rng=torch.Generator(device=env.device).manual_seed(seed+700)
    noise=Corruption(a.noise,a.amount,obs[:,52:56],rng)
    traces=[]
    diagnostics=[]
    held=torch.zeros_like(obs[:,108:124])
    previous=held.clone()
    hold=alive&False
    within=torch.zeros(n,device=env.device,dtype=torch.long)
    lo,hi=env.hand_dof_lower_limits,env.hand_dof_upper_limits
    estimated=None
    if a.tracker:
        from deployment import PoseTracker
        estimated=PoseTracker(a.tracker,env,a.geometry,a.palm)
        if 'estimator_state' in saved and estimated.model is not None:
            estimated.model.load_state_dict(saved['estimator_state'])
    def capture(error,award,sat,tracking):
        traces.append(torch.cat((torch.stack((error,(env.object_pos-env.start_pos).norm(dim=-1),
                       sat,tracking,award,env.reset_terminated,alive),dim=-1),
                       env.object_angvel,env.object_pos,env.object_rot,env.goal_rot),-1).cpu().numpy())
    env.capture=capture
    with torch.inference_mode():
        for _ in range(ticks):
            if is_student:
                sample=contact.sample()
                for channel in sample.values():
                    channel[done]=0
                x=actor_input(obs,env.calibrated,sample,sense,oracle)
                if a.noise!='clean' or estimated:
                    if oracle!='O2':
                        raise ValueError('This perturbation requires the archived O2 observation layout')
                    if estimated:
                        q,quality=estimated.step(done,obs)
                        relative=multiply(q,quat_conj(obs[:,48:52]))
                    else:
                        relative=noise(obs[:,52:56])
                    x[:,-4:]=relative
                representation=cfg.get('orientation_representation','quat')
                if representation!='quat':
                    x=torch.cat((x[:,:-4],encode_orientation(x[:,-4:],obs[:,48:52],representation)),-1)
                if cfg.get('uncertainty'):
                    value=quality if estimated else torch.zeros_like(x[:,0])
                    x=torch.cat((x,value[:,None]),dim=-1)
                y,h=net.sequence(x[None],h)
                raw=y[0][0]
            else:
                raw=net(obs)
            error=angle(obs[:,35:39],obs[:,48:52])
            speed=obs[:,42:45].norm(dim=-1)/.2
            close=error<=math.radians(5)
            within=torch.where(close,within+1,0)
            if a.hold!='none':
                criteria=within>=(30 if a.hold=='dwell' else 3)
                if a.hold=='slow':
                    criteria &= speed<.15
                if a.hold=='hysteresis':
                    hold &= error<math.radians(8)
                start_hold=criteria&~hold
                command=2*(env.cur_targets-lo)/(hi-lo)-1
                held=torch.where(start_hold[:,None],command.clamp(-1,1),held)
                hold |= start_hold
            action=torch.where(hold[:,None],held,raw)
            target=physical_action(action,lo,hi)
            physical_delta=(target-previous).abs().mean(-1)
            previous=target
            diagnostics.append(torch.stack((physical_delta,hold.float(),
                   angle(q,obs[:,35:39]) if estimated else torch.zeros_like(error)),dim=-1).cpu().numpy())
            nxt,_,done,_=vec.step(action)
            done=done.bool()
            if is_student:
                h=mask_hidden(h,done)
            alive &= ~done
            hold &= ~done
            within.masked_fill_(done,0)
            obs=nxt['policy']
    trace=np.stack(traces)
    extra=np.stack(diagnostics)
    rows=[]
    for lane in range(n):
        m=trace[:,lane,6].astype(bool)
        valid=trace[m,lane]
        row=episode(trace[:,lane],ticks)
        e=np.rad2deg(valid[:,0])
        for t in (5,10,20,30):
            acceptable=(e<=t)&~valid[:,5].astype(bool)
            row[f'reach_{t}']=bool(acceptable.any())
            row[f'terminal_{t}']=bool(len(e)==ticks and acceptable[-1])
        row.update(reset_hash=f'{seed}-{lane}',category=categories[lane],requested_angle=float(degrees[lane]),
                   near_goal_command_delta_rad=float(extra[m,lane,0][e<=20].mean()) if (e<=20).any() else None,
                   estimator_mean_deg=float(np.rad2deg(extra[m,lane,2]).mean()) if estimated else None)
        rows.append(row)
    np.savez_compressed(out/'trace.npz',trace=trace,diagnostics=extra)
    info=dict(shard=index,n=n,seed=seed,ticks=ticks,geometry=a.geometry,noise=a.noise,amount=a.amount,
              hold=a.hold,tracker=a.tracker,checkpoint=str(a.checkpoint),episodes=rows,
              summary=group(rows,1),seconds=time.monotonic()-started)
    atomic(out/'complete.json',info)
    print(info['summary'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--matrix',type=Path)
    p.add_argument('--checkpoint',type=Path,default=O2)
    p.add_argument('--kind',choices=('student','clone','teacher'),default='student')
    p.add_argument('--noise',choices=('clean','bias','independent','drift','jump','latency'),default='clean')
    p.add_argument('--amount',type=float,default=0)
    p.add_argument('--hold',choices=('none','strict','dwell','slow','hysteresis'),default='none')
    p.add_argument('--geometry',default='stock')
    p.add_argument('--tracker',choices=('constant','proprio','aggregate','spatial','local','multi','quantized','no-palm'))
    p.add_argument('--palm',action='store_true')
    p.add_argument('--panel',default='distill')
    p.add_argument('--index',type=int)
    p.add_argument('--envs',type=int,default=128)
    p.add_argument('--ticks',type=int,default=600)
    launch(main,p.parse_args())

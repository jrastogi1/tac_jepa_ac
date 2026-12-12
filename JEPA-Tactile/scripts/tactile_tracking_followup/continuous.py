"""World-axis continuous rotation checks for the frozen precision teacher."""
import argparse
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from shared import FrozenTeacher,atomic,launch,relative_goal,sim,multiply,quat_conj
from geometric import log
from sensor import Contact


def metrics(data,axis):
    raw=np.stack(data)
    live=raw[...,7].astype(bool)
    rows=[]
    for i in range(raw.shape[1]):
        tr=raw[live[:,i],i]
        rot=float(np.rad2deg(tr[:,0].sum()))
        total=float(np.rad2deg(np.abs(tr[:,0]).sum()))
        elapsed=len(tr)/30
        rows.append(dict(lane=i,direction=int(axis[i,1]),net_deg=rot,absolute_travel_deg=total,
                         complete_revolutions=max(0,math.floor(rot/360)),rotations_per_minute=(rot/360)*60/elapsed,
                         off_axis_rad_s=float(tr[:,2].mean()),command_axis_rad_s=float(tr[:,1].mean()),
                         retained=not bool(tr[-1,6]),survival_seconds=elapsed,
                         mean_joint_saturation=float(tr[:,3].mean()),contact_transition_ticks=int(tr[:,5].sum())))
    return rows


def main(a):
    torch.set_num_threads(2)
    index=a.index if a.index is not None else int(os.getenv('SLURM_ARRAY_TASK_ID','0'))
    out=a.output/f'shard-{index:03d}'
    if (out/'complete.json').exists():
        return
    env,vec=sim(a.envs,289001+index,True,a.ticks)
    axis=torch.zeros((a.envs,3),device=env.device)
    axis[::2,1]=1
    axis[1::2,1]=-1
    teacher=FrozenTeacher(a.checkpoint,require_original=False).eval().to(env.device) if a.checkpoint else FrozenTeacher().eval().to(env.device)
    contact=Contact(env,{'F1'})
    vec.reset()
    env.fixed.fill_(True)
    alive=torch.ones(a.envs,device=env.device,dtype=torch.bool)
    direction=axis
    previous=env.object_rot.clone()
    measurements=torch.zeros((a.envs,16),device=env.device,dtype=torch.bool)
    movement=torch.zeros(a.envs,device=env.device)
    rows=[]
    delta=torch.zeros_like(movement)
    start=time.monotonic()
    q0=previous.clone()
    changed=torch.zeros_like(alive)
    def capture(error,award,sat,tracking):
        nonlocal previous,delta
        angular=env.object_angvel
        inc=log(multiply(env.object_rot,quat_conj(previous)))
        delta=(inc*direction).sum(-1)
        signed=(angular*direction).sum(-1)
        off=(angular-signed[:,None]*direction).norm(dim=-1)
        rows.append(torch.stack((delta,signed,off,sat,tracking,changed,env.reset_terminated,alive),dim=-1).cpu().numpy())
    env.capture=capture
    with torch.inference_mode():
        for i in range(a.ticks):
            refresh=(movement>=math.radians(30)) if i else alive.clone()
            refresh|=(movement<-math.radians(30))
            env.goal_rot[refresh]=relative_goal(env.object_rot[refresh],axis[refresh],torch.full((int(refresh.sum()),),
                                                   math.radians(55),device=env.device))
            env.fixed.fill_(True)
            movement[refresh]=0
            previous=env.object_rot.clone()
            current=contact.sample()['F1'].reshape(a.envs,16,3).norm(dim=-1)>.0025
            changed=(current!=measurements).any(-1) if i else torch.zeros_like(alive)
            measurements=current
            obs=vec.get_observations()['policy']
            raw=teacher(obs)
            _,_,done,_=vec.step(raw)
            movement+=delta
            alive &= ~done.bool()
    result=metrics(rows,axis.cpu().numpy())
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'trace.npz',trace=np.stack(rows),reset_quaternion=q0.cpu().numpy())
    atomic(out/'complete.json',dict(episodes=result,n=len(result),ticks=a.ticks,seed=289001+index,
           privileged_rolling_goal=True,seconds=time.monotonic()-start))
    print('retained',sum(r['retained'] for r in result),'of',len(result),'median net deg',
          np.median([r['net_deg'] for r in result]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--envs',type=int,default=64)
    p.add_argument('--ticks',type=int,default=600)
    p.add_argument('--index',type=int)
    launch(main,p.parse_args())

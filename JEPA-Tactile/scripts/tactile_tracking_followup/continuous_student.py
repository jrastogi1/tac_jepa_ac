"""Continuous-axis tactile DAgger with teacher-only rolling orientation goals."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from continuous import metrics
from geometric import log
from models import Student,load_student,mask_hidden,select_hidden
from sensor import Contact,WIDTHS
from shared import FrozenTeacher,atomic,launch,multiply,physical_action,quat_conj,relative_goal,sim


def execute(a):
    torch.set_num_threads(2)
    index=int(os.getenv('SLURM_ARRAY_TASK_ID','0'))
    seed=a.seed if not a.evaluate else 289001+index
    torch.manual_seed(seed)
    n=a.envs
    env,vec=sim(n,seed,a.sensor!='F0',600)
    contact=Contact(env,{a.sensor})
    teacher=None if a.evaluate else (FrozenTeacher(a.checkpoint,require_original=False) if a.checkpoint else FrozenTeacher()).to(env.device).eval()
    config=dict(width=68+WIDTHS[a.sensor],loss='A2')
    if a.evaluate:
        net,payload=load_student(a.evaluate,env.device)
        if payload['manifest']['sensor']!=a.sensor:
            raise ValueError('Evaluation sensor must match the saved sensor')
        out=a.output/f'shard-{index:03d}'
    else:
        net=Student(**config).to(env.device)
        out=a.output
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr)
    out.mkdir(parents=True,exist_ok=True)
    axis=torch.zeros((n,3),device=env.device)
    axis[::2,1]=1.
    axis[1::2,1]=-1.
    desired=torch.full((n,),math.radians(55),device=env.device)
    vec.reset()
    done=torch.ones(n,device=env.device,dtype=torch.bool)
    alive=done.clone()
    h=net.initial(n,env.device)
    captured=[]
    lo,hi=env.hand_dof_lower_limits,env.hand_dof_upper_limits
    speed=torch.zeros(n,device=env.device)
    movement=torch.zeros_like(speed)
    stroke=torch.zeros((n,16),device=env.device,dtype=torch.bool)
    changed=alive&False
    previous=env.object_rot.clone()
    began=time.monotonic()

    def capture(error,award,sat,tracking):
        nonlocal speed
        inc=log(multiply(env.object_rot,quat_conj(previous)))
        speed=(inc*axis).sum(-1)
        w=env.object_angvel
        signed=(w*axis).sum(-1)
        off=(w-signed[:,None]*axis).norm(dim=-1)
        if a.evaluate:
            captured.append(torch.stack((speed,signed,off,sat,tracking,changed,env.reset_terminated,alive),-1).cpu().numpy())

    env.capture=capture

    def step():
        nonlocal changed,stroke,previous,h,done,alive,movement
        env.fixed.fill_(True)
        update=done|(movement.abs()>=math.radians(30))
        env.goal_rot[update]=relative_goal(env.object_rot[update],axis[update],desired[update])
        movement[update]=0
        full=vec.get_observations()['policy']
        x=torch.cat((full[:,:32],full[:,108:124].clamp(-1,1),full[:,124:140],full[:,141:142],axis),-1)
        if a.sensor!='F0':
            f=contact.sample()
            value=f[a.sensor]
            value[done]=0.
            x=torch.cat((x,value),dim=-1)
            now=f['F1'].reshape(n,16,3).norm(dim=-1)>.0025
            changed=(now!=stroke).any(-1)
            stroke=now
        teacher_label=teacher(full) if teacher is not None else None
        raw,h=net.sequence(x[None],h)
        previous=env.object_rot.clone()
        reset=done
        _,_,done,_=vec.step(raw[0][0])
        done=done.bool()
        h=mask_hidden(h,done)
        movement+=speed
        alive &= ~done
        return x,teacher_label,reset,raw[0][0]

    if a.evaluate:
        with torch.inference_mode():
            for i in range(600):
                step()
        r=metrics(captured,axis.cpu().numpy())
        atomic(out/'complete.json',dict(episodes=r,n=len(r),checkpoint=str(a.evaluate),seconds=time.monotonic()-began))
        return
    for i in range(1,a.iterations+1):
        h0=h
        with torch.no_grad():
            x,y,reset,command=map(torch.stack,zip(*(step() for _ in range(64))))
            if i==1:
                replay=net.sequence(x,h0,reset)[0][0]
                torch.testing.assert_close(replay,command,atol=3e-5,rtol=2e-5)
        for _ in range(5):
            for ids in torch.randperm(n,device=env.device).split(max(1,a.batch//64)):
                p=net.sequence(x[:,ids],select_hidden(h0,ids),reset[:,ids])[0][0]
                lhs=physical_action(p,lo[ids],hi[ids])
                rhs=physical_action(y[:,ids],lo[ids],hi[ids])
                loss=(lhs-rhs).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        if i in (77,191,382,a.iterations):
            f=out/f'iter-{i:05d}.pt'
            tmp=f.with_suffix('.tmp')
            torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),model_config=config,
                            manifest=dict(sensor=a.sensor,task='continuous-y'),iteration=i,
                            expert_queries=i*n*64),tmp)
            load_student(tmp,'cpu')
            tmp.replace(f)
        with (out/'training.jsonl').open('a') as log_file:
            log_file.write(json.dumps(dict(iteration=i,expert_queries=i*n*64,loss=float(loss.detach())),allow_nan=False)+'\n')
    atomic(out/'complete.json',dict(iteration=i,expert_queries=i*n*64,checkpoint=str(f),seconds=time.monotonic()-began))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sensor',choices=('F0','F1','F6'),required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--evaluate',type=Path)
    p.add_argument('--envs',type=int,default=2048)
    p.add_argument('--iterations',type=int,default=382)
    p.add_argument('--batch',type=int,default=8192)
    p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=5501)
    launch(execute,p.parse_args())

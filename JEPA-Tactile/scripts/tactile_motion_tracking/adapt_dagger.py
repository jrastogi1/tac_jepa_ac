"""Warm estimator-aware DAgger on the qualified physical observation pipeline."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from common_motion import FrozenTeacher,R87,atomic,launch,multiply,physical_action,quat_conj,sim
from corrected import CentroidObservation
from dagger import actor_input
from geometric import log
from models import load_student,mask_hidden,select_hidden
from motion_fit import OnlineMotion
from sensor import Contact
from speed_dagger import replay_check,stream_actions
from symmetry import OnlinePose


def fit(a):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'complete.json').is_file():
        return
    n=a.envs
    env,vec=sim(n,a.seed,True,600)
    teacher=FrozenTeacher().to(env.device).eval()
    actor,bundle=load_student(a.resume or R87,env.device)
    opt=torch.optim.AdamW(actor.parameters(),lr=3e-4)
    motion=OnlineMotion(a.motion,env.device) if a.motion else None
    fields=set(motion.fields) if motion else set()
    sensor=Contact(env,{'F1'}|(fields-{'F2'}))
    centroid=CentroidObservation(env) if 'F2' in fields else None
    if a.oracle_local:
        axes=F.normalize(torch.randn(n,3,device=env.device),dim=-1)
        extent=torch.deg2rad(torch.where(torch.rand(n,device=env.device)<.8,
                            30*torch.rand(n,device=env.device),180*torch.rand(n,device=env.device)))
        env.evaluation=(axes,extent)
    vec.reset()
    pose=OnlinePose(env,a.tracker,a.normal_sign) if motion else None
    hidden=actor.initial(n,env.device)
    done=torch.ones(n,dtype=torch.bool,device=env.device)
    lo,hi=env.hand_dof_lower_limits,env.hand_dof_upper_limits
    started=time.monotonic()
    batched_replay=True
    atomic(a.out/'manifest.json',dict(init=str(a.resume or R87),estimator=str(a.motion) if motion else None,
           variant=a.tracker,oracle_local=a.oracle_local,envs=n,seed=a.seed,updates=a.iterations,
           actor_input='public goal and proprioception, F1 and '+('estimated' if motion else 'true')+' relative quaternion'))

    def step():
        nonlocal hidden,done
        env.fixed.fill_(True)
        obs=vec.get_observations()['policy']
        force=sensor.sample()
        for channel in force.values():
            channel[done]=0
        if centroid:
            force['F2']=centroid.sample(done)
        goal=obs[:,48:52]
        axis=F.normalize(log(multiply(goal,quat_conj(env.calibrated))),dim=-1)
        common=torch.cat((obs[:,:32],obs[:,108:124].clamp(-1,1),obs[:,124:140],obs[:,141:142],axis),-1)
        actor_obs=obs
        if motion:
            increment=motion.observe(common,force,done)
            estimate,_=pose.step(increment,done)
            actor_obs=obs.clone()
            actor_obs[:,52:56]=multiply(estimate,quat_conj(goal))
        x=actor_input(actor_obs,env.calibrated,force,'F1','O2')
        target=teacher(obs)
        out,hidden=actor.sequence(x[None],hidden)
        action=out[0][0]
        reset=done
        _,_,done,_=vec.step(action)
        done=done.bool()
        hidden=mask_hidden(hidden,done)
        return x,target,reset,action

    for i in range(1,a.iterations+1):
        state0=hidden
        actor.eval()
        with torch.no_grad():
            x,target,reset,actual=map(torch.stack,zip(*(step() for _ in range(64))))
            if i==1:
                batched_replay=replay_check(actor,x,state0,reset,actual)
                atomic(a.out/'replay-check.json',dict(streaming_match=True,batched_training=batched_replay))
        actor.train()
        for _ in range(5):
            for k in torch.randperm(n,device=env.device).split(128):
                h=select_hidden(state0,k)
                predicted=(actor.sequence(x[:,k],h,reset[:,k])[0][0] if batched_replay
                           else stream_actions(actor,x[:,k],h,reset[:,k]))
                loss=(physical_action(predicted,lo[k],hi[k])-physical_action(target[:,k],lo[k],hi[k])).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        record=dict(iterations=i,expert_queries=i*64*n,loss=float(loss.detach()))
        with (a.out/'training.jsonl').open('a') as f:
            f.write(json.dumps(record,allow_nan=False)+'\n')
        if i in (77,191,382,a.iterations):
            checkpoint=a.out/f'iter-{i:05d}.pt'
            temp=checkpoint.with_suffix('.tmp')
            torch.save(dict(model=actor.state_dict(),model_config=bundle['model_config'],manifest=bundle['manifest'],**record),temp)
            load_student(temp,'cpu')
            temp.replace(checkpoint)
    atomic(a.out/'complete.json',dict(**record,checkpoint=str(checkpoint),seconds=time.monotonic()-started))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--motion',type=Path)
    mode.add_argument('--oracle-local',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--tracker',default='learned-geometry')
    p.add_argument('--normal-sign',type=int,default=1)
    p.add_argument('--envs',type=int,default=2048)
    p.add_argument('--iterations',type=int,default=77)
    p.add_argument('--seed',type=int,default=8101)
    launch(fit,p.parse_args())

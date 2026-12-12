"""Online physical-target DAgger with warm recurrent students and clocked commands."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import torch
from common_motion import FrozenTeacher,STUDENTS,atomic,launch,physical_action,relative_goal,sim
from models import Student,load_student,mask_hidden,select_hidden
from motion_fit import OnlineMotion
from sensor import Contact,WIDTHS
from speed_train import SCALE,SpeedExpert


def command_input(x,force,sensor,vector,motion=None):
    extra=x[:,:0] if sensor=='F0' else force[sensor]
    inp=torch.cat((x,extra,vector/SCALE),-1)
    if motion is not None:
        inp=torch.cat((inp,30*motion[:,3:]/SCALE),-1)
    return inp


def stream_actions(student,inputs,state,reset):
    online=[]
    for t,frame in enumerate(inputs):
        if t:
            state=mask_hidden(state,reset[t])
        out,state=student.sequence(frame[None],state)
        online.append(out[0][0])
    return torch.stack(online)


def replay_check(student,inputs,state,reset,recorded):
    streamed=stream_actions(student,inputs,state,reset)
    torch.testing.assert_close(streamed,recorded,rtol=3e-5,atol=4e-5)
    batched=student.sequence(inputs,state,reset)[0][0]
    return bool(torch.allclose(batched,recorded,atol=8e-5,rtol=4e-5))


def initialize(sensor,width,device,warm):
    config=dict(width=width,loss='A2')
    student=Student(**config).to(device)
    if warm:
        old,_=load_student(STUDENTS[sensor],device)
        existing=old.state_dict()
        expanded=student.state_dict()
        key='embedding.0.weight'
        pad=expanded[key].shape[-1]-existing[key].shape[-1]
        expanded.update(existing)
        expanded[key]=torch.nn.functional.pad(existing[key],(0,pad))
        student.load_state_dict(expanded)
        with torch.no_grad():
            x=torch.randn(3,8,width,device=device)
            a=student.sequence(x,student.initial(8,device))[0][0]
            b=old.sequence(x[...,:width-pad],old.initial(8,device))[0][0]
            torch.testing.assert_close(a,b,rtol=2e-5,atol=3e-5)
    return student,config


def run(a):
    spec=json.loads(a.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
    out=Path(spec['out'])
    total=spec.get('iterations',382)
    if (out/'complete.json').exists():
        return
    sensor=spec['sensor']
    n=spec.get('envs',2048)
    seed=spec.get('seed',7131)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(seed)
    estimator=spec.get('motion')
    source=spec.get('teacher')
    names={sensor} if sensor!='F0' else set()
    env,vec=sim(n,seed,bool(names) or bool(estimator),600)
    prior=OnlineMotion(Path(estimator),env.device) if estimator else None
    if prior:
        for field in prior.fields:
            if field not in ('F1','F6'):
                raise ValueError('Online DAgger motion input requires reproducible force or spatial sensing')
        names.update(prior.fields)
    contact=Contact(env,names)
    teacher=SpeedExpert(Path(source),env.device) if source else FrozenTeacher().to(env.device).eval()
    student,config=initialize(sensor,68+WIDTHS[sensor]+3+3*bool(prior),env.device,spec.get('warm',True))
    optimizer=torch.optim.AdamW(student.parameters(),lr=3e-4)
    vec.reset()
    hide=student.initial(n,env.device)
    done=torch.ones(n,dtype=torch.bool,device=env.device)
    unit=torch.zeros(n,3,device=env.device)
    unit[:,1]=1.
    axis=unit.clone()
    until=torch.zeros(n,device=env.device,dtype=torch.long)
    speed=torch.zeros(n,device=env.device)
    anchor=env.object_rot.clone()
    pool=torch.tensor([0,0,15,30,60,90,120,-15,-30,-60,-90,-120],device=env.device)*math.pi/180
    lo,hi=env.hand_dof_lower_limits,env.hand_dof_upper_limits
    out.mkdir(parents=True,exist_ok=True)
    atomic(out/'manifest.json',dict(**spec,updates=total,position_target_loss='mean squared radians after stock action clamp and unscale'))
    start=time.monotonic()
    labeled=0
    batched_replay=True

    def sample():
        nonlocal done,hide
        t=env.episode_length_buf
        refresh=(done|(t>=until)).nonzero().flatten()
        count=len(refresh)
        if spec.get('arbitrary') and count:
            chosen=torch.nn.functional.normalize(torch.randn(count,3,device=env.device),dim=-1)
            mode=torch.rand(count,1,device=env.device)<.5
            axis[refresh]=torch.where(mode,unit[refresh],chosen)
        speed[refresh]=pool[torch.randint(len(pool),(count,),device=env.device)]
        until[refresh]=t[refresh]+torch.randint(15,121,(count,),device=env.device)
        anchor[refresh]=env.object_rot[refresh]
        vector=axis*speed[:,None]
        route=torch.where((speed<0)[:,None],-axis,axis)
        env.fixed.fill_(True)
        goal=relative_goal(env.object_rot,route,math.radians(55.)*speed.abs()/SCALE)
        env.goal_rot.copy_(torch.where((speed==0)[:,None],anchor,goal))
        full=vec.get_observations()['policy']
        x=torch.cat((full[:,:32],full[:,108:124].clamp(-1,1),full[:,124:140],full[:,141:142],route),-1)
        touch=contact.sample()
        for field in touch:
            touch[field][done]=0
        v=prior.observe(x,touch,done) if prior else None
        inp=command_input(x,touch,sensor,vector,v)
        expert=teacher.act(full,vector) if source else teacher(full)
        action,hide=student.sequence(inp[None],hide)
        used=action[0][0]
        reset=done
        _,_,done,_=vec.step(used)
        done=done.bool()
        hide=mask_hidden(hide,done)
        return inp,expert,reset,used

    for iteration in range(1,total+1):
        before=hide
        with torch.no_grad():
            x,expert,reset,action=map(torch.stack,zip(*(sample() for _ in range(64))))
            if iteration==1:
                batched_replay=replay_check(student,x,before,reset,action)
                atomic(out/'replay-check.json',dict(streaming_match=True,batched_training=batched_replay))
        for _ in range(5):
            for ids in torch.randperm(n,device=env.device).split(128):
                h=select_hidden(before,ids)
                predicted=(student.sequence(x[:,ids],h,reset[:,ids])[0][0] if batched_replay
                           else stream_actions(student,x[:,ids],h,reset[:,ids]))
                err=physical_action(predicted,lo[ids],hi[ids])-physical_action(expert[:,ids],lo[ids],hi[ids])
                loss=err.square().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(),1.,error_if_nonfinite=True)
                optimizer.step()
        labeled+=64*n
        with (out/'training.jsonl').open('a') as f:
            f.write(json.dumps(dict(iteration=iteration,expert_queries=labeled,loss=float(loss.detach())),allow_nan=False)+'\n')
        if iteration in (77,191,382,total):
            ckpt=out/f'iter-{iteration:05d}.pt'
            temporary=ckpt.with_suffix('.tmp')
            torch.save(dict(model=student.state_dict(),model_config=config,manifest=spec,
                            iteration=iteration,expert_queries=labeled),temporary)
            load_student(temporary,'cpu')
            temporary.replace(ckpt)
    atomic(out/'complete.json',dict(checkpoint=str(ckpt),expert_queries=labeled,updates=total,seconds=time.monotonic()-start))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,required=True)
    launch(run,p.parse_args())

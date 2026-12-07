"""Measure speed regulation, braking, principal axes and oracle stopping."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from common_motion import FrozenTeacher,R87,STUDENTS,angle,atomic,launch,multiply,quat_conj,relative_goal,sim
from analysis import episode,group
from dagger import actor_input
from geometric import log
from models import load_student,mask_hidden
from sensor import Contact


SPEEDS=(0,15,30,60,90,120)


def axes(n,setting,device,rng):
    if setting=='random':
        return torch.nn.functional.normalize(torch.randn((n,3),device=device,generator=rng),dim=-1)
    axis=torch.zeros(n,3,device=device)
    if setting=='oblique':
        axis[:]=axis.new_tensor([1.,1.,1.])/math.sqrt(3)
    else:
        axis[:,{'x':0,'y':1,'z':2}[setting]]=1.
    axis[1::2]*=-1
    return axis


def evaluate(a):
    torch.set_num_threads(2)
    spec=json.loads(a.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
    n=spec.get('n',128)
    tick_max=spec.get('ticks',600)
    index=spec['shard']
    name=spec['name']
    out=Path(spec['root'])/name/f'shard-{index:03d}'
    if (out/'complete.json').exists():
        return
    seed=560000+index
    started=time.monotonic()
    env,vec=sim(n,seed,True,tick_max)
    rng=torch.Generator(device=env.device).manual_seed(seed+25)
    u=axes(n,spec.get('axis','y'),env.device,rng)
    bank=spec['task']
    finite=bank=='stop'
    mode=spec.get('method','')
    if finite:
        values=torch.tensor([0,15,30,45,60,90,120,150,180],device=env.device)
        desired=values[torch.arange(n,device=env.device)//2%len(values)]
        env.evaluation=(u,torch.deg2rad(desired))
    vec.reset()
    raw_goal=env.goal_rot.clone()
    teacher=FrozenTeacher().eval().to(env.device) if not finite and not spec.get('teacher') else None
    if spec.get('teacher'):
        from speed_train import SpeedExpert
        teacher=SpeedExpert(Path(spec['teacher']),env.device)
    speed_student=spec.get('speed_student')
    kinetic=spec.get('motion_estimator')
    prior=None
    if kinetic:
        from corrected import CentroidObservation
        from motion_fit import OnlineMotion
        prior=OnlineMotion(Path(kinetic),env.device)
        centroid=CentroidObservation(env) if 'F2' in prior.fields else None
    if speed_student:
        from speed_dagger import command_input
    assumed_progress=torch.zeros(n,device=env.device)
    commanded_progress=torch.zeros_like(assumed_progress)
    assumed_q=env.calibrated.clone()
    pose=None
    if mode in ('F-pose','F-contact-speed','F-hybrid-speed','F-relative'):
        from symmetry import OnlinePose
        variant='contact' if mode=='F-contact-speed' else spec['tracker_variant']
        pose=OnlinePose(env,variant,spec['normal_sign'])
    recorded_progress=[]
    motor=relative=None
    motor_requires_motion=False
    if finite or speed_student:
        motor,model_record=load_student(Path(speed_student) if speed_student else STUDENTS['F6'],env.device)
        motor_requires_motion=bool(model_record['manifest'].get('motion')) if speed_student else False
        if motor_requires_motion and prior is None:
            raise ValueError('The saved motor checkpoint requires its retrospective observation model')
        mh=motor.initial(n,env.device)
    if finite:
        relative,_=load_student(Path(spec.get('relative_checkpoint',R87)),env.device)
        rh=relative.initial(n,env.device)
    touch=Contact(env,{'F1','F6'})
    alive=torch.ones(n,device=env.device,dtype=torch.bool)
    done=alive.clone()
    sign_progress=torch.zeros(n,device=env.device)
    delta=sign_progress.clone()
    hold=~alive
    switched=hold.clone()
    anchored=hold.clone()
    anchor=env.calibrated.clone()
    velocity=env.object_angvel
    previous=env.object_rot.clone()
    previous_contact=torch.zeros(n,16,device=env.device,dtype=torch.bool)
    changed=hold.clone()
    reference_speed=torch.zeros_like(sign_progress)
    trace=[]
    speed_trace=[]
    lo,hi=env.hand_dof_lower_limits,env.hand_dof_upper_limits
    target=(2*(env.cur_targets-lo)/(hi-lo)-1).clamp(-1,1).clone()

    def capture(error,award,sat,tracking):
        nonlocal delta
        step=log(multiply(env.object_rot,quat_conj(previous)))
        delta=(step*u).sum(-1)
        w=env.object_angvel
        signed=(w*u).sum(-1)
        off=(w-signed[:,None]*u).norm(dim=-1)
        trace.append(torch.cat((torch.stack((error,(env.object_pos-env.start_pos).norm(dim=-1),sat,tracking,
              award,env.reset_terminated,alive),-1),w,env.object_pos,env.object_rot,env.goal_rot),-1).cpu().numpy())
        speed_trace.append(torch.stack((reference_speed,signed,off,delta,hold.float(),switched.float(),changed.float()),-1).cpu().numpy())
    env.capture=capture

    with torch.inference_mode():
        for t in range(tick_max):
            env.fixed.fill_(True)
            if not finite:
                command=spec.get('speed',120)
                if bank=='brake':
                    command=spec['speed'] if t<180 else 0
                if bank=='axis':
                    command=120
                if bank=='axis-switch':
                    if t in (150,300,450):
                        u.copy_(axes(n,{150:'x',300:'z',450:'random'}[t],env.device,rng))
                    command=(120,60,90,120)[min(3,t//150)]
                reference_speed.fill_(math.radians(command))
                if command==0:
                    if not anchored.all():
                        anchor=env.object_rot.clone()
                        anchored.fill_(True)
                    env.goal_rot.copy_(anchor)
                else:
                    anchored.zero_()
                    offset=torch.full_like(delta,math.radians(min(55.,command*.45833333333)))
                    env.goal_rot.copy_(relative_goal(env.object_rot,u,offset))
            obs=vec.get_observations()['policy']
            force=touch.sample()
            for value in force.values():
                value[done]=0.
            now=force['F1'].reshape(n,16,3).norm(dim=-1)>.0025
            changed=(now!=previous_contact).any(-1)
            previous_contact=now
            x=torch.cat((obs[:,:32],obs[:,108:124].clamp(-1,1),obs[:,124:140],obs[:,141:142],u),-1)
            inc=None
            if prior:
                if centroid:
                    force['F2']=centroid.sample(done)
                inc=prior.observe(x,force,done)
            if pose:
                old=assumed_q.clone()
                drive=torch.zeros(n,6,device=env.device) if inc is None else inc
                assumed_q=pose.step(drive,done)[0]
                progress=log(multiply(assumed_q,quat_conj(old)))
                assumed_progress+=(progress*u).sum(-1)*(~done)
            elif inc is not None:
                assumed_progress+=(inc[:,3:]*u).sum(-1)
                assumed_q=multiply(prior.exp(inc[:,3:]),assumed_q)
            if prior or pose:
                recorded_progress.append(assumed_progress.cpu().numpy().copy())
            if finite:
                error=angle(obs[:,35:39],raw_goal)
                speed=env.object_angvel.norm(dim=-1)
                if mode in ('STOP3','STOP4','F-command','F-learned-speed','F-contact-speed','F-hybrid-speed'):
                    # Follow the selected signed route and slow progressively as progress approaches the target.
                    progress={'STOP3':sign_progress,'STOP4':sign_progress,'F-command':commanded_progress}.get(mode,assumed_progress)
                    left=torch.deg2rad(desired)-progress
                    reference_speed.copy_((left*2.4).clamp(0.,math.radians(120)))
                    reference_speed[left<math.radians(1.5)]=0.
                    commanded_progress+=reference_speed/30.
                    if mode=='STOP4':
                        switched|=(error<=math.radians(12.))&(speed<=math.radians(24.))
                if mode in ('STOP0','STOP1','STOP2','F-progress'):
                    if mode=='STOP0':
                        criteria=t/30>=desired/127.55
                    elif mode=='F-progress':
                        criteria=assumed_progress>=torch.deg2rad(desired)
                    else:
                        criteria=error<=math.radians(5)
                        if mode=='STOP2':
                            criteria &= speed<=math.radians(15)
                    just=criteria&~hold
                    actual=(2*(env.cur_targets-lo)/(hi-lo)-1).clamp(-1,1)
                    target=torch.where(just[:,None],actual,target)
                    hold|=criteria
                if mode in ('STOP6','F-pose'):
                    e=angle(assumed_q,raw_goal) if prior else error
                    progress=assumed_progress if prior else sign_progress
                    switched|=(e<=math.radians(30))|(progress>=torch.deg2rad((desired-28).clamp_min(0)))
                elif mode=='F-progress-oracle-stabilize':
                    switched|=assumed_progress>=torch.deg2rad((desired-28).clamp_min(0))
                elif mode in ('STOP5','F-relative'):
                    switched.fill_(True)
                if speed_student:
                    policy_in=command_input(x,force,spec['sensor'],u*reference_speed[:,None],inc if motor_requires_motion else None)
                else:
                    policy_in=torch.cat((x,force['F6']),-1)
                motor_value,mh=motor.sequence(policy_in[None],mh)
                y=actor_input(obs,env.calibrated,force,'F1','O2')
                if (prior or pose) and mode!='F-progress-oracle-stabilize':
                    y[:,-4:]=multiply(assumed_q,quat_conj(raw_goal))
                fix,rh=relative.sequence(y[None],rh)
                action=torch.where(switched[:,None],fix[0][0],motor_value[0][0])
                action=torch.where(hold[:,None],target,action)
            elif speed_student:
                inp=command_input(x,force,spec['sensor'],u*reference_speed[:,None],inc if motor_requires_motion else None)
                action,mh=motor.sequence(inp[None],mh)
                action=action[0][0]
            elif spec.get('teacher'):
                action=teacher.act(obs,u*reference_speed[:,None])
            else:
                action=teacher(obs)
            previous=env.object_rot.clone()
            _,_,done,_=vec.step(action)
            done=done.bool()
            alive &= ~done
            sign_progress+=delta
            if motor is not None:
                mh=mask_hidden(mh,done)
            if relative is not None:
                rh=mask_hidden(rh,done)
    tr=np.asarray(trace)
    serial=np.asarray(speed_trace)
    rows=[]
    for lane in range(n):
        active=tr[:,lane,6].astype(bool)
        s=serial[active,lane]
        outrow=episode(tr[:,lane],tick_max)
        commanded=float(spec.get('speed',120))
        window=min(180,len(s)) if bank=='brake' else len(s)
        measured=np.rad2deg(s[:window,1])
        smoothed=np.convolve(measured,np.ones(5)/5,mode='valid') if len(measured)>=5 else np.empty(0)
        entered=np.flatnonzero(np.abs(smoothed-commanded)<=max(5.,commanded*.15))
        braking=np.rad2deg(s[180:,1]) if bank=='brake' else np.empty(0)
        calm=np.convolve((np.abs(braking)<=10).astype(int),np.ones(10,dtype=int),mode='valid') if len(braking)>=10 else np.empty(0)
        settled=np.flatnonzero(calm==10)
        outrow.update(reset_hash=f'{seed}-{lane}',route=u[lane].cpu().tolist(),
                      signed_deg=float(np.rad2deg(s[:,3].sum())),
                      speed_mae_deg_s=float(np.rad2deg(np.abs(s[:,1]-s[:,0]).mean())),
                      speed_rmse_deg_s=float(np.rad2deg(np.sqrt(((s[:,1]-s[:,0])**2).mean()))),
                      speed_steady_deg_s=float(np.rad2deg(s[len(s)//2:,1].mean())),
                      off_axis_deg_s=float(np.rad2deg(s[:,2].mean())),
                      retained=not outrow['drop'],
                      rise_time_seconds=float((entered[0]+4)/30) if entered.size and not finite else None,
                      overshoot_deg_s=float(max(0.,smoothed.max()-commanded)) if len(smoothed) and not finite else None,
                      brake_time_seconds=float((settled[0]+9)/30) if settled.size else None,
                      brake_path_deg=float(np.rad2deg(np.abs(s[180:,3]).sum())) if len(braking) else None,
                      hold_drift_deg=float(np.rad2deg(np.abs(s[210:,3].sum()))) if len(braking)>30 else None,
                      brake_displacement_deg=float(np.rad2deg(s[180:,3].sum())) if len(braking) else None)
        if finite:
            outrow['requested_deg']=float(desired[lane])
        rows.append(outrow)
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'trace.npz',task=tr,motion=serial,estimated_progress=np.asarray(recorded_progress))
    atomic(out/'complete.json',dict(spec=spec,episodes=rows,n=len(rows),seconds=time.monotonic()-started))
    print(name,len(rows),sum(r['retained'] for r in rows),float(np.median([r['signed_deg'] for r in rows])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,required=True)
    launch(evaluate,p.parse_args())

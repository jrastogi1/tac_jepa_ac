"""Motion-rich continuous trajectories with synchronized separate supervision."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from common_motion import FrozenTeacher, STUDENTS, angle,atomic,launch,multiply,quat_conj,relative_goal,sim
from contacts import ExactContacts,dimensions
from geometric import log
from models import load_student,mask_hidden
from sensor import Contact
from corrected import summarize_signed,pack_measurement


def collect(a):
    torch.set_num_threads(2)
    row=json.loads(a.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
    source=row['source']
    index=row['shard']
    n,ticks=row['envs'],row['ticks']
    out=Path(row['output'])/source/f'shard-{index:03d}'
    if (out/'complete.json').exists():
        return
    out.mkdir(parents=True,exist_ok=True)
    seed=410000+1000*('CT0','F0','F1','F6','recovery','controlled').index(source)+index
    rng=torch.Generator(device='cuda:0').manual_seed(seed+771)
    begin=time.monotonic()
    env,vec=sim(n,seed,True,ticks)
    sensor='F6' if source in ('recovery','controlled') else source
    teacher=FrozenTeacher().eval().to(env.device) if sensor=='CT0' else None
    if teacher is None:
        student,_=load_student(STUDENTS[sensor],env.device)
        state=student.initial(n,env.device)
    legacy=Contact(env,{'F1','F4','F6'})
    exact=ExactContacts(env,palm=True)
    dims,asset=dimensions(env)
    vec.reset()
    axis=torch.zeros(n,3,device=env.device)
    axis[::2,1]=1
    axis[1::2,1]=-1
    target_rotation=torch.full((n,),math.radians(55),device=env.device)
    done=torch.ones(n,device=env.device,dtype=torch.bool)
    alive=done.clone()
    movement=torch.zeros(n,device=env.device)
    actual_increment=movement.clone()
    previous_q=env.object_rot.clone()
    obs_record={}
    labels={}
    physics_record={}
    collect_substeps=row['physics']
    start_tick=int(env.sim.current_time_step_index) if hasattr(env.sim,'current_time_step_index') else 0
    tick_count=0
    low=torch.zeros(n,device=env.device)
    errors=[]
    polarity=[0,0]
    palm=0
    maximum_pairs=0

    def append(storage,d,half=()):
        for k,v in d.items():
            if isinstance(v,torch.Tensor):
                v=v.detach().cpu().numpy()
            if k in half:
                v=v.astype(np.float16)
            storage.setdefault(k,[]).append(v.copy() if isinstance(v,np.ndarray) else v)

    def capture(error,award,sat,tracking):
        nonlocal actual_increment
        delta=log(multiply(env.object_rot,quat_conj(previous_q)))
        actual_increment=(delta*axis).sum(-1)
        append(labels,dict(delta=delta,drop=env.reset_terminated,post_q=env.object_rot,
                           post_position=env.object_pos,signed_delta=actual_increment))

    env.capture=capture
    if collect_substeps:
        original_update=env.scene.update
        def substep(dt):
            nonlocal tick_count
            original_update(dt)
            tick_count+=1
            p,no,_,m,extra=exact.read(6)
            quat=env.object.data.root_quat_w
            position=env.object.data.root_pos_w-env.scene.env_origins
            raw=pack_measurement(p,no,extra['signed_weight'],m&alive[:,None,None])
            append(physics_record,dict(tick=start_tick+tick_count,exact=raw,q=quat,position=position,
                      active=alive.clone()),half=('exact',))
        env.scene.update=substep

    with torch.inference_mode():
        for i in range(ticks):
            env.fixed.fill_(True)
            if teacher is not None:
                change=done|(movement.abs()>=math.radians(30))
                env.goal_rot[change]=relative_goal(env.object_rot[change],axis[change],target_rotation[change])
                movement[change]=0
            obs=vec.get_observations()['policy']
            p,normal,w,mask,frame=exact.read(6)
            mask&=alive[:,None,None]&~done[:,None,None]
            signed=frame['signed_weight']
            mag,center,present,net,_=summarize_signed(signed,normal,frame['local'],mask)
            _,_,_,_,moment=summarize_signed(signed,frame['normal_local'],frame['local'],mask)
            tactile=legacy.sample()
            for value in tactile.values():
                value[done]=0
            polarity[0]+=int(((signed< -1e-6)&mask).sum())
            polarity[1]+=int(((signed>1e-6)&mask).sum())
            palm+=int(present[:,16:].any(1).sum())
            maximum_pairs=max(maximum_pairs,int(mask.sum(-1).max()))
            if i:
                difference=(net[:,:16]-tactile['F1'].view(n,16,3)*20).abs()
                if alive.any():
                    errors.append(float(difference[alive].amax()))
            f2=torch.cat((present[...,None].float(),center/.05),-1).flatten(1)
            saved_x=torch.cat((obs[:,:32],obs[:,108:124].clamp(-1,1),obs[:,124:140],obs[:,141:142],axis),-1)
            if teacher is not None:
                action=teacher(obs)
            else:
                x=saved_x if sensor=='F0' else torch.cat((saved_x,tactile[sensor]),-1)
                prediction,state=student.sequence(x[None],state)
                action=prediction[0][0]
            if source=='recovery' and 92<=i<104:
                action=action+.15*torch.randn(action.shape,device=env.device,generator=rng)
            if source=='controlled':
                if i in (60,320):
                    target=env.cur_targets
                    lim_l,lim_u=env.hand_dof_lower_limits,env.hand_dof_upper_limits
                    fixed=(2*(target-lim_l)/(lim_u-lim_l)-1).clamp(-1,1)
                if 60<=i<105 or 320<=i<380:
                    action=fixed
            raw=pack_measurement(p,normal,signed,mask)
            append(obs_record,dict(common=saved_x,action=action.clamp(-1,1),F1=tactile['F1'],F2=f2,
                       F6=tactile['F6'],tangential=tactile['F4'][:,48:],moments=moment.flatten(1),
                       exact=raw,links=torch.cat((frame['link'],frame['link_q']),-1),
                       active=alive.clone(),physics_tick=start_tick+4*i),
                   half=('common','action','F1','F2','F6','tangential','moments','exact','links'))
            append(labels,dict(q=obs[:,35:39],position=obs[:,32:35],velocity=obs[:,39:42],
                               angular=obs[:,42:45]/.2,active=alive.clone()))
            previous_q=env.object_rot.clone()
            _,_,done,_=vec.step(action)
            done=done.bool()
            if teacher is None:
                state=mask_hidden(state,done)
            alive &= ~done
            movement+=actual_increment
    arrays={k:np.stack(v) for k,v in obs_record.items()}
    truth={k:np.stack(v) for k,v in labels.items()}
    if any(not np.isfinite(v).all() for v in (*arrays.values(),*truth.values())):
        raise RuntimeError('Non-finite motion corpus values')
    saved_physics={k:np.stack(v) for k,v in physics_record.items()} if collect_substeps else None
    sync=None
    if saved_physics is not None:
        if len(saved_physics['tick'])!=4*ticks:
            raise RuntimeError('Physics capture failed the four-substep timing check')
        q= saved_physics['q'][3::4]
        target=truth['post_q']
        active=truth['active']
        sync=float(torch.rad2deg(angle(torch.from_numpy(q[active]),torch.from_numpy(target[active]))).max())
        if sync>.05:
            raise RuntimeError(f'Physics substep/decision pose misalignment {sync:.4f} deg')
    if not polarity[0] or not arrays['F2'].any():
        raise RuntimeError(f'Centroid quality gate failed {polarity}')
    np.savez_compressed(out/'observations.npz',**arrays)
    np.savez_compressed(out/'supervision.npz',**truth)
    np.save(out/'contact-sites.npy',legacy.site_layouts['F6'].cpu().numpy())
    if saved_physics is not None:
        np.savez_compressed(out/'physics.npz',**saved_physics)
    active=truth['active']
    integrated=(truth['signed_delta']*active).sum(0)
    summary=dict(seeds=[seed]*n,reset_ids=[f'{seed}-{i}' for i in range(n)],source=source,n=n,ticks=ticks,
                 active_decisions=int(active.sum()),dimensions_m=dims,negative_pairs=polarity[0],
                 positive_pairs=polarity[1],palm_frames=palm,peak_pairs=maximum_pairs,
                 force_check_mean_max_n=float(np.mean(errors)) if errors else None,
                 substep_count=4*ticks if collect_substeps else 0,substep_alignment_max_deg=sync,
                 correct_axis_revolution=int((integrated>=2*math.pi).sum()),median_net_deg=float(np.rad2deg(np.median(integrated))),
                 retained=int((active[-1]&~truth['drop'][-1]).sum()),links=list(exact.names),seconds=time.monotonic()-begin)
    atomic(out/'complete.json',summary)
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,required=True)
    launch(collect,p.parse_args())

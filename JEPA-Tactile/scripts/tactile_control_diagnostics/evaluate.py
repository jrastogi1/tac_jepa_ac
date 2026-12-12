"""Matched physical execution, privileged state sensitivity, and controller switching."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from common import (SCRIPTS, FrozenTeacher, estimator_input, physical_action, policy_input,
                    public, quat_conj, state_labels)
from task_math import angle, multiply, relative_goal
from runtime import configs, launch
from panels import ANGLES, sample_axes, scenario
from analysis import episode, group
from sensors import attach, enable, enable_contact_processing, read as read_force


def quaternion(x):
    return torch.nn.functional.normalize(x,dim=-1)


def adapter(obs,state,mode,progress=None,verified=None):
    x=obs.clone()
    if mode in ('H1','H4','H5','H6'):
        x[:,35:39]=quaternion(state[:,:4])
    if mode in ('H2','H4','H5','H6'):
        x[:,32:35]=state[:,4:7]
    if mode in ('H3','H5','H6'):
        x[:,39:42]=state[:,7:10]
        x[:,42:45]=state[:,10:13]*.2
    x[:,52:56]=multiply(x[:,35:39],quat_conj(x[:,48:52]))
    if mode=='H6':
        if progress is None or verified is None:
            raise ValueError('Estimated deployment requires estimated task state')
        x[:,142]=progress
        x[:,143]=verified
    return x


def evaluation_scenario(condition):
    shard=condition.get('shard',0)
    bank='student-test' if condition.get('test') else 'student-dev'
    seed,ticks,_,axes,degrees,categories=scenario('distill',shard,bank,condition.get('n',128))
    panel=condition.get('panel','distill')
    if condition.get('qualification'):
        seed+=31_000
    seed+=condition.get('seed_offset',0)
    rng=np.random.default_rng(seed)
    if panel=='world-y':
        degrees=np.repeat(ANGLES,2)
        axes=np.tile([0.,1.,0.],(len(degrees),1))
    elif panel=='random-180':
        degrees=np.full_like(degrees,180.)
        axes=sample_axes(rng,len(degrees))
    elif panel=='haar':
        q=rng.normal(size=(len(degrees),4))
        q/=np.linalg.norm(q,axis=-1,keepdims=True)
        axes=q[:,1:]*np.where(q[:,:1]<0,-1.,1.)
        axes/=np.linalg.norm(axes,axis=-1,keepdims=True)
        degrees=np.degrees(2*np.arccos(np.clip(np.abs(q[:,0]),0,1)))
    elif panel not in ('distill','successive'):
        raise ValueError(f'Unknown evaluation panel {panel}')
    if panel!='distill':
        categories=[panel]*len(degrees)
    return seed,condition.get('ticks',ticks),axes,degrees,categories


class ForcePerturbation:
    def __init__(self,config,reference,seed):
        self.config=config
        self.generator=torch.Generator(device=reference.device).manual_seed(seed+85141)
        self.history=[]

    def __call__(self,force):
        c=self.config
        if 'latency' in c:
            self.history.append(force.clone())
            delay=c['latency']
            if len(self.history)<=delay:
                return torch.zeros_like(force)
            return self.history.pop(0)
        if 'noise_N' in c:
            return force+torch.randn(force.shape,device=force.device,generator=self.generator)*c['noise_N']
        if 'dropout' in c:
            mask=torch.rand(force.shape[:-1],device=force.device,generator=self.generator)<c['dropout']
            return force.masked_fill(mask.unsqueeze(-1),0)
        if 'link' in c:
            force=force.clone()
            force[:,c['link']]=0
            return force
        if 'resolution_N' in c:
            return (force/c['resolution_N']).round()*c['resolution_N']
        return force*c.get('scale',1.)+c.get('bias_N',0.)


class Perturbation:
    def __init__(self,c,obs,seed):
        self.c=c
        self.base=state_labels(obs)
        self.generator=torch.Generator(device=obs.device).manual_seed(seed+70000)
        self.fixed=self.noise() if 'field' in c and c['field']!='task' else None
        self.delta=self.fixed
        self.history=[]
        self.cube=obs[:,35:39]
        self.dwell=torch.zeros_like(obs[:,142])
        self.verified=torch.zeros_like(obs[:,143])

    def noise(self):
        if self.c['field']=='orientation':
            r=torch.randn((len(self.base),3),device=self.base.device,generator=self.generator)
            return torch.nn.functional.normalize(r,dim=-1)
        return torch.randn((len(self.base),3),device=self.base.device,generator=self.generator)

    def __call__(self,obs):
        cfg=self.c
        if 'delay' in cfg:
            self.history.append(state_labels(obs))
            self.history=self.history[-(cfg['delay']+1):]
            return adapter(obs,self.history[0],'H5')
        field=cfg.get('field')
        if field is None:
            return obs
        if field=='task':
            x=obs.clone()
            if cfg.get('estimated'):
                near=angle(obs[:,35:39],obs[:,48:52])<=obs[:,144]
                self.dwell=torch.where(near,self.dwell+1,0.)
                self.verified=torch.maximum(self.verified,(self.dwell>=obs[:,145]*30).float())
                x[:,142]=(self.dwell/(obs[:,145]*30)).clamp_max(1)
                x[:,143]=self.verified
            for col in ('dwell','verified','remaining'):
                if col in cfg:
                    x[:,{'remaining':141,'dwell':142,'verified':143}[col]]=cfg[col]
            return x
        state=state_labels(obs).clone()
        if cfg['process']=='constant':
            delta=self.fixed
        elif cfg['process']=='independent':
            delta=self.noise()
        else:
            self.delta=.97*self.delta+math.sqrt(1-.97**2)*self.noise()
            delta=self.delta
        size=cfg['size']
        if field=='orientation':
            axis=torch.nn.functional.normalize(delta,dim=-1)
            amount=torch.full_like(obs[:,0],math.radians(size))
            if cfg['process']=='drift':
                amount*=delta.norm(dim=-1)
            state[:,:4]=relative_goal(state[:,:4],axis,amount)
            return adapter(obs,state,'H1')
        if field=='position':
            state[:,4:7]+=delta*size
            return adapter(obs,state,'H2')
        if field=='linear':
            state[:,7:10]+=delta*size
        elif field=='angular':
            state[:,10:13]+=delta*size
        return adapter(obs,state,'H3')


def main(args):
    from environment import PrecisionEnv
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    torch.set_num_threads(2)
    start=time.monotonic()
    idx=int(os.getenv('SLURM_ARRAY_TASK_ID','0')) if args.index is None else args.index
    with args.matrix.open() as f:
        entries=json.load(f)
    condition=entries[idx]
    name=condition['name']
    shard=condition.get('shard',0)
    seed,ticks,axes,degrees,cats=evaluation_scenario(condition)
    n=len(degrees)
    metadata=None
    if condition.get('reset_match'):
        metadata=json.loads(Path(condition['reset_match']).read_text())
        archived_episodes=metadata['episodes']
        seed,ticks,n=archived_episodes[0]['seed'],metadata['ticks'],len(archived_episodes)
        if not all(r['seed']==seed and r['lane']==i for i,r in enumerate(archived_episodes)):
            raise ValueError('The archived shards must publish the common reset seed and all lanes in order')
        axes=np.asarray([r['axis'] for r in archived_episodes])
        degrees=np.asarray([r['requested_angle'] for r in archived_episodes])
        cats=[r['category'] for r in archived_episodes]
    args.output.mkdir(parents=True,exist_ok=True)
    out=args.output/name/f'shard-{shard}'
    if (out/'complete.json').is_file():
        return
    if out.exists():
        out.rename(out.with_name(out.name+'.incomplete-'+os.getenv('SLURM_JOB_ID','local')))
    out.mkdir(parents=True)
    cfg,agent=configs(n,seed)
    cfg.episode_length_s=max(300,ticks)/30
    if 'geometry' in condition:
        from scripts.geometry_precision_ppo.geometry import configure
        configure(cfg,condition['geometry'])
    tactile=any(k in condition for k in ('student','clone','estimator','online')) or condition.get('tactile',False)
    if tactile:
        enable(cfg)

    class Env(PrecisionEnv):
        def _setup_scene(self):
            super()._setup_scene()
            if tactile:
                enable_contact_processing()

    env=Env(cfg)
    sensor=attach(env) if tactile else None
    env.tolerance=math.radians(5)
    env.required=30
    env.excursion_limit=.1 if condition.get('retention','excursion')=='excursion' else None
    axis=torch.as_tensor(axes,device=env.device,dtype=torch.float32)
    radians=torch.as_tensor(np.deg2rad(degrees),device=env.device,dtype=torch.float32)
    successive=condition.get('panel')=='successive'
    env.evaluation=(None,None) if successive else (axis,radians)
    vec=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
    teacher=FrozenTeacher(condition['coupled'],require_original=False).to(env.device).eval() if 'coupled' in condition else FrozenTeacher().to(env.device).eval()
    env.reset(seed=seed)
    physical_settings={}
    if 'mass_scale' in condition or 'friction_scale' in condition:
        view=env.object.root_physx_view
        ids=torch.arange(n,device='cpu')
        if 'mass_scale' in condition:
            mass=view.get_masses()*condition['mass_scale']
            inertia=view.get_inertias()*condition['mass_scale']
            view.set_masses(mass,ids)
            view.set_inertias(inertia,ids)
            torch.testing.assert_close(view.get_masses(),mass)
            physical_settings['object_mass_kg']=float(mass[0].reshape(-1)[0])
        if 'friction_scale' in condition:
            materials=view.get_material_properties()
            materials[...,:2]*=condition['friction_scale']
            view.set_material_properties(materials,ids)
            torch.testing.assert_close(view.get_material_properties(),materials)
            physical_settings['object_friction_coefficients']=materials[0,:,:2].tolist()
    obs=vec.get_observations()['policy']
    if condition.get('reset_match'):
        with np.load(Path(condition['reset_match']).parent/'initial.npz') as archived:
            for field,actual in (('object',env.object.data.root_state_w),('joints',env.hand_dof_pos),
                                 ('joint_vel',env.hand_dof_vel),('target',env.cur_targets),('goal',env.goal_rot)):
                np.testing.assert_allclose(actual.cpu().numpy(),archived[field],atol=3e-6,rtol=1e-6,
                                           err_msg=f'Archived reset mismatch in {field}')
    expected=relative_goal(obs[:,35:39],axis,radians)
    if not successive:
        torch.testing.assert_close(obs[:,48:52],expected)
    calibration=obs[:,35:39].clone()
    reset_error=angle(calibration,obs[:,48:52])
    if successive:
        degrees=torch.rad2deg(reset_error).cpu().numpy()
    target=env.cur_targets.clone()
    lo,hi=env.hand_dof_lower_limits.clone(),env.hand_dof_upper_limits.clone()
    hold=(2*(target-lo)/(hi-lo)-1).clamp(-1,1)
    alive=torch.ones(n,dtype=torch.bool,device=env.device)
    initial_active=torch.arange(n,device=env.device)
    recording=condition.get('execution') is not None
    if condition.get('subset_lanes'):
        initial_active=torch.tensor(condition['subset_lanes'],device=env.device)
    trace=[]
    actions=[]
    estimation=[]
    rich_samples=[]
    aggregation=[]
    previous_raw=torch.zeros_like(hold)
    last_force=torch.zeros((n,16,3),device=env.device)
    force_perturb=ForcePerturbation(condition.get('force_perturbation',{}),last_force,seed)
    current_force=last_force
    prev_command=env.cur_targets.clone()
    estimated_dwell=torch.zeros(n,device=env.device)
    estimated_verification=torch.zeros_like(estimated_dwell)
    estimated_goal=obs[:,48:52].clone()
    switched=torch.zeros_like(alive)
    switch_tick=torch.zeros(n,dtype=torch.int32,device=env.device)
    act=reference=teacher_obs=None
    perturb=Perturbation(condition,obs,seed)
    rng=torch.Generator(device=env.device).manual_seed(seed+90501)
    learner=clone=estimator=online=None
    history=[]
    if 'student' in condition:
        from student import Student
        st=torch.load(condition['student'],map_location=env.device,weights_only=True)
        learner=Student(st['variant']).to(env.device).eval()
        learner.load_state_dict(st['model'])
        history_length=st['history']
    if 'clone' in condition:
        from clone import restore
        clone=restore(condition['clone'],env.device)
    if 'estimator' in condition:
        sys.path.insert(0,str(SCRIPTS/'tactile_state_estimation'))
        from estimator import restore, Tracker
        estimator=Tracker(restore(condition['estimator'],env.device),calibration)
    if 'online' in condition:
        sys.path.insert(0,str(SCRIPTS/'direct_tactile_ppo'))
        from train import restore_policy
        online,online_variant=restore_policy(condition['online'],env.device)

    def capture(error,award,sat,tracking):
        nonlocal prev_command
        cmd=env.cur_targets
        angular=env.object_angvel
        trace.append(torch.cat((torch.stack((error,(env.object_pos-env.start_pos).norm(dim=-1),
                           sat,tracking,award,env.reset_terminated,alive),1),
                           angular,env.object_pos,env.object_rot,env.goal_rot,
                           (cmd-prev_command).abs().mean(-1)[:,None]),1))
        if recording:
            applied=env.hand.data.joint_pos_target[:,env.actuated_dof_indices]
            actions.append(torch.stack((reference,act,act.clamp(-1,1),physical_action(act,lo,hi),
                                        cmd,applied,env.hand_dof_pos,obs[:,108:124],teacher_obs[:,108:124]),1))
        prev_command=cmd.clone()

    env.capture=capture
    with torch.inference_mode():
        for t in range(ticks):
            teacher_obs=perturb(obs)
            if tactile:
                current_force=force_perturb(read_force(sensor).clone() if t else last_force)
            if condition.get('sensor_audit') and t%8==0:
                from contact_information import sampled
                channels=sampled(env,sensor)
                rich_samples.append({k:v.clone() for k,v in channels.items()})
            if estimator:
                state=estimator.step(estimator_input(public(obs,calibration),current_force))
                err=angle(state[:,:4],obs[:,48:52])
                near=err<=obs[:,144]
                if t:
                    changed=(estimated_goal!=obs[:,48:52]).any(-1)
                    estimated_goal.copy_(obs[:,48:52])
                    estimated_dwell=torch.where(near&~changed,estimated_dwell+1,0)
                    estimated_verification.masked_fill_(changed,0)
                    estimated_verification=torch.maximum(estimated_verification,(estimated_dwell>=30).float())
                teacher_obs=adapter(obs,state,condition.get('substitution','H6'),
                                    (estimated_dwell/30).clamp_max(1),estimated_verification)
                estimation.append(torch.cat((state,state_labels(obs)),1))
            execution=condition.get('execution','A0')
            if execution=='A3':
                teacher_obs=teacher_obs.clone()
                teacher_obs[:,108:124]=previous_raw
            reference=teacher(teacher_obs)
            act=reference
            if execution in ('A1','A3'):
                act=reference.clamp(-1,1)
            if execution=='A2':
                act=(2*(physical_action(reference,lo,hi)-lo)/(hi-lo)-1).clamp(-1,1)
            previous_raw=reference
            if condition.get('control')=='passive':
                act=hold
            elif condition.get('control')=='random':
                act=torch.rand((n,16),device=env.device,generator=rng)*2-1
            if learner:
                history.append((public(obs,calibration),current_force.clone()))
                history=history[-history_length:]
                h=[history[0]]*(history_length-len(history))+history
                student=learner(*(torch.stack(k,dim=1) for k in zip(*h)))
                mode=condition.get('switch','student-only')
                if mode.startswith('teacher-error'):
                    switched|=angle(obs[:,35:39],obs[:,48:52])<=math.radians(condition['switch_value'])
                    student_active=switched
                elif mode=='teacher-prefix':
                    student_active=torch.full_like(alive,t>=condition['switch_value'])
                elif mode=='student-prefix':
                    student_active=torch.full_like(alive,t<condition['switch_value'])
                else:
                    student_active=torch.ones_like(alive)
                if mode=='student-prefix':
                    new=(~student_active)&(switch_tick==0)
                else:
                    new=student_active&(switch_tick==0)
                switch_tick[new]=t+1
                act=torch.where(student_active[:,None],student,reference)
            if clone:
                visible=public(obs,calibration)
                act=clone.rollout(obs,visible,current_force)
                if 'dagger_beta' in condition:
                    takeover=torch.rand(n,device=env.device,generator=rng)<condition['dagger_beta']
                    act=torch.where(takeover[:,None],reference,act)
                    aggregation.append(torch.cat((obs,visible,current_force.flatten(-2),reference,
                                                  takeover[:,None],alive[:,None]),1))
            if online:
                from tensordict import TensorDict
                x=policy_input(obs,calibration,current_force if online_variant not in ('R0','R2') else None)
                act=online.act_inference(TensorDict({'policy':x},batch_size=[n],device=env.device))
            nxt,_,done,_=vec.step(act)
            alive &= ~done.bool()
            if online:
                online.reset(done)
            if estimator:
                estimator.reset_lanes(done)
            obs=nxt['policy']
    array=torch.stack(trace).cpu().numpy()
    mask=array[:,:,6].astype(bool)
    indices=initial_active.cpu().tolist()
    np.savez_compressed(out/'trace.npz',trace=array[:,indices],initial_quaternion=calibration[indices].cpu().numpy(),
                        requested_angle=degrees[indices])
    if actions:
        stored=torch.stack(actions).cpu().numpy()
        assert np.max(np.abs(stored[:,:,3][mask]-stored[:,:,5][mask]))<4e-6
        np.savez_compressed(out/'actions.npz',trace=stored[:,indices],fields=[
            'teacher_raw','executed_raw','clipped','scaled_target','command','applied','joint_position',
            'actual_previous_action','teacher_previous_action'])
    initial=calibration.cpu().numpy()
    min_error=reset_error.cpu().numpy()
    rows=[]
    for lane in indices:
        tr=array[:,lane]
        physical=tr[tr[:,6].astype(bool)]
        q=np.vstack((initial[lane],physical[:,13:17]))
        increments=np.rad2deg(2*np.arccos(np.clip(np.abs(np.sum(q[:-1]*q[1:],-1)),0,1)))
        start_dis=np.rad2deg(2*np.arccos(np.clip(np.abs(q @ initial[lane]),0,1)))
        row=episode(tr,ticks)
        initial_error=math.degrees(float(min_error[lane]))
        reset_id=metadata['episodes'][lane]['reset_hash'] if metadata else f'{seed}-{lane}'
        row.update(reset_hash=reset_id,seed=seed,lane=lane,requested_angle=float(degrees[lane]),
                   category=cats[lane],axis=axes[lane].tolist(),initial_error=initial_error,
                   progress_fraction=(initial_error-row['error_minimum'])/max(1.,initial_error),
                   maximum_rotation_deg=float(start_dis.max()),rotation_path_deg=float(increments.sum()),
                   stationary_fraction=float(np.mean(np.linalg.norm(physical[:,7:10],axis=-1)<.15)),
                   mean_command_change_rad=float(physical[:,21].mean()),mean_speed=float(np.linalg.norm(physical[:,7:10],axis=-1).mean()),
                   switch_tick=int(switch_tick[lane]))
        rows.append(row)
    if rich_samples:
        obs={k:torch.stack([row[k] for row in rich_samples]).cpu().numpy() for k in rich_samples[0]}
        assert all(np.isfinite(v).all() for v in obs.values())
        np.savez_compressed(out/'sensor-ablation.npz',**obs)
        norms=np.linalg.norm(obs['world'],axis=-1)
        loaded=norms[norms>1e-5]
        notes=dict(sampled_every_decisions=8,links=16,physics_hz=120,decision_hz=30,
            fraction_nonzero=float((norms>1e-5).mean()),
            nonzero_norm_quantiles_N=np.quantile(loaded,[.1,.5,.9]).tolist() if len(loaded) else None,
            nonzero_tangent=float((np.linalg.norm(obs['link_local_tangential'],axis=-1)>1e-5).mean()),
            abs_unfiltered_residual_N=float(np.linalg.norm(obs['unaccounted_object_force'],axis=-1).mean()),
            frames=['world','hand','link_local'],oracle=['contact_centroid','contact_moment','tangential'],
            taxel_model_available=False)
        (out/'sensor-ablation.json').write_text(json.dumps(notes,indent=2)+'\n')
    if estimation:
        states=torch.stack(estimation).cpu().numpy()
        np.savez_compressed(out/'estimated-state.npz',states=states[:,indices],active=mask[:,indices])
    if aggregation:
        privileged,proprio,force,expert,takeover,active=(x.cpu().numpy() for x in
            torch.stack(aggregation).split((146,74,48,16,1,1),dim=-1))
        np.savez_compressed(out/'dagger-labels.npz',privileged=privileged,proprio=proprio,
                            force=force.reshape(ticks,n,16,3),teacher=expert,
                            takeover=takeover[...,0].astype(bool),active=active[...,0].astype(bool),
                            lo=lo.cpu().numpy(),hi=hi.cpu().numpy())
    report=dict(condition=condition,seed=seed,ticks=ticks,n=n,elapsed_seconds=time.monotonic()-start,
                decisions=n*ticks,physics_steps=n*ticks*4,physical=physical_settings,episodes=rows)
    tmp=out/'complete.tmp'
    tmp.write_text(json.dumps(report,allow_nan=False)+'\n')
    tmp.replace(out/'complete.json')
    print(name,shard,len(rows),sum(r['terminal'] for r in rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--index',type=int)
    launch(main,p.parse_args())

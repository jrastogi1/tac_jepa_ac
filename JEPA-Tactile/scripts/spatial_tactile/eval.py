"""Autonomous evaluation and separate uninterrupted teacher recovery checks."""
import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from base import FrozenTeacher, atomic, launch, sim
from analysis import episode, group
from dagger import actor_input, open_tracker, variants
from scripts.tactile_control_diagnostics.evaluate import evaluation_scenario
from models import load_factor, load_student, mask_hidden
from sensor import Contact


def main(a):
    torch.set_num_threads(2)
    index=a.index if a.index is not None else int(os.getenv('SLURM_ARRAY_TASK_ID','0'))
    n,int_ticks=a.envs,a.ticks
    seed,ticks,axes,degrees,categories=evaluation_scenario(
        dict(shard=index,n=n,panel=a.panel,ticks=int_ticks,qualification=a.locked,seed_offset=51_000))
    n=len(degrees)
    path=a.output/f'shard-{index:03d}'
    if (path/'complete.json').exists():
        return
    path.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    cfg={}
    if a.kind=='student':
        payload=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        cfg=payload['manifest']
    sensor=cfg.get('sensor','F0')
    oracle=cfg.get('oracle','O0')
    sensed=variants(sensor,oracle)
    if a.audit_sensor:
        sensed={'F1','F2','F3','F4','F5','F6','F7','F8'}
    env,vec=sim(n,seed,sensed!={'F0'},int_ticks,a.tolerance,a.geometry)
    env.excursion_limit=.1 if a.retention=='10cm' else None
    if a.panel=='successive':
        env.bank_mode='precision-successive'
    elif a.panel!='training':
        env.evaluation=(torch.as_tensor(axes,device=env.device,dtype=torch.float32),
                        torch.as_tensor(np.deg2rad(degrees),device=env.device,dtype=torch.float32))
    selection=cfg.get('site_selection')
    contact=Contact(env,sensed,selected=json.loads(Path(selection).read_text()) if selection else None)
    vec.reset()
    device=env.device
    if a.mass_scale!=1. or a.friction_scale!=1.:
        ids=torch.arange(n,device='cpu')
        view=env.object.root_physx_view
        if a.mass_scale!=1.:
            mass=view.get_masses()*a.mass_scale
            view.set_masses(mass,ids)
            view.set_inertias(view.get_inertias()*a.mass_scale,ids)
            torch.testing.assert_close(view.get_masses(),mass)
        if a.friction_scale!=1.:
            materials=view.get_material_properties()
            materials[...,:2]*=a.friction_scale
            view.set_material_properties(materials,ids)
            torch.testing.assert_close(view.get_material_properties(),materials)
    generator=torch.Generator(device=device).manual_seed(seed+25000)
    tracker=open_tracker(cfg.get('estimator'),env)
    expert=FrozenTeacher().to(device).eval()
    net=None
    if a.kind=='factor':
        net=load_factor(a.checkpoint,device)
    elif a.kind=='student':
        net,_=load_student(a.checkpoint,device)
        h=net.initial(n,device)
    obs=vec.get_observations()['policy']
    alive=torch.ones(n,device=device,dtype=torch.bool)
    done=alive.clone()
    trace=[]
    actual_goals=obs[:,48:52].clone()
    q_start=obs[:,35:39].clone()
    from task_math import angle
    initial_error=torch.rad2deg(angle(actual_goals,q_start)).cpu().numpy()
    record_actions=[]

    def capture(error,award,sat,tracking):
        trace.append(torch.cat((torch.stack((error,(env.object_pos-env.start_pos).norm(dim=-1),
                              sat,tracking,award,env.reset_terminated,alive),1),
                              env.object_angvel,env.object_pos,env.object_rot,env.goal_rot),1).cpu().numpy())
    env.capture=capture
    from common import physical_action
    lo,hi=env.hand_dof_lower_limits,env.hand_dof_upper_limits
    with torch.inference_mode():
        for t in range(ticks):
            teacher=expert(obs)
            if a.audit_sensor:
                contact.sample()
            if a.kind=='factor':
                raw=net(obs)
            elif a.kind=='student':
                m=contact.sample()
                for v in m.values():
                    v[done]=0
                    if a.dropout:
                        missing=torch.rand((n,1),device=device,generator=generator)<a.dropout
                        v.masked_fill_(missing,0.)
                x=actor_input(obs,env.calibrated,m,sensor,oracle,tracker,cfg.get('matched_width',0))
                result,h=net.sequence(x[None],h)
                raw=result[0][0]
            else:
                raw=teacher
            record_actions.append((physical_action(raw,lo,hi)-physical_action(teacher,lo,hi)).square().mean(-1).cpu().numpy())
            act=teacher if a.recover_at is not None and t>=a.recover_at else raw
            new,_,done,_=vec.step(act)
            done=done.bool()
            if net is not None and a.kind=='student':
                h=mask_hidden(h,done)
            if tracker:
                tracker.reset_lanes(done,env.calibrated)
            alive &= ~done
            obs=new['policy']
    trial=np.stack(trace)
    command_error=np.stack(record_actions)
    rows=[]
    for i in range(n):
        active=trial[:,i,6].astype(bool)
        row=episode(trial[:,i],ticks)
        used=trial[active,i]
        e=np.rad2deg(used[:,0])
        safe=~used[:,5].astype(bool)
        for t in (5,10,15,20,30):
            row[f'reach_{t}']=bool(((e<=t)&safe).any())
            row[f'terminal_{t}']=bool(len(used)==ticks and e[-1]<=t and safe[-1])
        rotation=angle(torch.from_numpy(used[:,13:17]),q_start[i].cpu().expand(len(used),4))
        row.update(reset_hash=f'{seed}-{i}',category=categories[i],requested_angle=float(degrees[i]),
                   actual_initial_error_deg=float(initial_error[i]),
                   fraction_progress=float((initial_error[i]-e.min())/max(1.,initial_error[i])),
                   maximum_useful_rotation_deg=float(torch.rad2deg(rotation.max())),
                   target_rmse_rad=float(np.sqrt(command_error[active,i].mean())),
                   alive_at_recovery_switch=bool(active[a.recover_at]) if a.recover_at is not None else None)
        rows.append(row)
    np.savez_compressed(path/'trace.npz',trace=trial)
    readout=dict(samples=n,ticks=ticks,seed=seed,panel=a.panel,tolerance=a.tolerance,
                 retention=a.retention,checkpoint=str(a.checkpoint) if a.checkpoint else None,
                 geometry=a.geometry,mass_scale=a.mass_scale,friction_scale=a.friction_scale,dropout=a.dropout,
                 seconds=time.monotonic()-start,recover_at=a.recover_at,episodes=rows)
    atomic(path/'complete.json',readout)
    print(group(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--kind',choices=('teacher','factor','student'),default='student')
    p.add_argument('--ticks',type=int,default=600)
    p.add_argument('--envs',type=int,default=128)
    p.add_argument('--index',type=int)
    p.add_argument('--panel',choices=('training','distill','world-y','random-180','haar','successive'),default='distill')
    p.add_argument('--tolerance',type=float,default=5)
    p.add_argument('--retention',choices=('stock','10cm'),default='stock')
    p.add_argument('--locked',action='store_true')
    p.add_argument('--audit-sensor',action='store_true')
    p.add_argument('--recover-at',type=int)
    p.add_argument('--geometry',choices=('stock','target'),default='stock')
    p.add_argument('--mass-scale',type=float,default=1.)
    p.add_argument('--friction-scale',type=float,default=1.)
    p.add_argument('--dropout',type=float,default=0.)
    a=p.parse_args()
    if a.panel=='training':
        # Same mixed physical reset and goal sampler as online collection.
        requested=a.panel
        sampler=evaluation_scenario
        def training_sampler(options):
            return sampler(dict(options,panel='distill'))
        evaluation_scenario=training_sampler
    launch(main,a)

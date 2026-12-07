"""Locked dense world-Y evaluator for the frozen privileged baseline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

from common import ANGLES, ROOT, contacts, first_policy, load_banks, signed_increment
sys.path.insert(0,str(ROOT/'scripts'))
from train_mpc_scaffold import start_sim

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--checkpoint',type=Path,required=True)
p.add_argument('--envs',type=int,default=256)
p.add_argument('--repeats',type=int,default=2)
p.add_argument('--panel',choices=('dense','90'),default='dense')
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
app=start_sim()

try:
    import numpy as np
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.rotation_skill import target_quaternion
    from jepa_tactile.reorientation.tactile_ppo import quaternion_error

    torch.set_num_threads(2)
    env=ReorientationEnv(a.envs,track_contact_points=True)
    bank,groups=load_banks(env.device)
    lanes=torch.arange(env.n,device=env.device)
    angles=ANGLES if a.panel=='dense' else (-90,90)
    cases=[(grasp,angle,repeat) for grasp in groups['validation'] for angle in angles for repeat in range(a.repeats)]
    centers=[]
    rows=[]
    model=first_policy(env,a.checkpoint)
    with torch.no_grad():
        for start in range(0,len(cases),env.n):
            real=cases[start:start+env.n]
            ids,degrees,_=zip(*(real+[real[-1]]*(env.n-len(real))))
            env.restore_lanes(bank,torch.tensor(ids,device=env.device),lanes)
            for _ in range(10):
                env.command(env.targets,track_tactile=False)
            state=env.object_state()
            initial=state.clone()
            target=target_quaternion(initial[:,3:7],torch.tensor(degrees,dtype=state.dtype,device=env.device))
            previous=torch.zeros(env.n,16,device=env.device)
            dropped=torch.zeros(env.n,dtype=torch.bool,device=env.device)
            drop_tick=torch.zeros_like(lanes)
            reach=torch.zeros_like(lanes)
            within=torch.zeros_like(lanes)
            dwell=torch.zeros_like(lanes)
            switches=torch.zeros_like(lanes)
            saturation=torch.zeros_like(lanes)
            closest=quaternion_error(initial[:,3:7],target)
            turn=torch.zeros_like(closest)
            off_axis=turn.clone()
            contact_mask,_,_=contacts(env)
            trace=[]
            milestones=[]
            for tick in range(1,601):
                if tick%2==1:
                    previous=model(state,target,previous)
                    command=env.targets+.20*previous
                old=state[:,3:7]
                env.command(command,track_tactile=False)
                state=env.object_state()
                error=quaternion_error(state[:,3:7],target)
                moved=(state[:,:3]-initial[:,:3]).norm(dim=-1)
                drop_tick=torch.where((moved>=.10)&~dropped,tick,drop_tick)
                dropped|=moved>=.10
                aligned=(error<=5)&~dropped
                within+=aligned
                if tick%2==0:
                    dwell=torch.where(aligned,dwell+1,0)
                    reach=torch.where((dwell>=3)&(reach==0),tick,reach)
                closest=torch.where(~dropped,torch.minimum(closest,error),closest)
                mask,_,_=contacts(env)
                switches+=((mask!=contact_mask)&~dropped[:,None]).sum(-1)
                contact_mask=mask
                q=env.hand.data.joint_pos[:,env.ids]
                at_limit=((q-env.bounds[:,0])<.03)|((env.bounds[:,1]-q)<.03)
                saturation+=at_limit.sum(-1)
                z,r=signed_increment(old,state[:,3:7],state.new_tensor((0.,1.,0.)))
                turn+=torch.where(dropped,0.,z)
                off_axis+=torch.where(dropped,0.,r)
                speed=state[:,10:13].norm(dim=-1)
                trace.append(torch.cat((state[:,:7],state[:,10:13],mask.to(state.dtype),error[:,None]),dim=-1)
                             [:len(real)].cpu().numpy())
                if tick in (50,160,600):
                    milestones.append(torch.stack((error,~dropped&aligned,dropped,closest,reach,within,switches,
                        saturation/(tick*16),speed,turn.rad2deg(),off_axis.rad2deg(),drop_tick),dim=-1)[:len(real)].cpu().tolist())
            centers.append(np.asarray(trace,dtype=np.float32).transpose(1,0,2))
            keys=('error_deg','terminal','dropped','minimum_error_deg','first_strict_reach_tick','ticks_in_tolerance',
                  'finger_contact_changes','joint_saturation_fraction','angular_speed_rad_s','signed_y_deg','off_axis_deg','drop_tick')
            for i,(grasp,angle,repeat) in enumerate(real):
                rows.append(dict(grasp=grasp,angle=angle,repeat=repeat,
                            horizons={str(t):dict(zip(keys,array[i])) for t,array in zip((50,160,600),milestones)}))
            print(f'{len(rows)}/{len(cases)} validation episodes',flush=True)
    per_angle={str(g):{str(t):dict(episodes=sum(r['angle']==g for r in rows),
                                 successes=sum(int(r['horizons'][str(t)]['terminal']) for r in rows if r['angle']==g))
                       for t in (50,160,600)} for g in angles}
    report=dict(split='validation',checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
              success_tolerance_deg=5,drop_radius_m=.10,angles=angles,per_angle=per_angle,episodes=rows)
    (a.output/'evaluation.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    np.savez_compressed(a.output/'traces.npz',trace=np.concatenate(centers),cases=cases,
                        fields=['x','y','z','qw','qx','qy','qz','wx','wy','wz','index','middle','ring','thumb','error_deg'])
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)

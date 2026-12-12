"""Held-out oracle and autonomous evaluation for the two preserved actor interfaces."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tactile_motion_tracking'))
from common_motion import FrozenTeacher,angle,atomic,launch,sim
from dagger import actor_input
from models import load_student,mask_hidden
from analysis import episode
from sensor import Contact
from coupled import Observer


def run(args):
    from scripts.tactile_control_diagnostics.evaluate import evaluation_scenario
    spec=json.loads(args.matrix.read_text())[int(os.getenv('SLURM_ARRAY_TASK_ID','0'))]
    output=Path(spec['output'])
    if (output/'complete.json').exists():
        return
    seed,ticks,axis,degrees,_=evaluation_scenario(dict(panel=spec['panel'],shard=spec['shard'],
                                                     n=128,ticks=600,seed_offset=176000))
    n=len(degrees)
    env,vec=sim(n,seed,True,ticks)
    env.excursion_limit=.1
    env.evaluation=(torch.as_tensor(axis,device=env.device,dtype=torch.float32),
                    torch.as_tensor(np.deg2rad(degrees),device=env.device,dtype=torch.float32))
    state=torch.load(spec['checkpoint'],map_location=env.device,weights_only=True)
    vec.reset()
    estimator=Observer(env,16,0,1,1)
    estimator.evaluation_mode=spec['mode']
    student=spec['branch']=='r87'
    estimator.model.load_state_dict(state['motion_state' if student else 'observer']['model'])
    if student:
        net,_=load_student(Path(spec['checkpoint']),env.device)
        h=net.initial(n,env.device)
        sensor=Contact(env,{'F1'})
    else:
        net=FrozenTeacher(Path(spec['checkpoint']),require_original=False).to(env.device).eval()
    alive=torch.ones(n,dtype=torch.bool,device=env.device)
    reset=alive.clone()
    trace=[]
    error_sum=0.
    seen=0

    def capture(err,award,saturation,tracking):
        trace.append(torch.cat((torch.stack((err,(env.object_pos-env.start_pos).norm(dim=-1),saturation,
                    tracking,award,env.reset_terminated,alive),-1),env.object_angvel,env.object_pos,
                    env.object_rot,env.goal_rot),-1).cpu().numpy())

    env.capture=capture
    with torch.inference_mode():
        for _ in range(ticks):
            truth=vec.get_observations()['policy']
            obs=estimator.step(truth,reset)
            error=angle(estimator.belief[:,3:7],truth[:,35:39]).rad2deg()
            error_sum+=float((error*alive).sum())
            seen+=int(alive.sum())
            if student:
                force=sensor.sample()
                force['F1'][reset]=0.
                x=actor_input(obs,env.calibrated,force,'F1','O2')
                y,h=net.sequence(x[None],h)
                action=y[0][0]
            else:
                action=net(obs)
            _,_,done,_=vec.step(action)
            reset=done.bool()
            alive&=~reset
            if student:
                h=mask_hidden(h,reset)
    trace=np.asarray(trace)
    rows=[]
    for i,deg in enumerate(degrees):
        record=episode(trace[:,i],ticks)
        rows.append(dict(record,angle_deg=float(deg)))
    atomic(output/'complete.json',dict(spec=spec,n=n,terminal=sum(r['terminal'] for r in rows),
             strict=sum(r['strict'] for r in rows),drops=sum(r['drop'] for r in rows),
             mean_tracking_error_deg=error_sum/max(1,seen),episodes=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,required=True)
    launch(run,p.parse_args())

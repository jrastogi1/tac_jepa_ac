"""Matched passive and frozen-policy tests on training-only stable grasps."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback

from common import ROOT, contacts, first_policy, load_banks, signed_increment

sys.path.insert(0,str(ROOT/'scripts'))
from train_mpc_scaffold import planner_worker, start_sim


def run(args, physics, pipe):
    import numpy as np
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.tactile_ppo import quaternion_error

    torch.set_num_threads(2)
    env = ReorientationEnv(args.envs, config=physics, track_contact_points=True)
    bank, splits = load_banks(env.device)
    grasps = np.random.default_rng(args.seed).choice(splits['train'], 128, replace=False)[:args.envs].tolist()
    lanes = torch.arange(env.n, device=env.device)
    ids = torch.tensor(grasps, device=env.device)
    actor = first_policy(env, ROOT/'runs/rotation-skill-8530369/qualified-90.pt')
    rows = []
    traces = {}
    with torch.no_grad():
        for mode in (('Z0','Z3','Z4') if pipe else ('Z0','Z1','Z2','Z3','Z5')):
            env.restore_lanes(bank, ids, lanes)
            for _ in range(10):
                env.command(env.targets, track_tactile=False)
            state = env.object_state()
            initial = state.clone()
            goal = initial[:,3:7]
            hold = env.targets.clone()
            measured = env.hand.data.joint_pos[:,env.ids].clone()
            previous = torch.zeros_like(hold)
            dwell = torch.zeros_like(lanes)
            first = torch.zeros_like(lanes)
            tolerance = torch.zeros_like(lanes)
            dropped = torch.zeros_like(lanes,dtype=torch.bool)
            travel = torch.zeros_like(lanes,dtype=torch.float)
            off_axis = torch.zeros_like(travel)
            changes = torch.zeros_like(lanes)
            previous_mask,_,_ = contacts(env)
            samples = []
            warm = torch.zeros(env.n,10,16,device=env.device)
            if mode=='Z4':
                env.base.copy_(hold)
            for tick in range(1,601):
                if tick % 2:
                    if mode=='Z4':
                        horizon = min(5,(601-tick)//2)
                        pipe.send(({k:v.cpu().numpy() for k,v in env.snapshot().items()},
                                   goal.cpu().numpy(),initial[:,:3].cpu().numpy(),previous.cpu().numpy(),
                                   previous.cpu().numpy(),warm.cpu().numpy(),[2]*horizon,601-tick))
                        plan=pipe.recv()
                        if isinstance(plan,str):
                            raise RuntimeError(plan)
                        plan=torch.as_tensor(plan,device=env.device)
                        previous=plan[:,0]
                        warm=torch.cat((plan[:,1:],plan[:,-1:].expand(-1,11-plan.shape[1],-1)),dim=1)
                        command=env.base+previous@env.action_basis.T
                    elif mode in ('Z3','Z5'):
                        action = actor(state, goal, previous)
                        previous = torch.where((first>0)[:,None],0.,action) if mode=='Z5' else action
                        command = env.targets + .20*previous
                    elif mode=='Z1':
                        command = env.targets + .20*previous
                    else:
                        command = measured if mode=='Z2' else hold
                before = state[:,3:7]
                env.command(command,track_tactile=False)
                state = env.object_state()
                displacement = (state[:,:3]-initial[:,:3]).norm(dim=-1)
                error = quaternion_error(state[:,3:7],goal)
                dropped |= displacement>=.10
                aligned = (error<=5)&~dropped
                tolerance += aligned
                if tick % 2 == 0:
                    dwell = torch.where(aligned,dwell+1,0)
                    first = torch.where((first==0)&(dwell>=3),tick,first)
                dy, off = signed_increment(before,state[:,3:7],state.new_tensor((0,1,0)))
                travel += dy
                off_axis += off
                mask,force,points = contacts(env)
                changes += (mask!=previous_mask).sum(-1)
                previous_mask = mask
                q = env.hand.data.joint_pos[:,env.ids]
                joint_error = env.targets-q
                clipping = command!=env.targets
                saturation = (env.targets-env.bounds[:,0]<.03)|(env.bounds[:,1]-env.targets<.03)
                samples.append(dict(error=error.cpu(),signed_y=travel.cpu().clone(),off_axis=off_axis.cpu().clone(),
                    object_state=state.cpu(),displacement=displacement.cpu(),joint=q.cpu(),target=env.targets.cpu(),
                    tracking_error=joint_error.cpu(),clipping=clipping.cpu(),saturation=saturation.cpu(),
                    force=force.cpu(),points=points.cpu(),contacts=mask.cpu(),action=previous.cpu(),
                    contact_changes=changes.cpu().clone(),dropped=dropped.cpu().clone()))
            traces[mode] = {key:torch.stack([x[key] for x in samples]) for key in samples[0]}
            rows.extend(dict(mode=mode,grasp=g,reached=int(first[i]),terminal=bool(aligned[i]),
                dropped=bool(dropped[i]),fraction_in_tolerance=float(tolerance[i])/600,error=float(error[i]))
                for i,g in enumerate(grasps))
            print(mode,int(aligned.sum()),'/',env.n,flush=True)
    torch.save(traces,args.output/'traces.pt')
    (args.output/'stability.json').write_text(json.dumps(dict(seed=args.seed,ticks=600,episodes=rows),indent=2))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--envs',type=int,default=128)
    p.add_argument('--seed',type=int,default=218713)
    p.add_argument('--mpc',action='store_true')
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    physics=json.loads((ROOT/'configs/reorientation-v1.json').read_text())
    process=None
    pipe=None
    try:
        if a.mpc:
            physics.update(action_scale=.48,joint_residual_scale=.70)
            context=mp.get_context('spawn')
            pipe,other=context.Pipe()
            process=context.Process(target=planner_worker,
                args=(other,physics,a.envs,32,a.seed,3,True,True,8,True,True,True,True))
            process.start()
            other.close()
            if pipe.recv()!='ready':
                raise RuntimeError('MPC failed to start')
        app = start_sim()
        run(a,physics,pipe)
        if process:
            pipe.send(None)
            process.join(10)
            if process.is_alive():
                process.terminate()
    except Exception:
        traceback.print_exc()
        if process and process.is_alive():
            process.terminate()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)

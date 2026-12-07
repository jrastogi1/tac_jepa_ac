"""Cross simulator use and reset API on matched recorded training windows."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from common import ROOT, contacts, load_banks

sys.path.insert(0,str(ROOT/'scripts'))
from train_mpc_scaffold import start_sim

SOURCES = (8547038,8547039,8547161,8547162)


def run(args):
    import numpy as np
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.tactile_ppo import quaternion_error

    torch.set_num_threads(2)
    windows = []
    files = [torch.load(ROOT/f'runs/contact-hierarchy-{job}/trajectories.pt',weights_only=True) for job in SOURCES]
    for job,data in zip(SOURCES,files):
        timeline = data['trace']
        for row in range(len(data['rows'])):
            for start in (0,20,40,60):
                if start+40>=len(timeline) or bool(timeline[start]['dropped'][row]):
                    continue
                windows.append((job,row,start,timeline,data['handoffs']))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(windows)
    physics = json.loads((ROOT/'configs/reorientation-v1.json').read_text())
    physics.update(action_scale=.48,joint_residual_scale=.70)
    env = ReorientationEnv(len(windows),config=physics,track_contact_points=True)
    _, splits = load_banks(env.device)
    lanes = torch.arange(env.n,device=env.device)

    def measured(offset,key):
        return torch.stack([t[start+offset][key][row] for _,row,start,t,_ in windows]).to(env.device)

    def restore(snapshot):
        if args.lane_reset:
            env.restore_lanes(snapshot,lanes,lanes)
        else:
            env.restore(snapshot,warmup=0)
        env.history.copy_(snapshot['history'])

    assert all(int(bank['grasp'][row]) in splits['train'] for _,row,_,_,bank in windows)
    snapshot = {key:measured(0,key) for key in env.snapshot()}
    origin = torch.stack([bank['origin'][row] for _,row,_,_,bank in windows]).to(env.device)
    if args.used:
        restore(snapshot)
        for step in range(1,41):
            env.step(measured(step,'action'))
    restore(snapshot)
    output = []
    dropped = torch.zeros_like(lanes,dtype=torch.bool)
    for step in range(1,41):
        env.step(measured(step,'action'))
        state = env.object_state()
        dropped |= (state[:,:3]-origin).norm(dim=-1)>=.10
        if step not in (1,2,10,40):
            continue
        truth = measured(step,'object_state')
        mask, force, _ = contacts(env)
        reference_mask = measured(step,'contact_mask')
        switch = torch.stack([measured(t,'contact_mask') for t in range(step+1)]).diff(dim=0).any(dim=(0,2))
        angle = quaternion_error(state[:,3:7],truth[:,3:7])
        position = (state[:,:3]-truth[:,:3]).norm(dim=-1)
        joints = (env.hand.data.joint_pos[:,env.ids]-measured(step,'joint_pos')).square().mean(-1).sqrt()
        mismatch = (mask!=reference_mask).sum(-1)
        eligible = ~measured(step,'dropped')
        accepted = (angle<=5)&(position<=.005)&(joints<=.08)&(mismatch==0)&~dropped&eligible
        metrics = torch.stack((angle,position,joints,mismatch,
            (state[:,7:10]-truth[:,7:10]).norm(dim=-1),
            (state[:,10:13]-truth[:,10:13]).norm(dim=-1),
            (env.hand.data.joint_vel[:,env.ids]-measured(step,'joint_vel')).square().mean(-1).sqrt(),
            (force-measured(step,'contact_force')).norm(dim=-1).mean(-1),switch,eligible,accepted,dropped),dim=-1).cpu().tolist()
        keys = ('orientation_deg','position_m','joint_rms_rad','finger_mismatches','linear_velocity_error',
                'angular_velocity_error','joint_velocity_rms','mean_link_force_error','contact_switch',
                'reference_survived','accepted','drop')
        output.extend(dict(job=job,row=row,start_tick=start,replay_ticks=step,**dict(zip(keys,m)))
                      for (job,row,start,_,_),m in zip(windows,metrics))
    (args.output/'factorial.json').write_text(json.dumps(dict(seed=args.seed,used=args.used,
          lane_reset=args.lane_reset,windows=len(windows),rows=output),indent=2,allow_nan=False))
    print(f'Completed {len(windows)} paired replay windows',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seed',type=int,default=35711)
    p.add_argument('--used',action='store_true')
    p.add_argument('--lane-reset',action='store_true')
    a=p.parse_args()
    if 'SLURM_ARRAY_TASK_ID' in os.environ:
        cell=int(os.environ['SLURM_ARRAY_TASK_ID'])
        a.used=bool(cell&2)
        a.lane_reset=bool(cell&1)
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'config.json').write_text(json.dumps(vars(a),default=str,indent=2))
    print(vars(a),flush=True)
    app=start_sim()
    try:
        run(a)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)

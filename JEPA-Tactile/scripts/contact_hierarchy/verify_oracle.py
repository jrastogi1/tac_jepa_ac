"""Verify uninterrupted second legs and snapshot edges from the training oracle."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from common import ROOT, contacts, load_banks

sys.path.insert(0, str(ROOT/'scripts'))
from train_mpc_scaffold import start_sim


def run(args):
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.tactile_ppo import quaternion_error

    physics = json.loads((ROOT/'configs/reorientation-v1.json').read_text())
    physics.update(action_scale=.48, joint_residual_scale=.70)
    env = ReorientationEnv(8, config=physics, track_contact_points=True)
    _, splits = load_banks(env.device)
    lanes = torch.arange(env.n, device=env.device)
    state_keys = env.snapshot().keys()
    edges = []
    second_legs = []
    reset_candidates = []
    for source in args.trajectories:
        oracle = torch.load(source, map_location='cpu', weights_only=True)
        initial, timeline = oracle['handoffs'], oracle['trace']
        target = oracle['goal'].to(env.device)
        origin = initial['origin'].to(env.device)
        assert set(initial['grasp'].tolist()) <= set(splits['train'])

        def replay(start, commands, expected, handoff=False):
            snapshot = {k:start[k].to(env.device) for k in state_keys}
            if handoff:
                snapshot['base'] = snapshot['targets'].clone()
            if handoff and args.match_oracle_reset:
                env.restore_lanes(snapshot, lanes, lanes)
            else:
                env.restore(snapshot, warmup=0)
            env.history.copy_(snapshot['history'])
            dropped = torch.zeros(env.n, dtype=torch.bool, device=env.device)
            switch = torch.zeros_like(dropped)
            previous_mask = None
            first = torch.zeros_like(lanes)
            dwell = torch.zeros_like(lanes)
            for step, action in enumerate(commands, 1):
                env.step(action.to(env.device))
                state = env.object_state()
                dropped |= (state[:,:3] - origin).norm(dim=-1) >= .10
                mask, _, _ = contacts(env)
                if previous_mask is not None:
                    switch |= (mask != previous_mask).any(-1)
                previous_mask = mask
                if step % 2 == 0:
                    dwell = torch.where((quaternion_error(state[:,3:7], target)<=5)&~dropped, dwell+1, 0)
                    first = torch.where((first==0)&(dwell>=3), step, first)
            replayed = env.snapshot()
            truth = expected['object_state'].to(env.device)
            angle = quaternion_error(replayed['object_state'][:,3:7], truth[:,3:7])
            position = (replayed['object_state'][:,:3] - truth[:,:3]).norm(dim=-1)
            joints = (replayed['joint_pos'] - expected['joint_pos'].to(env.device)).square().mean(-1).sqrt()
            mismatch = (mask != expected['contact_mask'].to(env.device)).sum(-1)
            accepted = (angle<=5)&(position<=.005)&(joints<=.08)&(mismatch==0)&~dropped
            error = quaternion_error(replayed['object_state'][:,3:7], target)
            return accepted, angle, position, joints, mismatch, dropped, first, error, switch

        with torch.no_grad():
            result = replay(initial, [step['action'] for step in timeline], timeline[-1], handoff=True)
            for lane in range(env.n):
                _, _, _, _, _, dropped, first, error, _ = result
                second_legs.append(dict(source=str(source), row=int(oracle['rows'][lane]),
                                        direction=int(initial['sign'][lane]), first_reach=int(first[lane]),
                                        error=float(error[lane]), dropped=bool(dropped[lane]),
                                        terminal=bool((error[lane]<=5)&~dropped[lane])))
            for start in range(1, len(timeline)-9, 10):
                end = start+10
                window = timeline[start-1:end]
                result = replay(window[0], [step['action'] for step in window[1:]], window[-1])
                truth_switch = torch.stack([step['contact_mask'] for step in window]).diff(dim=0).any(dim=(0,2))
                for lane in range(env.n):
                    if any(bool(step['dropped'][lane]) for step in (window[0], window[-1])):
                        continue
                    accepted, angle, position, joints, mismatch, dropped, _, _, switch = result
                    edges.append(dict(source=str(source), row=int(oracle['rows'][lane]),
                                      direction=int(initial['sign'][lane]), start_tick=start,
                                      contact_change=bool(truth_switch[lane]), accepted=bool(accepted[lane]),
                                      replay_contact_change=bool(switch[lane]), orientation_error=float(angle[lane]),
                                      position_error=float(position[lane]), joint_rms=float(joints[lane]),
                                      finger_mask_mismatch=int(mismatch[lane]), drop=bool(dropped[lane])))
                    if accepted[lane]:
                        start_error = quaternion_error(window[0]['object_state'][lane,3:7], oracle['goal'][lane])
                        reset_candidates.append(dict(
                            snapshot={k:window[0][k][lane].clone() for k in state_keys},
                            measured_contact={k:window[0][k][lane].clone()
                                              for k in ('contact_mask','contact_force','contact_points')},
                            goal=oracle['goal'][lane].clone(), previous_action=window[0]['action'][lane].clone(),
                            grasp=int(initial['grasp'][lane]), row=int(oracle['rows'][lane]),
                            contact_change=bool(truth_switch[lane]), near_goal=float(start_error)<=20,
                            origin=initial['origin'][lane].clone(), direction=int(initial['sign'][lane]),
                            source=str(source), start_tick=start))
        print(f'{source}: verified {len(edges)} cumulative candidates', flush=True)
    report = dict(split='train', match_oracle_reset=args.match_oracle_reset,
                  uninterrupted_replays=second_legs, edges=edges,
                  edge_candidates=len(edges), accepted=sum(item['accepted'] for item in edges))
    (args.output/'verification.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    torch.save(reset_candidates, args.output/'reset-candidates.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--match-oracle-reset', action='store_true')
    parser.add_argument('trajectories', nargs='+', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    app = start_sim()
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)

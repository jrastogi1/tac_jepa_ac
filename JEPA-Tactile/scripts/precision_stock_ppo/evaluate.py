"""Evaluate a precision checkpoint on explicit native, fixed, dense or SO(3) goals."""
import argparse
import json
import math
from pathlib import Path
import time

from runtime import configs, launch, vector_env

STOCK_ANGLES = sorted({0,180,*(s*a for s in (-1,1) for a in (15,30,60,90,120,135,150,160,170,175))})


def main(args):
    import numpy as np
    import torch
    from rsl_rl.runners import OnPolicyRunner

    started = time.monotonic()
    native = args.protocol == 'native'
    ticks = args.max_ticks or (300 if native else 298)
    degrees = args.angles or (list(range(-175,181,5)) if args.protocol=='dense' else STOCK_ANGLES)
    random_axes = args.protocol=='so3'
    n = args.repeats*(3 if random_axes else len(degrees))
    cfg, agent = configs(n,args.seed)
    cfg.episode_length_s = max(300,ticks)/30
    vec = vector_env(cfg,agent)
    env = vec.unwrapped
    env.tolerance = .2 if native else math.radians(args.threshold)
    env.required = 1 if native else 30
    env.excursion_limit = .1 if args.drop_criterion=='project' else None
    rng = np.random.default_rng(args.seed)
    axis = np.tile([0.,1.,0.],(n,1))
    requested = np.repeat(degrees,args.repeats)
    labels = ['world Y']*n
    if random_axes:
        axis = rng.normal(size=(n,3))
        axis /= np.linalg.norm(axis,axis=1,keepdims=True)
        q = rng.normal(size=(args.repeats,4))
        q /= np.linalg.norm(q,axis=1,keepdims=True)
        requested = np.concatenate((rng.uniform(0,180,args.repeats), np.full(args.repeats,180.),
                                    np.degrees(2*np.arccos(np.abs(q[:,0])))))
        labels = np.repeat(['arbitrary axis','exact 180 random axis','Haar SO(3)'],args.repeats).tolist()
    axes = torch.as_tensor(axis,device=env.device,dtype=torch.float32)
    radians = torch.as_tensor(np.deg2rad(requested),device=env.device,dtype=torch.float32)
    env.evaluation = (None,None) if native else (axes,radians)
    runner = OnPolicyRunner(vec,agent.to_dict(),log_dir=None,device=env.device)
    state = runner.load(str(args.checkpoint),load_optimizer=False)
    actor = runner.get_inference_policy(device=env.device)
    env.reset(seed=args.seed)
    obs = vec.get_observations()
    initial = env.object_rot.clone()
    target = env.goal_rot.clone()
    active = torch.ones(n,device=env.device,dtype=torch.bool)
    frames = []
    executed = []
    action = None

    def capture(error, award, saturation, tracking):
        target_pos, lo, hi = env.cur_targets, env.hand_dof_lower_limits, env.hand_dof_upper_limits
        normalized = (2*(target_pos-lo)/(hi-lo)-1).clamp(-1,1)
        frames.append(torch.stack((error,env.object_angvel.norm(dim=-1),
            (env.object_pos-env.start_pos).norm(dim=-1),saturation,tracking,award,
            env.reset_terminated,active),dim=1))
        if not native:
            applied = env.hand.data.joint_pos_target[:,env.actuated_dof_indices]
            executed.append(torch.stack((action, normalized,target_pos,applied,env.hand_dof_pos,
                                         env.hand_dof_vel,target_pos-env.hand_dof_pos),dim=1))

    env.capture = capture
    with torch.inference_mode():
        for _ in range(ticks):
            action = actor(obs)
            obs, _, ended, _ = vec.step(action)
            active &= ~ended.bool()
            if not native:
                torch.testing.assert_close(env.goal_rot[active],target[active])
    data = torch.stack(frames).cpu().numpy().astype(float)
    initial, target = initial.cpu().tolist(), target.cpu().tolist()
    if executed:
        actions = torch.stack(executed).cpu().numpy()
        np.testing.assert_allclose(actions[:,:,1],np.clip(actions[:,:,0],-1,1),atol=2e-6)
        np.testing.assert_allclose(actions[:,:,2],actions[:,:,3],atol=2e-6)
    rows = []
    for i, trace in enumerate(data.transpose(1,0,2)):
        trace = trace[trace[:,7].astype(bool)]
        error, speed, disp, sat, tracking, awards, falls, _ = trace.T
        error = np.rad2deg(error)
        drop = np.flatnonzero(falls)
        successes = (np.flatnonzero(awards)+1).tolist()
        ok = (error<=args.threshold+1e-5)&~falls.astype(bool)
        hits = np.flatnonzero(ok)
        consecutive = longest = 0
        for hit in ok:
            consecutive = consecutive+1 if hit else 0
            longest = max(longest, consecutive)
        rows.append(dict(initial_orientation=initial[i],goal_orientation=target[i],
            requested_angle=None if native else float(requested[i]), axis=None if native else axis[i].tolist(),
            category='native' if native else labels[i],final_error=float(error[-1]),minimum_error=float(error.min()),
            first_reach_tick=int(hits[0]+1) if len(hits) else None, strict=longest>=3,
            terminal=bool(len(trace)==ticks and ok[-1]),longest_dwell=longest,
            fraction_in_tolerance=float(ok.mean()),speed_first_reach=float(speed[hits[0]]) if len(hits) else None,
            speed_deadline=float(speed[-1]) if len(trace)==ticks else None,
            max_displacement=float(disp.max()), drop=bool(len(drop)),drop_tick=int(drop[0]+1) if len(drop) else None,
            joint_saturation=float(sat.mean()),tracking_error=float(tracking.mean()),verified_goals=len(successes),
            acquisition_ticks=successes,inter_goal_ticks=np.diff([0,*successes]).tolist()))
    def rate(rows,key):
        return float(np.mean([r[key] for r in rows])) if rows else None

    def summarize(group):
        reached = [r for r in group if r['strict']]
        acquisition = [r['first_reach_tick'] for r in group if r['first_reach_tick'] is not None]
        return dict(n=len(group),strict=rate(group,'strict'),terminal=rate(group,'terminal'),
                    stabilization=rate(reached,'terminal'),minimum_error=rate(group,'minimum_error'),
                    median_final_error=float(np.median([r['final_error'] for r in group])),
                    median_acquisition_tick=float(np.median(acquisition)) if acquisition else None,
                    longest_dwell=rate(group,'longest_dwell'),time_in_tolerance=rate(group,'fraction_in_tolerance'),
                    drop=rate(group,'drop'),native_goals=rate(group,'verified_goals'),
                    median_goals=float(np.median([r['verified_goals'] for r in group])),
                    max_goals=max(r['verified_goals'] for r in group))

    by_angle = {} if native or random_axes else {a:summarize([r for r in rows if r['requested_angle']==a])
                                                 for a in dict.fromkeys(requested.tolist())}
    exact = [r for r in rows if abs(r['requested_angle'] or 0)==180]
    large = [r for r in rows if abs(r['requested_angle'] or 0)>=150]
    horizons = {}
    if not native:
        for tick in sorted({t for t in (50,160,298,ticks) if t<=ticks}):
            sample = data[:tick]
            eligible = sample[:,:,7].astype(bool) & ~sample[:,:,6].astype(bool)
            within = (sample[:,:,0]<=math.radians(args.threshold)) & eligible
            strict = (within[2:] & within[1:-1] & within[:-2]).any(0)
            terminal = within[-1]
            drops = (sample[:,:,6].astype(bool)&sample[:,:,7].astype(bool)).any(0)
            horizons[tick] = dict(n=n,strict=int(strict.sum()),terminal=int(terminal.sum()),drops=int(drops.sum()))
            if not random_axes:
                horizons[tick]['by_angle'] = {
                    a:dict(n=int((requested==a).sum()),strict=int(strict[requested==a].sum()),
                           terminal=int(terminal[requested==a].sum()),drops=int(drops[requested==a].sum()))
                    for a in map(int,dict.fromkeys(requested.tolist()))}
    report = dict(horizons=horizons,checkpoint=str(args.checkpoint),protocol=args.protocol,seed=args.seed,
        completed=state['completed'],decisions=state['decisions'],ticks=ticks,
        clock_normalization_ticks=env.max_episode_length, threshold=args.threshold,drop_criterion=args.drop_criterion,
        aggregate=summarize(rows),per_angle=by_angle,worst_angle=min((r['terminal'] for r in by_angle.values()),default=None),
        exact_180=summarize(exact) if exact else None,large=summarize(large) if large else None,
        contact_signals='Stock actor configuration does not enable fingertip force sensors',
        episodes=rows,elapsed_seconds=time.monotonic()-started)
    args.output.mkdir(parents=True,exist_ok=False)
    if executed:
        np.savez_compressed(args.output/'joint-traces.npz', values=actions,
            fields=['raw_action','clipped_normalized','command','actuator_target','position','velocity','tracking_error'],
            active=data[:,:,7].astype(bool))
    pending = args.output/'evaluation.tmp'
    pending.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    pending.replace(args.output/'evaluation.json')
    print(json.dumps(report['aggregate']),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--protocol',choices=['native','fixed','dense','so3'],default='fixed')
    parser.add_argument('--repeats',type=int,default=16)
    parser.add_argument('--seed',type=int,default=2502)
    parser.add_argument('--max-ticks',type=int)
    parser.add_argument('--angles',type=int,nargs='+')
    parser.add_argument('--threshold',type=float,default=5.)
    parser.add_argument('--drop-criterion',choices=['stock','project'],default='stock')
    launch(main,parser.parse_args())

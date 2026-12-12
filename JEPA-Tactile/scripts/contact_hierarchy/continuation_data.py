"""Collect privileged imitation data from negative-route physical MPC."""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback

from common import ROOT, contacts, load_banks, signed_increment

sys.path.insert(0, str(ROOT / 'scripts'))
from train_mpc_scaffold import planner_worker, start_sim


def run(args, physics, pipe):
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.rotation_skill import observe, target_quaternion
    from jepa_tactile.reorientation.tactile_ppo import quaternion_error

    torch.set_num_threads(2)
    env = ReorientationEnv(8, config=physics, track_contact_points=True)
    device = env.device
    _, splits = load_banks(device)
    handoffs = torch.load(args.handoffs, map_location=device, weights_only=True)
    assert set(handoffs['grasp'].tolist()) <= set(splits['train'])
    generator = torch.Generator().manual_seed(args.seed)
    def representative_rows():
        candidates = (handoffs['sign'] == -1).nonzero().flatten()
        order = torch.randperm(len(candidates), generator=generator).tolist()
        selected = {}
        for index in candidates[order].tolist():
            if handoffs['first_ticks'][index] <= 600-args.ticks:
                selected.setdefault(int(handoffs['grasp'][index]), index)
        rows = list(selected.values())[8*args.fold:8*(args.fold+1)]
        if len(rows) != 8:
            raise ValueError('Not enough distinct negative-route grasps at this pilot horizon')
        return torch.tensor(rows, device=device)

    ids = representative_rows()
    lanes = torch.arange(env.n, device=device)
    sign = handoffs['sign'][ids]
    origin = handoffs['origin'][ids]
    goal = target_quaternion(handoffs['initial_quat'][ids], sign * args.degrees)
    env.restore_lanes(handoffs, ids, lanes)
    env.history.copy_(handoffs['history'][ids])
    env.base.copy_(env.targets)
    state = env.object_state()
    tips = [env.hand.body_names.index(f'{name}_link_3') for name in ('index','middle','ring','thumb')]
    decisions = []
    planned_action = torch.zeros(env.n, env.action_dim, device=device)
    warm_plan = torch.zeros(env.n, 10, env.action_dim, device=device)
    dropped = torch.zeros_like(lanes, dtype=torch.bool)
    dwell = torch.zeros_like(lanes)
    first = torch.zeros_like(lanes)
    min_error = quaternion_error(state[:, 3:7], goal)
    travel = torch.zeros_like(min_error)
    traces = []
    axis = state.new_tensor((0., 1., 0.))
    with torch.no_grad():
        for tick in range(0, args.ticks, 2):
            active = (~dropped).nonzero().flatten()
            if not len(active):
                break
            snapshot = {key: val[active].cpu().numpy() for key, val in env.snapshot().items()}
            horizon = min(10 if tick < 12 else 5, (args.ticks - tick) // 2)
            pipe.send((snapshot, goal[active].cpu().numpy(), origin[active].cpu().numpy(),
                       planned_action[active].cpu().numpy(), planned_action[active].cpu().numpy(),
                       warm_plan[active].cpu().numpy(), [2] * horizon, args.ticks - tick))
            plan = pipe.recv()
            if isinstance(plan, str):
                raise RuntimeError(plan)
            plan = torch.as_tensor(plan, device=device)
            observation = observe(env,tips,planned_action,state,goal)
            planned_action[active] = plan[:, 0]
            decisions.append(dict(tick=tick, observation=observation.cpu(),
                                  action=planned_action.cpu().clone(), active=active.cpu()))
            warm_plan[active] = torch.cat((plan[:, 1:], plan[:, -1:].expand(-1, 11-plan.shape[1], -1)), dim=1)
            for offset in (1, 2):
                previous_orientation = state[:, 3:7]
                env.step(planned_action)
                state = env.object_state()
                dropped |= (state[:, :3] - origin).norm(dim=-1) >= .10
                signed, drift = signed_increment(previous_orientation, state[:, 3:7], axis)
                travel += torch.where(dropped, 0., signed)
                error = quaternion_error(state[:, 3:7], goal)
                min_error = torch.where(dropped, min_error, torch.minimum(min_error, error))
                mask, force, points = contacts(env)
                traces.append(dict(tick=tick+offset, **{k:v.cpu() for k,v in env.snapshot().items()},
                                   contact_mask=mask.cpu(), contact_force=force.cpu(), contact_points=points.cpu(),
                                   action=planned_action.cpu().clone(), error=error.cpu(), dropped=dropped.cpu(),
                                   signed_y_degrees=travel.rad2deg().cpu(), off_axis_increment=drift.cpu()))
            dwell = torch.where((error<=5) & ~dropped, dwell+1, 0)
            first = torch.where((first==0) & (dwell>=3), tick+2, first)
            if tick % 20 == 0:
                print(f'tick={tick+2} active={len(active)} reached={int((first>0).sum())}', flush=True)
    torch.save(dict(rows=ids.cpu(), handoffs={k:v[ids].cpu() for k,v in handoffs.items()},
                    goal=goal.cpu(), trace=traces, decisions=decisions), args.output/'trajectories.pt')
    checkpoints = {}
    for tick in (50, 160, args.ticks):
        item = traces[min(tick, len(traces))-1]
        checkpoints[str(tick)] = [
            dict(row=int(ids[i]), grasp=int(handoffs['grasp'][ids[i]]), first_leg_ticks=int(handoffs['first_ticks'][ids[i]]), direction=int(sign[i]), dropped=bool(item['dropped'][i]),
                 signed_y_degrees=float(item['signed_y_degrees'][i]), error=float(item['error'][i]),
                 reached=0 < int(first[i]) <= tick, terminal=bool((item['error'][i]<=5)&~item['dropped'][i]))
            for i in range(env.n)
        ]
    report = dict(split='train', seed=args.seed, fold=args.fold, degrees=args.degrees,
                  population=args.population, iterations=args.iterations,
                  physical_control_ticks=args.ticks, measured_additional_ticks=len(traces), checkpoints=checkpoints,
                  minimum_errors=min_error.tolist())
    (args.output/'oracle.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--handoffs', type=Path, required=True)
    parser.add_argument('--population', type=int, required=True)
    parser.add_argument('--iterations', type=int, required=True)
    parser.add_argument('--ticks', type=int, default=160)
    parser.add_argument('--seed', type=int, default=4517)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--degrees', type=int, default=180, choices=(105,120,135,150,160,170,175,180))
    args = parser.parse_args()
    angle_grid = (105,120,135,150,160,170,175,180)
    if 'SLURM_ARRAY_TASK_ID' in os.environ:
        task = int(os.environ['SLURM_ARRAY_TASK_ID'])
        args.degrees = angle_grid[task % len(angle_grid)]
        args.fold = task // len(angle_grid)
    assert args.ticks >= 160 and args.ticks % 2 == 0
    (args.output.parent).mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'config.json').write_text(json.dumps(vars(args),default=str,indent=2))
    print(vars(args),flush=True)
    physics = json.loads((ROOT/'configs/reorientation-v1.json').read_text())
    physics.update(action_scale=.48, joint_residual_scale=.70)
    context = mp.get_context('spawn')
    pipe, other = context.Pipe()
    process = context.Process(target=planner_worker, args=(other, physics, 8, args.population, args.seed,
                              args.iterations, True, True, 8, True, True, True, True))
    try:
        process.start()
        other.close()
        if pipe.recv() != 'ready':
            raise RuntimeError('Physical MPC did not initialize')
        app = start_sim()
        run(args, physics, pipe)
        pipe.send(None)
        process.join(10)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        if process.is_alive():
            process.terminate()
        os._exit(1)
    if process.is_alive():
        process.terminate()
    sys.stdout.flush()
    os._exit(0)

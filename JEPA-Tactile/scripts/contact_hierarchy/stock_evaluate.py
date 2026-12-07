"""Evaluate a stock Allegro checkpoint on fixed large-angle goals in stock physics."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from common import ROOT

TASK = 'Isaac-Repose-Cube-Allegro-Direct-v0'
ANGLES = tuple(sorted({0, 180, *(sign * angle for sign in (-1, 1)
                                for angle in (15, 30, 60, 90, 120, 135, 150, 160, 170, 175))}))


def run(args):
    import gymnasium as gym
    from tensordict import TensorDict
    import torch
    import isaaclab_tasks  # Registers the upstream Gym task.
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from jepa_tactile.reorientation.rotation_skill import target_quaternion
    from jepa_tactile.reorientation.tactile_ppo import quaternion_error

    torch.set_num_threads(2)
    models = {int(p.stem.removeprefix('model_')):p
              for p in args.run.glob('logs/rsl_rl/allegro_hand/*/model_*.pt')}
    provenance = json.loads((args.run/'provenance.json').read_text())
    expected = provenance['iterations_override'] or 10_000
    if args.checkpoint_index is not None:
        index = args.checkpoint_index
    elif args.milestone is None:
        index = expected-1
    elif args.milestone-1 in models:
        index = args.milestone-1
    else:
        index = args.milestone
    if index not in models:
        raise RuntimeError(f'Expected stock checkpoint model_{index}.pt')
    checkpoint = models[index]
    cfg = parse_env_cfg(TASK, device='cuda:0', num_envs=len(ANGLES)*args.repeats)
    cfg.seed = args.seed
    agent = load_cfg_from_registry(TASK, 'rsl_rl_cfg_entry_point')
    vec = RslRlVecEnvWrapper(gym.make(TASK, cfg=cfg), clip_actions=agent.clip_actions)
    env = vec.unwrapped
    runner = OnPolicyRunner(vec, agent.to_dict(), log_dir=None, device=env.device)
    runner.load(str(checkpoint), load_optimizer=False)
    actor = runner.get_inference_policy(device=env.device)
    env.reset(seed=args.seed)
    env._compute_intermediate_values()
    if args.native:
        native(env, vec, actor, cfg, args, checkpoint)
        return
    targets = torch.tensor(ANGLES, device=env.device).repeat_interleave(args.repeats)
    q = target_quaternion(env.object_rot.clone(), targets)
    if env.max_episode_length <= 2:
        raise RuntimeError('Unexpected stock episode duration')
    last_tick = env.max_episode_length - 2
    dofs = 2 * env.num_hand_dofs
    goal_column = dofs + 16
    torch.testing.assert_close(env._get_observations()['policy'][:, goal_column:goal_column+4], env.goal_rot)
    example = q.new_tensor([[.5, .5, .5, .5]])
    known = target_quaternion(example, q.new_tensor([180.]))
    torch.testing.assert_close(known, q.new_tensor([[-.5, .5, .5, -.5]]))
    torch.testing.assert_close(target_quaternion(example, q.new_tensor([0.])), example)
    torch.testing.assert_close(quaternion_error(example, -example), q.new_zeros(1))
    if args.audit:
        ids = torch.arange(3, device=env.device)
        original = env.object.data.root_state_w[ids].clone()
        imposed = original.clone()
        imposed[:, 3:7] = example
        env.object.write_root_pose_to_sim(imposed[:, :7], ids)
        env._compute_intermediate_values()
        torch.testing.assert_close(env.object_rot[ids], example.expand(3,-1))
        env.goal_rot[ids] = torch.cat((example, example, known))
        obs = env._get_observations()['policy']
        torch.testing.assert_close(obs[ids,goal_column:goal_column+4], env.goal_rot[ids])
        error = quaternion_error(env.object_rot[ids], env.goal_rot[ids])
        torch.testing.assert_close(error, q.new_tensor([0.,0.,180.]))
        (args.output/'audit.json').write_text(json.dumps({
            'expected_errors_deg':[0.,0.,180.], 'observed_errors_deg':error.tolist(),
            'cases':['zero relative goal','goal equals imposed orientation','world Y 180° from imposed orientation'],
            'goal_observation_column':goal_column, 'checkpoint':str(checkpoint)},indent=2))
        print('Stock evaluator physical audit passed',flush=True)
        return
    snapshots = {}
    reached = torch.zeros_like(targets, dtype=torch.bool)
    done_before = torch.zeros_like(reached)
    initial = env.object_rot.clone()
    closest = quaternion_error(initial, q)
    strict = torch.zeros_like(targets)
    dwell = torch.zeros_like(targets)
    within = torch.zeros_like(targets)
    native_reach = torch.zeros_like(reached)
    max_rotation = torch.zeros_like(closest)
    saturations = torch.zeros_like(closest)
    with torch.inference_mode():
        for tick in range(1, last_tick+1):
            env.goal_rot.copy_(q)
            obs = TensorDict(env._get_observations(), batch_size=[env.num_envs])
            _, _, ended, _ = vec.step(actor(obs))
            done_before |= ended.bool()
            error = quaternion_error(env.object_rot, q)
            aligned = (error<=5)&~done_before
            reached |= aligned
            within += aligned
            native_reach |= (error<=cfg.success_tolerance*180/torch.pi)&~done_before
            dwell = torch.where(aligned,dwell+1,0)
            strict = torch.where((strict==0)&(dwell>=3),tick,strict)
            max_rotation = torch.where(~done_before,torch.maximum(max_rotation,
                                       quaternion_error(env.object_rot,initial)),max_rotation)
            act_ids = env.actuated_dof_indices
            commanded = env.cur_targets[:,act_ids]
            saturated = ((commanded-env.hand_dof_lower_limits[:,act_ids]<.03)|
                         (env.hand_dof_upper_limits[:,act_ids]-commanded<.03))
            saturations += saturated.float().mean(-1)*(~done_before)
            closest = torch.where(~done_before, torch.minimum(closest, error), closest)
            if tick in (50, 160, last_tick):
                snapshots[str(tick)] = {
                    str(angle):dict(
                        samples=args.repeats, native_termination=int((done_before & (targets==angle)).sum()),
                        reached=int((reached & (targets==angle)).sum()),
                        terminal=int(((error<=5)&~done_before&(targets==angle)).sum()),
                        strict_reached=int(((strict>0)&(targets==angle)).sum()),
                        native_tolerance_reached=int((native_reach&(targets==angle)).sum()),
                        minimum_error=closest[targets==angle].tolist(),
                        strict_reach_ticks=strict[targets==angle].tolist(),
                        ticks_in_tolerance=within[targets==angle].tolist(),
                        maximum_rotation_degrees=max_rotation[targets==angle].tolist(),
                        angular_velocity_rad_s=env.object_angvel.norm(dim=-1)[(targets==angle)&~done_before].tolist(),
                        joint_target_saturation_fraction=(saturations[targets==angle]/tick).tolist())
                    for angle in ANGLES
                }
    report = dict(task=TASK, checkpoint=str(checkpoint), seed=args.seed, training_updates=index+1,
                  training_decisions=(index+1)*(provenance["envs_override"] or 8192)*16,
                  step_dt=env.step_dt, native_fall_distance=cfg.fall_dist, tolerance_degrees=5,
                  fixed_target=True, per_angle=snapshots)
    (args.output/'evaluation.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print(f'Evaluated {env.num_envs} stock episodes through {last_tick} ticks', flush=True)


def native(env, vec, actor, cfg, args, checkpoint):
    import torch
    from jepa_tactile.reorientation.tactile_ppo import quaternion_error

    running = torch.ones(env.num_envs,dtype=torch.bool,device=env.device)
    returns = torch.zeros(env.num_envs,device=env.device)
    drops = torch.zeros_like(running)
    successes = [[] for _ in range(env.num_envs)]
    errors = []
    latest = {}
    original_dones = env._get_dones

    def record_before_reset():
        fall, timeout = original_dones()
        latest.update(error=quaternion_error(env.object_rot,env.goal_rot),fall=fall,timeout=timeout)
        return fall,timeout

    env._get_dones = record_before_reset
    obs = vec.get_observations()
    with torch.inference_mode():
        for tick in range(1,env.max_episode_length+1):
            obs, reward, ended, _ = vec.step(actor(obs))
            returns += reward*running
            drops |= latest['fall']&running
            active_error = latest['error']
            errors.extend(active_error[running].tolist())
            # Match the stock quaternion-distance expression 2 asin(||q_xyz||).
            native_tolerance = cfg.success_tolerance * 180 / torch.pi
            for lane in ((active_error<=native_tolerance)&running).nonzero().flatten().tolist():
                successes[lane].append(tick)
            running &= ~ended.bool()
            if not running.any():
                break
    report = dict(checkpoint=str(checkpoint),native_tolerance_rad=cfg.success_tolerance,
                  seed=args.seed, episodes=env.num_envs, consecutive_successes=float(env.consecutive_successes.mean()),
                  per_episode=[dict(return_sum=float(returns[i]), drop=bool(drops[i]),
                                    goal_ticks=ticks, intervals=[b-a for a,b in zip(ticks,ticks[1:])])
                               for i,ticks in enumerate(successes)], orientation_errors_deg=errors)
    (args.output/'native.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(f'Native stock evaluation finished for {env.num_envs} episodes',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=16)
    parser.add_argument('--seed', type=int, default=2502)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--native', action='store_true')
    parser.add_argument('--milestone', type=int)
    parser.add_argument('--checkpoint-sweep', action='store_true')
    parser.add_argument('--checkpoint-index', type=int)
    parser.add_argument('--saved-checkpoint-indices', type=int, nargs='+')
    args = parser.parse_args()
    if args.saved_checkpoint_indices:
        task = int(os.environ['SLURM_ARRAY_TASK_ID'])
        args.checkpoint_index = args.saved_checkpoint_indices[task//2]
        args.native = bool(task%2)
    elif args.checkpoint_sweep:
        task = int(os.environ['SLURM_ARRAY_TASK_ID'])
        args.milestone = (250,500,1000,2500,5000,7500,10000)[task//2]
        args.native = bool(task%2)
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT/'.cache/contact-hierarchy/stock-deps'))
    sys.path.insert(0, str(ROOT/'external/IsaacLab/source/isaaclab_rl'))
    os.environ['GIT_PYTHON_GIT_EXECUTABLE'] = str(ROOT/'.cache/contact-hierarchy/bin/git')
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, fast_shutdown=True).app
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)

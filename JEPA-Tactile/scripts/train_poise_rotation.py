"""Train or evaluate a POISE-style Allegro policy on the world-Y rotation benchmark."""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--num-envs', type=int, default=192)
    p.add_argument('--iterations', type=int, default=180)
    p.add_argument('--rollout', type=int, default=24)
    p.add_argument('--epochs', type=int, default=4)
    p.add_argument('--minibatch', type=int, default=1024)
    p.add_argument('--eval-interval', type=int, default=30)
    p.add_argument('--episode-decisions', type=int, default=80)
    p.add_argument('--dwell', type=int, default=5)
    p.add_argument('--exploration-std', type=float, default=.202)
    p.add_argument('--pilot-angles', action='store_true')
    p.add_argument('--joint-step', type=float, default=.12)
    p.add_argument('--grasp-weight', type=float, default=.15)
    p.add_argument('--start-frontier', type=int, default=10)
    p.add_argument('--repeats', type=int, default=1)
    p.add_argument('--seed', type=int, default=601)
    p.add_argument('--uniform-goals', action='store_true')
    p.add_argument('--demo-manifest', type=Path, help='Successful, training-only MPC rollouts for an optional warm start')
    p.add_argument('--demo-updates', type=int, default=0)
    p.add_argument('--demo-anchor', type=float, default=0.)
    p.add_argument('--terminal-bonus', type=float, default=0.,
                   help='Extra training reward when a fixed goal is aligned at the deadline')
    p.add_argument('--short-episode-fraction', type=float, default=0.,
                   help='Fraction of fixed-goal training episodes with the original 50-tick limit')
    p.add_argument('--single-goal-fraction', type=float, default=0.)
    p.add_argument('--grasp-cache', type=Path, help='Physically validated training-only grasp extensions')
    p.add_argument('--actor-init', type=Path, help='Initialize actor weights with a fresh optimizer and curriculum')
    p.add_argument('--actor-lr', type=float, default=3e-4)
    p.add_argument('--critic-lr', type=float, default=3e-4)
    p.add_argument('--target-kl', type=float, default=0.)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--dense', action='store_true')
    p.add_argument('--test', action='store_true')
    a = p.parse_args()
    if (a.demo_updates or a.demo_anchor) and not a.demo_manifest:
        p.error('Demonstration fitting requires a training manifest')
    if not 0 <= a.single_goal_fraction <= 1 or not 0 <= a.short_episode_fraction <= 1 or min(
        a.demo_updates,a.demo_anchor,a.terminal_bonus) < 0:
        p.error('Invalid single-goal fraction or demonstration budget')
    if (a.checkpoint and a.actor_init) or min(a.actor_lr,a.critic_lr) <= 0 or a.target_kl < 0:
        p.error('Use one initializer or resume checkpoint and valid optimizer settings')
    if a.eval_only and not a.checkpoint:
        p.error('Evaluation requires a checkpoint')
    if a.test and not a.eval_only:
        p.error('Held-out evaluation requires a frozen checkpoint')
    if a.episode_decisions < 25 or not 5 <= a.start_frontier <= 180 or a.joint_step <= 0 or not .03 <= a.exploration_std <= 1:
        p.error('Require at least 25 decisions, a frontier in [5, 180], positive joint steps, and exploration std in [.03, 1]')
    if min(a.num_envs, a.iterations, a.rollout, a.epochs, a.minibatch, a.eval_interval, a.repeats, a.dwell) < 1:
        p.error('Positive training and evaluation budgets required')
    return a


def run(args):
    import math
    from datetime import timedelta

    import torch
    from torch import distributed
    from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse

    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.poise import (
        Curriculum, Policy, error_degrees, ppo_update, rotation_reward, task_goal, wrench_coverage,
    )
    from jepa_tactile.reorientation.tactile_ppo import relative_rotvec

    rank = int(os.environ.get('RANK','0'))
    workers = int(os.environ.get('WORLD_SIZE','1'))
    primary = rank == 0
    if workers > 1:
        if not args.checkpoint or args.eval_only or args.demo_updates:
            raise ValueError('Distributed execution requires resuming PPO from a shared checkpoint')
        torch.cuda.set_device(0)
        distributed.init_process_group('nccl', timeout=timedelta(minutes=10))
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    device = 'cuda:0'
    rng = torch.Generator(device=device).manual_seed(args.seed + 1)
    out = args.output
    start = time.monotonic()

    def log(name, **values):
        if not primary:
            return
        record = {'seconds': round(time.monotonic()-start, 2), **values}
        line = json.dumps(record, allow_nan=False)
        with (out/f'{name}.jsonl').open('a') as f:
            f.write(line+'\n')
        print(name, line, flush=True)

    env = ReorientationEnv(args.num_envs, track_contact_points=True)
    device = env.device
    n = env.n
    all_lanes = torch.arange(n, device=device)
    bank = torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',
                      map_location=device, weights_only=False)
    extra = torch.load(ROOT/'runs/mpc-scaffold-grasps-8485189/stable-grasps.pt',
                       map_location=device, weights_only=True)
    groups = json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())['grasp_groups']
    splits = {split: set(ids) for split, ids in groups.items()}
    assert not (splits['train'] & splits['validation'] or splits['train'] & splits['test']
                or splits['validation'] & splits['test'])
    train_ids = torch.as_tensor(groups['train'] + list(range(len(bank['base']),
                                len(bank['base'])+len(extra['base']))), device=device)
    bank = {key: torch.cat((v, extra[key])) for key, v in bank.items()}
    cache_ids = None
    if args.grasp_cache and not args.eval_only:
        cache = torch.load(args.grasp_cache, map_location=device, weights_only=True)
        metadata = json.loads((args.grasp_cache.parent/'provenance.json').read_text())
        if metadata['split'] != 'train' or not set(x['grasp'] for x in metadata['rows']).issubset(set(train_ids.tolist())):
            raise ValueError('Extended grasp cache must use training grasps')
        cache_ids = torch.arange(len(bank['base']),len(bank['base'])+len(cache['base']),device=device)
        if len(cache_ids) != len(metadata['rows']) or not len(cache_ids):
            raise ValueError('Grasp cache length does not match its manifest')
        bank = {key: torch.cat((v,cache[key])) for key,v in bank.items()}
    radius = math.sqrt(sum(d*d for d in env.cfg['size'])) / 2
    palm_index = env.hand.body_names.index('palm_link')
    history = torch.zeros((n, 3, 63), device=device)
    goal = torch.zeros((n, 4), device=device)
    origin = torch.zeros((n, 3), device=device)
    steps = torch.zeros(n, dtype=torch.long, device=device)
    streak = torch.zeros_like(steps)
    deadline = torch.full_like(steps,args.episode_decisions)
    first_verified = torch.zeros_like(steps, dtype=torch.bool)
    edge = torch.zeros_like(first_verified)
    single_goal = torch.zeros_like(first_verified)
    assigned_frontier = torch.zeros_like(steps)
    quality_ref = torch.full((n,), .08, device=device)
    quality_sum = torch.zeros_like(quality_ref)
    curriculum = Curriculum(adaptive=not args.uniform_goals, start=args.start_frontier)

    def palm_vector(vector, quat):
        return quat_apply_inverse(quat, vector)

    def measurements(state):
        palm = env.hand.data.body_state_w[:, palm_index, :7]
        quat = palm[:, 3:7]
        pos = state[:, :3] + env.scene.env_origins - palm[:, :3]
        world_axes = matrix_from_quat(state[:, 3:7])[..., :2].transpose(1, 2)
        axes = palm_vector(world_axes.reshape(-1, 3), quat.repeat_interleave(2, dim=0)).reshape(n, 6)
        joint = env.hand.data.joint_pos[:, env.ids]
        speed = env.hand.data.joint_vel[:, env.ids]
        frame = torch.cat((joint, env.targets, 8 * palm_vector(pos, quat), axes,
                           2 * palm_vector(state[:, 7:10], quat), .25 * palm_vector(state[:, 10:13], quat),
                           .1 * speed), dim=-1)
        return frame, quat

    def contacts(state):
        sensor = env.sensor.data
        force = sensor.force_matrix_w[:, 0]
        points = sensor.contact_pos_w[:, 0]
        assert force.shape == points.shape == (n, 16, 3)
        center = state[:, :3] + env.scene.env_origins
        quality = wrench_coverage(force, points, center, radius, env.cfg['friction'])
        lever = torch.nan_to_num(points-center[:, None], nan=0.)
        torque = env.hand.data.applied_torque[:, env.ids]
        privileged = torch.cat((torch.asinh(force).flatten(1), (20*lever).flatten(1),
                                torque, quality[:, None]), dim=-1)
        return quality, privileged, torque

    def observations(state, privileged=None):
        palm = env.hand.data.body_state_w[:, palm_index, 3:7]
        goal_axes = matrix_from_quat(goal)[..., :2].transpose(1, 2)
        target = palm_vector(goal_axes.reshape(-1, 3), palm.repeat_interleave(2, dim=0)).reshape(n, 6)
        error = palm_vector(relative_rotvec(state[:, 3:7], goal), palm)
        obs = torch.cat((history.flatten(1), target, error), dim=-1)
        return obs, privileged if privileged is not None else contacts(state)[1]

    def assign(lanes, state, directions=None):
        if directions is None:
            directions, edge[lanes] = curriculum.sample(len(lanes), device, rng)
            assigned_frontier[lanes] = curriculum.frontier
        goal[lanes] = task_goal(state[lanes], directions)
        streak[lanes] = 0

    @torch.no_grad()
    def reset(lanes, source=None, directions=None, warmup=False):
        if source is None:
            source = train_ids[torch.randint(len(train_ids), (len(lanes),), generator=rng, device=device)]
            if cache_ids is not None:
                alternate = cache_ids[torch.randint(len(cache_ids), (len(lanes),), generator=rng, device=device)]
                source = torch.where(torch.rand(len(lanes),generator=rng,device=device)<.35,alternate,source)
        env.restore_lanes(bank, source, lanes)
        if warmup:
            assert len(lanes) == n
            for _ in range(10):
                env.command(env.targets, track_tactile=False)
        state = env.object_state()
        origin[lanes] = state[lanes, :3]
        frame, _ = measurements(state)
        history[lanes] = frame[lanes, None]
        steps[lanes] = 0
        quality_ref[lanes] = .08
        quality_sum[lanes] = 0
        first_verified[lanes] = False
        if directions is None and args.single_goal_fraction:
            single_goal[lanes] = torch.rand(len(lanes),generator=rng,device=device) < args.single_goal_fraction
        deadline[lanes] = args.episode_decisions
        if directions is None and args.short_episode_fraction:
            short = single_goal[lanes] & (torch.rand(len(lanes),generator=rng,device=device)<args.short_episode_fraction)
            deadline[lanes] = torch.where(short,25,args.episode_decisions)
        assign(lanes, state, directions)
        return state

    @torch.no_grad()
    def step(action, step_scale):
        targets = env.targets + step_scale * action
        drop = torch.zeros(n, dtype=torch.bool, device=device)
        for _ in range(2):
            env.command(targets, track_tactile=False)
            state = env.object_state()
            drop |= (state[:, :3] - origin).norm(dim=-1) >= env.cfg['drop_distance']
        frame, _ = measurements(state)
        history.copy_(torch.cat((history[:, 1:], frame[:, None]), dim=1))
        return state, drop

    # 16 joint positions + 16 targets + position (3) + rotation (6) +
    # linear (3), angular (3), and joint (16) velocities.
    state = reset(all_lanes, warmup=True)
    obs, priv = observations(state)
    assert torch.isfinite(obs).all() and torch.isfinite(priv).all()
    policy = Policy(obs.shape[-1], priv.shape[-1]).to(device)
    with torch.no_grad():
        policy.log_std.fill_(math.log(args.exploration_std))
    if args.actor_init:
        actor = torch.load(args.actor_init, map_location=device, weights_only=True)
        weights = {key[6:]: value for key,value in actor['policy'].items() if key.startswith('actor.')}
        policy.actor.load_state_dict(weights)
        if abs(actor['joint_step'] - args.joint_step) > 1e-8:
            raise ValueError('Actor initialization requires the same incremental action scale')
    optimizer = torch.optim.AdamW([
        {'params': [*policy.actor.parameters(),policy.log_std], 'lr':args.actor_lr},
        {'params': policy.critic.parameters(), 'lr':args.critic_lr},
    ])
    completed = 0
    previous_decisions = 0
    step_scale = args.joint_step
    if args.checkpoint:
        source = torch.load(args.checkpoint, map_location=device, weights_only=True)
        policy.load_state_dict(source['policy'])
        step_scale = source['joint_step']
        completed = source['iteration']
        previous_decisions = source.get('decisions', 0)
        if not args.eval_only:
            if source['adaptive'] != curriculum.adaptive:
                raise ValueError('Resume requires the original goal sampler')
            optimizer.load_state_dict(source['optimizer'])
            optimizer.param_groups[0]['lr'] = args.actor_lr
            optimizer.param_groups[1]['lr'] = args.critic_lr
            curriculum.frontier = source['frontier']
            curriculum.success, curriculum.trials = source['frontier_progress']
            if rank == 0:
                rng.set_state(source['sampler_rng'].cpu())
                torch.cuda.set_rng_state(source['torch_rng'].cpu())
            elif source.get('workers') == workers and source.get('worker_rng'):
                saved = source['worker_rng'][rank]
                rng.set_state(saved[0].cpu())
                torch.cuda.set_rng_state(saved[1].cpu())
            else:
                # On expansion, independent seeds supply additional on-policy experience.
                seed = args.seed + completed * 101 + rank * 100003
                rng.manual_seed(seed)
                torch.cuda.manual_seed(seed + 1)
            state = reset(all_lanes, warmup=True)
            obs, priv = observations(state)

    def training_decisions(iteration):
        return previous_decisions + (iteration-completed)*workers*n*args.rollout

    def verify_weights():
        if workers == 1:
            return
        with torch.no_grad():
            params = torch.cat([p.detach().reshape(-1) for p in policy.parameters()])
            reference = params.clone()
            distributed.broadcast(reference, src=0)
            discrepancy = (params-reference).abs().max()
            distributed.all_reduce(discrepancy, op=distributed.ReduceOp.MAX)
            error = float(discrepancy)
            if error > 1e-6 or not math.isfinite(error):
                raise ValueError(f'Distributed policy weights diverged by {error}')
            log('training', phase='worker_sync', workers=workers, max_parameter_difference=error)

    def save(name, iteration):
        states = None
        if workers > 1:
            local = torch.stack((rng.get_state(),torch.cuda.get_rng_state())).to(device)
            gathered = [torch.empty_like(local) for _ in range(workers)]
            distributed.all_gather(gathered,local)
            states = [x.cpu() for x in gathered]
        if not primary:
            return
        target = out/f'{name}.pt'
        torch.save(dict(policy=policy.state_dict(), optimizer=optimizer.state_dict(),
                        frontier=curriculum.frontier, adaptive=curriculum.adaptive, iteration=iteration,
                        decisions=training_decisions(iteration),
                        joint_step=step_scale, frontier_progress=(curriculum.success, curriculum.trials),
                        sampler_rng=rng.get_state(), torch_rng=torch.cuda.get_rng_state(),
                        workers=workers, worker_rng=states,
                        obs_dim=obs.shape[-1], privileged_dim=priv.shape[-1]), target.with_suffix('.tmp'))
        target.with_suffix('.tmp').replace(target)

    @torch.no_grad()
    def evaluate(split, iteration):
        standard = (15, -15, 30, -30, 45, -45, 60, -60, 90, -90, 120, -120, 150, -150, 180)
        if args.pilot_angles:
            standard = (5, -5, 10, -10, 20, -20) + standard
        angles = tuple(range(-175, 181, 5)) if args.dense else standard
        ids_repeats = [(i, a) for a in angles for i in groups[split] for _ in range(args.repeats)]
        final, early = [], []
        for offset in range(0, len(ids_repeats), n):
            batch = ids_repeats[offset:offset+n]
            size = len(batch)
            ids, goals = zip(*(batch+[batch[-1]]*(n-size)))
            state = reset(all_lanes, torch.tensor(ids, device=device),
                          torch.tensor(goals, dtype=torch.float32, device=device), warmup=True)
            dropped, held = torch.zeros_like(first_verified), torch.zeros_like(streak)
            ever = torch.zeros_like(dropped)
            for i in range(1, args.episode_decisions+1):
                observation, _ = observations(state, privileged=priv)
                state, snap = step(policy.actor(observation).tanh(), step_scale)
                dropped |= snap
                error = error_degrees(state, goal)
                in_range = (error <= 5) & ~dropped
                held = torch.where(in_range, held + 1, 0)
                ever |= held >= args.dwell
                if i in (25, args.episode_decisions):
                    data = torch.stack((error, dropped, in_range, ever & ~dropped,
                                        held >= args.dwell), dim=-1)[:size].cpu().tolist()
                    entries = [dict(grasp=g, angle=a, error=e, dropped=bool(d), success=bool(ok),
                                    held=bool(h), verified=bool(v))
                               for (g, a), (e,d,ok,v,h) in zip(batch,data)]
                    if i == 25:
                        early.extend(entries)
                    if i == args.episode_decisions:
                        final.extend(entries)

        def scores(entries):
            return dict(episodes=len(entries), successes=sum(r['success'] for r in entries),
                        verified=sum(r['verified'] for r in entries), held=sum(r['held'] for r in entries),
                        drops=sum(r['dropped'] for r in entries), mean_error=sum(r['error'] for r in entries)/len(entries),
                        per_angle={str(a): sum(r['success'] for r in entries if r['angle']==a)
                                   for a in angles})

        short, long = scores(early), scores(final)
        log('evaluation', iteration=iteration, split=split, short=short, long=long,
            long_ticks=2*args.episode_decisions, repeats=args.repeats, angles=angles)
        result = dict(short=short, long=long, short_episodes=early, long_episodes=final)
        if args.eval_only:
            result['checkpoint_sha256'] = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
        (out/f'eval-{iteration:05}.json').write_text(json.dumps(result, indent=2))
        # Distinguish failing angles before the overall rate drives checkpoint selection.
        return tuple(sorted(long['per_angle'].values())), sum(short['per_angle'].values()), -long['mean_error']

    quality, _, _ = contacts(state)
    log('training', phase='reset_audit', grasps=len(train_ids), n=n, observation_dim=obs.shape[-1],
        privileged_dim=priv.shape[-1], contact_fraction=float((priv[:, :48].abs().amax(1)>0).float().mean()),
        quality_mean=float(quality.mean()), frontier=curriculum.frontier)
    if args.eval_only:
        evaluate('test' if args.test else 'validation', completed)
        return
    demos = None
    if args.demo_manifest:
        from jepa_tactile.reorientation.poise_demos import convert
        demonstrations = convert(args.demo_manifest,set(train_ids.tolist()),env,step_scale,args.seed)
        demo_obs, demo_cmd, weights, audit = demonstrations
        if demo_obs.shape[1] != obs.shape[-1] or not torch.isfinite(demo_obs).all():
            raise ValueError('Reconstructed demonstration observations do not match the actor')
        demos = (demo_obs,demo_cmd,weights)
        log('training',phase='demo_audit',**audit)
        if args.demo_updates:
            from torch.nn import functional as F
            evaluate('validation', completed)
            for update in range(args.demo_updates):
                idx = torch.randint(len(demo_obs),(args.minibatch,),device=device)
                error = F.smooth_l1_loss(policy.actor(demo_obs[idx]).tanh(),demo_cmd[idx],
                                         reduction='none').mean(-1)
                loss = (weights[idx]*error).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(),1.)
                optimizer.step()
                if (update+1)%100 == 0 or update+1 == args.demo_updates:
                    log('training',phase='demo_fit',update=update+1,loss=float(loss.detach()))
            save('cloned', completed)
    verify_weights()
    best = evaluate('validation', completed) if primary else None
    save('best', completed)
    state = reset(all_lanes, warmup=True)
    obs, priv = observations(state)
    shapes = [(args.rollout,*x.shape) for x in (obs,priv)]
    shapes += [(args.rollout,n,16)] + [(args.rollout,n)]*4
    buffers = [torch.empty(shape, device=device, dtype=torch.bool if i==6 else torch.float32)
               for i, shape in enumerate(shapes)]

    for iteration in range(completed+1, args.iterations+1):
        frontier_counts = torch.zeros(2, device=device)
        rollout_stats = torch.zeros(4, device=device)
        with torch.no_grad():
            for t in range(args.rollout):
                dist = policy.distribution(obs)
                raw = dist.sample()
                logp = dist.log_prob(raw).sum(-1)
                value = policy.value(obs, priv)
                previous_error = error_degrees(state, goal)
                state, drop = step(raw.tanh(), step_scale)
                error = error_degrees(state, goal)
                quality, priv_after, torque = contacts(state)
                steps += 1
                within = steps <= 4
                quality_sum += torch.where(within, quality, 0.)
                quality_ref = torch.where(within, (quality_sum/steps.clamp_min(1)).clamp(.08,.35), quality_ref)
                aligned = (error <= 5) & ~drop
                streak = torch.where(aligned, streak + 1, 0)
                verified = (streak == args.dwell) & (~single_goal | ~first_verified)
                at_deadline = steps >= deadline
                done = drop | at_deadline
                active = (~first_verified) & edge & (assigned_frontier == curriculum.frontier)
                frontier_counts += torch.stack(((active & verified).sum(),
                                                (active & (verified | done)).sum()))
                first_verified |= verified
                speed = env.hand.data.joint_vel[:, env.ids]
                reward = rotation_reward(error, previous_error, (state[:, :3]-origin).norm(dim=-1),
                                         quality, quality_ref, torque.square().mean(-1),
                                         (torque*speed).sum(-1).square().clamp_max(20),
                                         aligned, verified, drop, args.grasp_weight)
                reward += args.terminal_bonus * (aligned & single_goal & at_deadline)
                rollout_stats += torch.stack((reward.mean(), verified.sum(), drop.sum(), done.sum()))
                for buffer, value_at_t in zip(buffers,(obs,priv,raw,logp,value,reward,done)):
                    buffer[t].copy_(value_at_t)
                new_goal = (verified & ~done & ~single_goal).nonzero().flatten()
                if len(new_goal):
                    assign(new_goal, state)
                restart = done.nonzero().flatten()
                if len(restart):
                    state = reset(restart)
                    priv_after = contacts(state)[1]
                obs, priv = observations(state, priv_after)
            bootstrap = policy.value(obs, priv)
        losses = ppo_update(policy, optimizer, buffers, bootstrap, args.epochs, args.minibatch,
                            demos=demos, anchor=args.demo_anchor, target_kl=args.target_kl)
        if not all(math.isfinite(x) for x in losses):
            raise ValueError('Non-finite PPO losses')
        if workers > 1:
            distributed.all_reduce(frontier_counts)
            distributed.all_reduce(rollout_stats)
        if iteration == completed+1:
            verify_weights()
        successes, trials = map(int, frontier_counts.tolist())
        rate, promoted = curriculum.update(successes,trials)
        reward, verified, drops, done = rollout_stats.tolist()
        if promoted or iteration % 5 == 0 or iteration == completed+1:
            log('training', iteration=iteration, frontier=curriculum.frontier, promoted=promoted,
                frontier_success=rate, frontier_trials=trials, verified=int(verified), drops=int(drops),
                episodes=int(done), reward=reward/(args.rollout*workers), loss=losses,
                decisions=training_decisions(iteration))
        if iteration % args.eval_interval == 0 or iteration == args.iterations:
            score = evaluate('validation', iteration) if primary else None
            save('latest', iteration)
            improved = torch.tensor(primary and score > best, device=device)
            if workers > 1:
                distributed.broadcast(improved, src=0)
            if improved:
                best = score if primary else None
                save('best', iteration)
            state = reset(all_lanes, warmup=True)
            obs, priv = observations(state)
    if primary:
        (out/'completion.json').write_text(json.dumps(dict(iteration=args.iterations,
            frontier=curriculum.frontier, sha256=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest()), indent=2))
    log('training', phase='complete', frontier=curriculum.frontier, iteration=args.iterations)
    if workers > 1:
        distributed.destroy_process_group()


if __name__ == '__main__':
    options = arguments()
    if int(os.environ.get('RANK','0')) == 0:
        options.output.mkdir(parents=True, exist_ok=False)
        (options.output/'settings.json').write_text(json.dumps(vars(options), default=str, indent=2))
        for path in (Path(__file__), ROOT/'jepa_tactile/reorientation/poise.py', ROOT/'jepa_tactile/reorientation/poise_demos.py',
                     ROOT/'jepa_tactile/reorientation/env.py'):
            (options.output/path.name).write_bytes(path.read_bytes())
    from isaacsim import SimulationApp
    app = SimulationApp({'headless': True, 'fast_shutdown': True, 'limit_cpu_threads': 4},
                        experience=str(ROOT/'configs/physics-headless.kit'))
    try:
        run(options)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)

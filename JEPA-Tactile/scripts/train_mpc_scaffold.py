"""Train and evaluate a pose-aware expert on the project's simulated cuboid."""
import argparse
import json
import hashlib
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GOALS = (15, -15, 30, -30)
HORIZON = 50


def start_sim():
    from isaacsim import SimulationApp
    return SimulationApp({'headless': True, 'fast_shutdown': True, 'limit_cpu_threads': 3},
                         experience=str(ROOT / 'configs/physics-headless.kit'))


def physics_config(args):
    config = json.loads((ROOT / 'configs/reorientation-v1.json').read_text())
    config['action_scale'] = args.synergy_scale
    if args.joint_residual_scale:
        config['joint_residual_scale'] = args.joint_residual_scale
    return config


def planner_worker(pipe, physics, width, population, seed, iterations, robust, adaptive,
                   settling_steps, recovery, local_fit, correlated, retention):
    """A separate PhysX world. Planning never rewinds or advances the learner."""
    try:
        app = start_sim()
        import torch
        from jepa_tactile.reorientation.env import ReorientationEnv
        from jepa_tactile.reorientation.tactile_ppo import quaternion_error, relative_rotvec
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        env = ReorientationEnv(width * population, config=physics)
        rows = torch.arange(width, device=env.device)
        expanded = env.action_dim > 4
        if local_fit:
            action_eye = .012 * torch.eye(env.action_dim, device=env.device)
            rotation_eye = .018 * torch.eye(3, device=env.device)
            servo_steps = torch.tensor([.25, .5, .75, 1., 1.25, 1.5], device=env.device)
        pipe.send('ready')
        while True:
            request = pipe.recv()
            if request is None:
                break
            snapshot, target, origin, prior, proposal, warm_plan, durations, remaining = request
            snapshot = {k: torch.as_tensor(v, device=env.device) for k, v in snapshot.items()}
            target, origin, prior = [torch.as_tensor(v, device=env.device) for v in (target, origin, prior)]
            proposal = torch.as_tensor(proposal, device=env.device)
            warm_plan = torch.as_tensor(warm_plan, device=env.device)
            actions = []
            for offset in range(0, len(prior), width):
                indices = (rows + offset).clamp_max(len(prior) - 1)
                ids = indices.repeat_interleave(population)
                prev = prior[indices]
                length = len(durations)
                mean = prev[:, None, :].expand(-1, length, -1)
                spread = torch.ones_like(mean)
                best = mean
                if expanded:
                    mean = proposal[indices, None, :].expand_as(mean)
                    spread[..., :4] = .48
                    spread[..., 4:] = .32
                initial_error = quaternion_error(snapshot['object_state'][indices, 3:7], target[indices])
                trial_targets, trial_origins = target[ids], origin[ids]
                trial_error = initial_error.repeat_interleave(population)
                unresolved = trial_error >= 5
                near = trial_error < 12
                final_speed_weight = torch.where(trial_error < 10, .8, .35) if adaptive else .35

                def score(candidates, with_tail=False):
                    score_snapshot, score_ids = snapshot, ids
                    if with_tail and recovery:
                        # Include small pose-response perturbations in the robust shortlist.
                        score_snapshot = {key: value[ids] for key, value in snapshot.items()}
                        perturb = torch.randn_like(score_snapshot['object_state'][:, 7:13])
                        perturb[::4] = 0
                        perturb[:, :3] *= .002
                        perturb[:, 3:] *= .08
                        score_snapshot['object_state'][:, 7:13] += perturb
                        score_ids = None
                    env.restore(score_snapshot, score_ids, warmup=0)
                    cost = torch.zeros(len(ids), device=env.device)
                    dropped = torch.zeros_like(cost, dtype=torch.bool)
                    excursion = torch.zeros_like(cost)
                    for h in range(length):
                        command = candidates[:, :, h].reshape(-1, env.action_dim)
                        for _ in range(durations[h]):
                            env.step(command, track_tactile=False)
                            state = env.object_state()
                            displacement = (state[:, :3] - trial_origins).norm(dim=-1)
                            dropped |= displacement >= physics['drop_distance']
                            if retention:
                                excursion = torch.maximum(excursion, displacement)
                        end_weight = 1. if h == length-1 else .5
                        if recovery:
                            end_weight = torch.where(unresolved, 2.5 if h == length-1 else .2, end_weight)
                        cost += quaternion_error(state[:, 3:7], trial_targets) * end_weight
                        if expanded:
                            speed_weight = final_speed_weight if h == length-1 else .35
                            cost += speed_weight * state[:, 10:13].norm(dim=-1)
                            cost += 12 * (state[:, :3] - trial_origins).norm(dim=-1)
                    final_quaternion = state[:, 3:7]
                    tail_count = min(settling_steps, remaining-sum(durations)) if with_tail else 0
                    if tail_count:
                        # Stress the shortlisted commands by holding their last joint targets.
                        # Account for this risk only after the object approaches the goal.
                        tail_error = torch.zeros_like(cost)
                        tail_drop = torch.zeros_like(dropped)
                        for _ in range(tail_count):
                            env.step(command, track_tactile=False)
                            state = env.object_state()
                            displacement = (state[:, :3] - trial_origins).norm(dim=-1)
                            tail_drop |= displacement >= physics['drop_distance']
                            if retention:
                                excursion = torch.maximum(excursion, torch.where(near, displacement, 0.))
                            error = quaternion_error(state[:, 3:7], trial_targets)
                            tail_error = torch.maximum(tail_error, error)
                        cost += near * (.8 * tail_error + .6 * state[:, 10:13].norm(dim=-1))
                        dropped |= near & tail_drop
                    if retention:
                        cost += 1000 * (excursion - .045).clamp_min(0) + 10000 * dropped
                    else:
                        cost += 180 * dropped
                    if expanded:
                        cost += .4 * (candidates[:, :, 0] - prev[:, None]).square().mean(-1).flatten()
                    return cost.reshape(width, population), final_quaternion.reshape(width, population, 4)

                servo = None
                for iteration in range(iterations):
                    noise = torch.randn(width, population, length, env.action_dim, device=env.device)
                    if correlated and length > 1:
                        # Preserve search diversity across commands while proposing smoother motions.
                        shared = torch.randn(width, population, 1, env.action_dim, device=env.device)
                        noise = .6 * noise + .8 * shared
                    candidates = (mean[:, None] + spread[:, None] * noise).clamp(-1, 1)
                    candidates[:, 0] = best
                    candidates[:, 1] = prev[:, None]
                    candidates[:, 2] = proposal[indices, None] if expanded else 0
                    if expanded:
                        candidates[:, -1] = warm_plan[indices, :length]
                        if adaptive:
                            # Keep fresh proposals available when an elite distribution collapses.
                            wide = slice(-1-population//8, -1)
                            shape = (.42 + .18*(initial_error >= 5))[:, None, None, None]
                            candidates[:, wide] = (prev[:, None, None] + shape * noise[:, wide]).clamp(-1, 1)
                        # Reserve candidates for precise corrections around the incumbent targets.
                        end = population//2
                        candidates[:, 3:end] = (prev[:, None, None] + .3*spread[:, None] *
                                                noise[:, 3:end]).clamp(-1, 1)
                    # Include sustained synergies alongside two-command plans.
                    candidates[:, 3:population//2, 1:] = candidates[:, 3:population//2, :1].clone()
                    if servo is not None:
                        candidates[:, -9:-3] = servo[:, :, None, :]
                    cost, quaternions = score(candidates)
                    if local_fit and iteration == 0:
                        subset = slice(3, population//2)
                        delta = candidates[:, subset, 0] - prev[:, None]
                        error = relative_rotvec(quaternions, target[indices, None].expand_as(quaternions))
                        relative_error = error[:, subset] - error[:, 1:2]
                        # Positive diagonal damping keeps both systems nonsingular.
                        # solve_ex avoids synchronizing the GPU for each small fit.
                        direction = torch.linalg.solve_ex(
                            delta.mT @ delta + action_eye, delta.mT @ relative_error).result.mT
                        correction = direction.mT @ torch.linalg.solve_ex(
                            direction @ direction.mT + rotation_eye, -error[:, 1, :, None]).result
                        servo = (prev[:, None] + correction.mT * servo_steps[None, :, None]).clamp(-1, 1)
                    elite_ids = cost.reshape(width, population).topk(max(4, population//8), largest=False).indices
                    elite = candidates[rows[:, None], elite_ids]
                    best, mean, spread = elite[:, 0], elite.mean(1), elite.std(1).clamp_min(.07)
                if robust:
                    # Re-evaluate finalists across different PhysX replicas.
                    repeats = 4
                    count = population // repeats
                    finalists = torch.cat((elite[:, :count-3], candidates[:, 1:3],
                                            warm_plan[indices, None, :length]), dim=1)
                    # Supply the configured population even when there are fewer distinct finalists.
                    unique = finalists.shape[1]
                    trials = finalists.repeat_interleave(repeats, dim=1)
                    padding = trials[:, :1].expand(-1, population-trials.shape[1], -1, -1)
                    scores, _ = score(torch.cat((trials, padding), dim=1), with_tail=True)
                    scores = scores[:, :unique*repeats]
                    scores = scores.reshape(width, unique, repeats)
                    best = finalists[rows, (scores.mean(-1) + .25 * scores.amax(-1)).argmin(-1)]
                actions.append(best[:min(width, len(prior)-offset)])
            pipe.send(torch.cat(actions).cpu().numpy())
    except BaseException:
        traceback.print_exc()
        try:
            pipe.send(traceback.format_exc())
        except (OSError, EOFError):
            pass
        os._exit(1)
    os._exit(0)


def solve(args):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.mpc_scaffold import SAC, observation, load_expert, initialize_actor
    from jepa_tactile.reorientation.tactile_ppo import goal_quaternion, quaternion_error
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    rng = np.random.default_rng(args.seed)
    out = args.output
    config = physics_config(args)
    if args.evaluate_lewm:
        from jepa_tactile.reorientation.lewm_training import load_controller
        actor, record = load_controller(args.evaluate_lewm, 'cuda:0')
        if args.lewm_controller:
            if record.get('format_version', 1) < 2:
                raise ValueError('Controller ablations require a pose-anchored LeWM checkpoint')
            actor.mode = args.lewm_controller
            if args.lewm_recovery_planning:
                actor.recovery_planning = True
        if args.lewm_antipodal_seeds:
            if record.get('format_version', 1) < 2:
                raise ValueError('Antipodal candidate seeds require a pose-anchored LeWM checkpoint')
            actor.antipodal_seeds = True
        if args.lewm_ignore_drop_risk:
            if record.get('format_version', 1) < 2 or actor.model.drop_head is None:
                raise ValueError('Drop scoring ablation requires a checkpoint with a learned drop head')
            actor.use_drop_risk = False
        config, args.hold, args.rich = record['physics'], record['hold'], True
    if args.evaluate:
        actor, config = load_expert(args.evaluate, 'cuda:0')
        args.rich = actor.rich
        if args.hold is None:
            args.hold = actor.hold
    if args.hold is None:
        args.hold = 5
    groups = json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())['grasp_groups']
    assert all(set(groups[a]).isdisjoint(groups[b]) for a, b in
               [('train', 'test'), ('train', 'validation'), ('validation', 'test')])
    bank = torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt', map_location='cuda:0', weights_only=False)
    if args.extra_grasps and not (args.evaluate or args.evaluate_lewm):
        extra = torch.load(args.extra_grasps, map_location='cuda:0', weights_only=True)
        start = len(bank['base'])
        bank = {k: torch.cat([v, extra[k]]) for k, v in bank.items()}
        groups['train'] = groups['train'] + list(range(start, len(bank['base'])))
    env = ReorientationEnv(args.envs, config=config)
    device = env.device
    n = env.n
    print('Live world ready', flush=True)
    log = out/'progress.jsonl'
    prior_actor = None
    prior_scale = config['action_scale']
    if args.initialize:
        prior_actor, prior_physics = load_expert(args.initialize, device)
        command_keys = {'joint_residual_scale', 'action_scale'} if args.planner_only else {'joint_residual_scale'}
        common = {k: v for k, v in config.items() if k not in command_keys}
        prior_common = {k: v for k, v in prior_physics.items() if k not in command_keys}
        prior_scale = prior_physics['action_scale']
        if prior_common != common or prior_actor.rich != args.rich:
            raise ValueError('Initialization checkpoint physics or feature interface mismatch')


    def report(**data):
        with log.open('a') as handle:
            handle.write(json.dumps(data, allow_nan=False) + '\n')
        print(json.dumps(data), flush=True)

    def reset(ids, angles):
        env.restore(bank, ids)
        initial = env.score_state()['state'].clone()
        goal = torch.zeros(n, 3, device=device)
        goal[:, 1] = torch.as_tensor(angles, device=device) / 30
        return initial, goal_quaternion(initial[:, 3:7], goal)

    def advance(command, initial, target, dropped, duration, states=None):
        for _ in range(duration):
            env.step(command)
            state = env.score_state()['state']
            if states is not None:
                states.append(state.cpu().numpy())
            dropped |= (state[:, :3] - initial[:, :3]).norm(dim=-1) >= config['drop_distance']
        return quaternion_error(state[:, 3:7], target)

    @torch.no_grad()
    def episode(ids, angles, actor=None, prior_prob=0., training=False, trace=None,
                replay_prefix=None, policy_fork=None):
        starts = range(0, HORIZON, args.hold)
        durations = [min(args.hold, HORIZON-t) for t in starts]
        initial, target = reset(ids, angles)
        if trace is not None:
            trace.update(initial=initial.cpu().numpy(), target=target.cpu().numpy(), states=[], actions=[])
        previous = torch.zeros(n, env.action_dim, device=device)
        max_horizon = max(args.planner_horizon, args.opening_horizon)
        warm_plan = previous[:, None].expand(-1, max_horizon, -1).clone()
        obs = observation(env, initial, target, previous, 0, args.rich)
        if trace is not None and (args.collect_lewm or args.lewm_train_manifest):
            trace['features'] = [obs.cpu().numpy()]
        dropped = torch.zeros(n, dtype=torch.bool, device=device)
        error = quaternion_error(initial[:, 3:7], target)
        crossed = torch.zeros_like(dropped)
        takeover = torch.zeros_like(dropped)
        trajectory, valid, sources = [], [], []
        for step, t in enumerate(starts):
            # One Bernoulli controller choice per lane and contiguous chunk.
            if step % 4 == 0:
                guide = torch.rand(n, device=device) < prior_prob if prior_prob else torch.zeros_like(dropped)
            if actor is None:
                command = torch.zeros_like(previous)
            elif args.lewm_train_manifest or args.evaluate_lewm or policy_fork is not None:
                if args.lewm_hold_after_crossing or args.lewm_mpc_after_crossing:
                    crossed |= (error <= 5) & ~dropped
                command = actor(obs, remaining=len(starts)-step)
                if args.lewm_hold_after_crossing:
                    command = torch.where(crossed[:, None], previous, command)
            else:
                command = actor.sample(obs)[0] if training else actor(obs)
            mask = (guide | crossed) & ~dropped if args.lewm_mpc_after_crossing else guide & ~dropped
            if policy_fork is not None:
                excursion = obs[:, 10:13].norm(dim=-1) / 50
                takeover |= (step >= policy_fork) | (excursion >= .045) | (error <= 5)
                mask &= takeover
            if replay_prefix is not None:
                controls, fork = replay_prefix
                use_prefix = step < fork
                command[use_prefix] = controls[use_prefix, step]
                mask &= ~use_prefix
            if mask.any():
                proposal = command[mask]
                if actor is None and prior_actor is not None:
                    prior_obs = obs[mask]
                    if prior_actor.actions != env.action_dim:
                        prior_obs = torch.cat((prior_obs[:, :71], prior_obs[:, 67+env.action_dim:]), dim=1)
                    proposal = proposal.clone()
                    if prior_scale != config['action_scale']:
                        prior_obs = prior_obs.clone()
                        prior_obs[:, 67:71] *= config['action_scale'] / prior_scale
                        prior_obs[:, 67:71].clamp_(-1, 1)
                    proposal[:, :prior_actor.actions] = prior_actor(prior_obs)
                    proposal[:, :4] *= prior_scale / config['action_scale']
                snap = {k: v[mask].cpu().numpy() for k, v in env.snapshot().items()}
                lookahead = max_horizon if step < 3 else args.planner_horizon
                args.pipe.send((snap, target[mask].cpu().numpy(), initial[mask, :3].cpu().numpy(),
                                previous[mask].cpu().numpy(), proposal.cpu().numpy(),
                                warm_plan[mask].cpu().numpy(), durations[step:step+lookahead], HORIZON-t))
                reply = args.pipe.recv()
                if isinstance(reply, str):
                    raise RuntimeError(reply)
                plan = torch.as_tensor(reply, device=device)
                command[mask] = plan[:, 0]
                shifted = plan[:, 1:]
                tail = plan[:, -1:].expand(-1, max_horizon-shifted.shape[1], -1)
                warm_plan[mask] = torch.cat((shifted, tail), dim=1)
            warm_plan[~mask] = command[~mask, None]
            active = ~dropped
            if trace is not None:
                trace['actions'].append(command.cpu().numpy())
            new_error = advance(command, initial, target, dropped, durations[step], None if trace is None else trace['states'])
            after = observation(env, initial, target, command, t+durations[step], args.rich)
            if trace is not None and (args.collect_lewm or args.lewm_train_manifest):
                trace['features'].append(after.cpu().numpy())
            terminal = dropped | (step == len(starts)-1)
            success = (new_error <= 5) & ~dropped
            # Track progress and maintain alignment, with the benchmark terminal bonus.
            reward = (error - new_error).clamp(-40, 40) / 10 + torch.exp(-new_error / 5)
            reward += 6 * (success & terminal) - 8 * (dropped & active)
            if args.precision_reward:
                reward -= terminal * (new_error.clamp(0, 25) / 4)
            trajectory.append((obs, command, reward, after, terminal.float()))
            valid.append(active)
            sources.append(mask if replay_prefix is None else mask | (use_prefix & active))
            obs, previous, error = after, command, new_error
        fields = [torch.stack(v) for v in zip(*trajectory)]
        fields.append(torch.cat([fields[1][1:], torch.zeros_like(previous[None])]))
        return fields, torch.stack(valid), torch.stack(sources), error, dropped

    if args.collect_lewm:
        grid = (15, -15, 30, -30, 45, -45, 60, -60, 90, -90, 120, -120, 150, -150, 180)
        prefixes = None
        guide_actor = None
        if args.collection_lewm_guide:
            from jepa_tactile.reorientation.lewm_training import load_controller
            guide_actor, guide_record = load_controller(args.collection_lewm_guide, device)
            if guide_record['physics'] != config or guide_record['hold'] != args.hold:
                raise ValueError('LeWM guide physics and control interval must match collection')
        if args.collection_split == 'validation':
            cases = [(i, a) for i in groups['validation'] for a in grid for _ in range(args.repeats)]
        elif args.collection_recovery_manifest:
            from jepa_tactile.reorientation.lewm_training import load_collection
            manifest = json.loads(args.collection_recovery_manifest.read_text())
            prior = load_collection(manifest, 'train', config, args.hold)
            if not set(prior['cases'][:, 0]).issubset(groups['train']):
                raise ValueError('Recovery prefixes must come from training grasps')
            grid = tuple(args.collection_angles)
            eligible = {angle: np.flatnonzero((prior['cases'][:, 1] == angle)
                        & ~prior['success'] & prior['valid'][:, :5].all(axis=1)) for angle in grid}
            if any(len(ids) == 0 for ids in eligible.values()):
                raise ValueError('Need at least one eligible failed expert episode at each recovery angle')
            angles = np.resize(rng.permutation(grid), args.collect_lewm)
            rng.shuffle(angles)
            prefixes = rng.integers(1, 5, size=len(angles))
            source = [rng.choice(eligible[a]) for a in angles]
            cases = [(int(gid), angle) for gid, angle in prior['cases'][source].tolist()]
            controls = prior['actions'][source]
        elif args.collection_angles:
            grid = tuple(args.collection_angles)
            ids = rng.choice(groups['train'], size=args.collect_lewm, replace=True)
            angles = np.resize(rng.permutation(grid), len(ids))
            rng.shuffle(angles)
            cases = list(zip(ids.tolist(), angles.tolist()))
        else:
            ids = rng.choice(groups['train'], size=args.collect_lewm, replace=True)
            # Cover the continuum and retain exact grid commands for imitation.
            angles = rng.uniform(-180, 180, size=args.collect_lewm)
            angles[::2] = rng.choice(grid, size=len(angles[::2]))
            cases = list(zip(ids.tolist(), angles.tolist()))
        forks = None
        if guide_actor is not None:
            forks = np.resize(np.asarray(args.collection_forks), len(cases))
            rng.shuffle(forks)
        count = 0
        for start in range(0, len(cases), n):
            batch = cases[start:start+n]
            ids, angles = zip(*(batch + [batch[-1]]*(n-len(batch))))
            trace = {}
            real = len(batch)
            replay_prefix = None
            if prefixes is not None:
                indices = np.arange(start, start+n).clip(max=len(cases)-1)
                replay_prefix = (torch.as_tensor(controls[indices], device=device),
                                 torch.as_tensor(prefixes[indices], device=device))
            policy_fork = None
            if forks is not None:
                index = np.arange(start, start+n).clip(max=len(cases)-1)
                policy_fork = torch.as_tensor(forks[index], device=device)
            _, valid, sources, error, dropped = episode(
                ids, angles, actor=guide_actor, prior_prob=1., trace=trace,
                replay_prefix=replay_prefix, policy_fork=policy_fork)
            saved = {key: (np.stack(value, axis=1) if isinstance(value, list) else value)[:real]
                     for key, value in trace.items()}
            saved.update(valid=valid.T.cpu().numpy()[:real], expert=sources.T.cpu().numpy()[:real],
                         cases=np.asarray(batch), success=((error<=5)&~dropped).cpu().numpy()[:real],
                         dropped=dropped.cpu().numpy()[:real])
            if policy_fork is not None:
                saved['planned_takeover'] = policy_fork[:real].cpu().numpy()
            if replay_prefix is not None:
                saved['recovery_start'] = prefixes[start:start+real]
            dest = out/f'episodes-{start//n:05d}.npz'
            with dest.with_suffix('.tmp').open('wb') as handle:
                np.savez_compressed(handle, **saved)
            dest.with_suffix('.tmp').replace(dest)
            count += real
            report(stage='lewm_expert_collection', split=args.collection_split, episodes=count,
                   total=len(cases), shard=dest.name, successes=int(saved['success'].sum()),
                   drops=int(saved['dropped'].sum()),
                   teacher_decisions=int(saved['expert'].sum()))
        (out/'collection.json').write_text(json.dumps(dict(split=args.collection_split,
            episodes=count, goals=grid, hold=args.hold, physics=config,
            recovery_sources=manifest if prefixes is not None else None,
            policy_prefix=bool(guide_actor is not None),
            guide_sha256=hashlib.sha256(args.collection_lewm_guide.read_bytes()).hexdigest()
            if guide_actor is not None else None,
            proposal_sha256=hashlib.sha256(args.initialize.read_bytes()).hexdigest()), indent=2))
        return

    @torch.no_grad()
    def evaluate(actor, split, planner=False, goals=None, repeats=None):
        goals = goals or args.eval_angles or GOALS
        repeats = repeats or args.repeats
        cases = [(i, a) for i in groups[split] for a in goals for _ in range(repeats)]
        rows = []
        traces = []
        for start in range(0, len(cases), n):
            batch = cases[start:start+n]
            ids, angles = zip(*(batch + [batch[-1]] * (n-len(batch))))
            trace = {} if args.evaluate or args.evaluate_lewm or planner or split == 'test' else None
            _, _, _, error, dropped = episode(ids, angles, actor, prior_prob=float(planner), trace=trace)
            if trace is not None:
                traces.append({key: (np.stack(value, axis=1) if isinstance(value, list) else value)[:len(batch)]
                               for key, value in trace.items()})
            for (gid, angle), e, d in zip(batch, error.tolist(), dropped.tolist()):
                rows.append(dict(grasp_id=gid, angle=angle, error=e, dropped=d, success=e <= 5 and not d))
            if planner:
                report(stage='planner_evaluation', split=split, finished=len(rows), total=len(cases),
                       successes=sum(row['success'] for row in rows))
        acquisition = {}
        if traces:
            arrays = {key: np.concatenate([t[key] for t in traces]) for key in traces[0]}
            np.savez_compressed(out/'rollouts.npz', **arrays, cases=np.asarray(cases))
            if args.evaluate_lewm:
                states = arrays['states']
                initial = arrays['initial']
                target = arrays['target']
                error = np.degrees(2 * np.arccos(np.clip(
                    np.abs(np.sum(states[..., 3:7] * target[:, None], axis=-1)), 0, 1)))
                displacement = np.linalg.norm(states[..., :3] - initial[:, None, :3], axis=-1)
                retained = np.logical_and.accumulate(displacement < config['drop_distance'], axis=1)
                aligned = (error <= 5) & retained
                for row, e, a, keep, state in zip(rows, error, aligned, retained, states):
                    ticks = np.flatnonzero(a)
                    crossing = int(ticks[0]) if len(ticks) else None
                    row.update(
                        first_crossing_tick=crossing + 1 if crossing is not None else None,
                        speed_at_crossing_rad_s=float(np.linalg.norm(state[crossing, 10:13]))
                        if crossing is not None else None,
                        max_error_after_crossing_deg=float(e[crossing:].max())
                        if crossing is not None else None,
                        closest_retained_error_deg=float(e[keep].min()) if keep.any() else None)
                for angle in goals:
                    selected = [row for row in rows if row['angle'] == angle]
                    reached = sum(row['first_crossing_tick'] is not None for row in selected)
                    acquisition[str(angle)] = dict(reached=reached,
                        lost_after_reaching=sum(row['first_crossing_tick'] is not None and
                                                not row['success'] for row in selected),
                        drops=sum(row['dropped'] for row in selected))
        rates = {str(a): np.mean([r['success'] for r in rows if r['angle']==a]).item() for a in goals}
        return dict(split=split, angles=list(goals), repeats=repeats, episodes=len(rows), success=np.mean([r['success'] for r in rows]).item(),
                    per_goal=rates, drops=sum(r['dropped'] for r in rows),
                    mean_error=np.mean([r['error'] for r in rows]).item(),
                    **({'acquisition': acquisition} if acquisition else {})), rows

    if args.lewm_train_manifest:
        from jepa_tactile.reorientation.lewm_training import train
        train(args, config, device, groups, n, episode, evaluate, report, rng)
        return

    checkpoint = args.evaluate or args.evaluate_lewm
    if checkpoint or args.planner_only:
        summary, rows = evaluate(actor if checkpoint else None, args.eval_split, planner=args.planner_only)
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None
        proposal_digest = hashlib.sha256(args.initialize.read_bytes()).hexdigest() if args.initialize else None
        (out/'evaluation.json').write_text(json.dumps(dict(summary=summary, episodes=rows,
                checkpoint_sha256=digest, proposal_sha256=proposal_digest), indent=2))
        report(**summary)
        return

    train_goals = GOALS + (30, -30) if args.vary_goals else GOALS
    cases = [(i, a) for i in groups['train'] for a in train_goals]
    def vary(angles):
        angles = np.asarray(angles, dtype=np.float32)
        if args.vary_goals:
            # Retain exact task commands for half the trials, include harder approaches.
            angles += np.sign(angles) * (rng.random(len(angles)) < .5) * rng.uniform(-6, 9, len(angles))
        return angles

    def training_cases():
        ix = rng.integers(len(cases), size=n)
        ids, angles = zip(*(cases[i] for i in ix))
        return ids, vary(angles)

    if args.demo_replay:
        source_settings = json.loads((args.demo_replay.parent/'settings.json').read_text())
        for key in ('hold', 'joint_residual_scale', 'rich', 'precision_reward'):
            if source_settings.get(key) != getattr(args, key):
                raise ValueError(f'Replay setting differs for {key}')
        previous = torch.load(args.demo_replay, map_location=device, weights_only=True)
        demo, weights = previous['fields'], previous['weights']
        if demo[1].shape[-1] != env.action_dim or any(g not in groups['train'] for g, _ in previous['cases']):
            raise ValueError('Replay does not match the action interface or training grasp split')
        report(stage='reused_replay', file=str(args.demo_replay), transitions=len(weights),
               sha256=hashlib.sha256(args.demo_replay.read_bytes()).hexdigest())
    else:
        # Balance the offline collection across all train grasp/goal pairs.
        ordered = []
        while len(ordered) < args.demo_batches * n:
            ordered.extend(cases[i] for i in rng.permutation(len(cases)))
        executed_cases = []
        fixed = []
        weights = []
        for k in range(args.demo_batches):
            ids, angles = zip(*ordered[k*n:(k+1)*n])
            angles = vary(angles)
            executed_cases.extend(zip(ids, angles.tolist()))
            fields, valid, _, error, dropped = episode(ids, angles, prior_prob=1.)
            fixed.append([v[valid] for v in fields])
            returns = (fields[2] * valid).sum(0)
            # Divide by episode length so total sampling mass is proportional to exp(return/T).
            mass = (returns / 5).clamp(-10, 10).exp() / valid.sum(0)
            weights.append(mass.expand_as(valid)[valid])
            achieved = (error <= 5) & ~dropped
            report(stage='mpc', batch=k+1, success=float(achieved.float().mean()),
                   drops=int(dropped.sum()), mean_error=float(error.mean()))
        demo = [torch.cat(v) for v in zip(*fixed)]
        weights = torch.cat(weights)
        torch.save(dict(fields=[v.cpu() for v in demo], weights=weights.cpu(),
                        names=['obs','action','reward','after','terminal','next_action'],
                        cases=executed_cases), out/'mpc-replay.pt')
    learner = SAC(demo[0].shape[-1], device, env.action_dim)
    with torch.no_grad():
        learner.actor.center.copy_(demo[0].mean(0))
        learner.actor.scale.copy_(demo[0].std(0).clamp_min(.05))
    if prior_actor is not None:
        initialize_actor(learner.actor, prior_actor)
    bc = torch.optim.Adam(learner.actor.parameters(), lr=.0001 if args.initialize else .0005)
    for _ in range(args.bc):
        ix = torch.multinomial(weights, args.batch, replacement=True)
        estimate, _ = learner.actor.parameters_at(demo[0][ix])
        loss = F.mse_loss(estimate, demo[1][ix].clamp(-.98, .98).atanh())
        bc.zero_grad(set_to_none=True)
        loss.backward()
        bc.step()
    with torch.no_grad():
        learner.actor.log_std.weight.zero_()
        learner.actor.log_std.bias.fill_(np.log(.3))
        if env.action_dim > 4:
            learner.actor.log_std.bias[4:].fill_(np.log(.10))
    for _ in range(args.sarsa):
        ix = torch.randint(len(weights), (args.batch,), device=device)
        learner.update([v[ix] for v in demo], offline=True)
    def save(name, iteration):
        path = out/name
        torch.save(dict(inputs=demo[0].shape[-1], actions=env.action_dim, actor=learner.actor.state_dict(), physics=config,
                        hold=args.hold, iteration=iteration, seed=args.seed), path.with_suffix('.tmp'))
        path.with_suffix('.tmp').replace(path)
    save('pretrained.pt', 0)
    summary, _ = evaluate(learner.actor, 'validation')
    report(stage='pretraining', **summary)
    # Fixed-size ring retains all recent online transitions. Demonstrations stay immutable.
    capacity = min(1_000_000, args.online_batches*n*((HORIZON + args.hold-1)//args.hold))
    online = [v.new_empty((capacity, *v.shape[1:])) for v in demo]
    if args.imitation_weight:
        demo.append(torch.ones_like(demo[2]))
        online.append(torch.empty_like(online[2]))
    seen = 0
    best = (-1., -1., -float('inf'))
    for k in range(1, args.online_batches+1):
        guide_prob = .5 * max(0., 1 - seen / args.anneal)
        fields, valid, sources, _, _ = episode(*training_cases(), learner.actor, guide_prob, True)
        count = int(valid.sum())
        ix = torch.arange(seen, seen+count, device=device) % capacity
        if args.imitation_weight:
            fields.append(sources.float())
        for dest, value in zip(online, fields):
            dest[ix] = value[valid]
        seen += count
        for update in range(args.updates):
            if args.warmup:
                progress = ((k-1)*args.updates + update+1) / args.warmup
                learner.actor_opt.param_groups[0]['lr'] = 1e-4 * min(1., progress)
            prior_count = round(.3 * args.batch)
            i = torch.randint(len(weights), (prior_count,), device=device)
            j = torch.randint(min(seen, capacity), (args.batch-prior_count,), device=device)
            learner.update([torch.cat((v[i], w[j])) for v, w in zip(demo, online)],
                           imitation_weight=args.imitation_weight)
        if k == 1 or k % args.eval_interval == 0 or k == args.online_batches:
            summary, _ = evaluate(learner.actor, 'validation')
            report(stage='online', iteration=k, transitions=seen, mpc_probability=guide_prob,
                   guided_transitions=int(sources.sum()), **summary)
            score = (min(summary['per_goal'].values()), summary['success'], -summary['mean_error'])
            save('latest.pt', k)
            if score > best:
                best = score
                save('policy.pt', k)
            if guide_prob == 0 and best[0] >= args.success_target:
                break
    selected, _ = load_expert(out/'policy.pt', device)
    split = 'validation' if args.validation_only else 'test'
    summary, rows = evaluate(selected, split)
    (out/'evaluation.json').write_text(json.dumps(dict(summary=summary, episodes=rows,
            checkpoint_sha256=hashlib.sha256((out/'policy.pt').read_bytes()).hexdigest()), indent=2))
    report(stage='policy_only', **summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--synergy-scale', type=float, default=.30)
    p.add_argument('--settling-steps', type=int, default=0, help='Extra hold steps for robust finalist scoring near the goal')
    p.add_argument('--joint-residual-scale', type=float, default=0.,
                   help='Maximum coefficient in radians for each added orthogonal joint direction')
    p.add_argument('--precision-reward', action='store_true', help='Add a continuous terminal orientation cost')
    p.add_argument('--imitation-weight', type=float, default=0.,
                   help='Q-filtered imitation weight for MPC transitions during SAC')
    p.add_argument('--success-target', type=float, default=.9)
    p.add_argument('--validation-only', action='store_true', help='Keep test grasps untouched during development')
    p.add_argument('--opening-horizon', type=int, default=0, help='Planning decisions searched at the start of each episode')
    p.add_argument('--correlated-commands', action='store_true', help='Sample a shared component over future commands')
    p.add_argument('--local-fit', action='store_true', help='Propose least-squares joint-target corrections using local MPC branches')
    p.add_argument('--recovery-planner', action='store_true', help='Favor late correction on larger errors and stress finalists with velocity perturbations')
    p.add_argument('--retention-planner', action='store_true',
                   help='Give object retention priority in the physical MPC score')
    p.add_argument('--adaptive-planner', action='store_true', help='Keep wide perturbations and favor settling close to the goal')
    p.add_argument('--robust-planner', action='store_true', help='Re-evaluate shortlisted plans across multiple physics replicas')
    p.add_argument('--collect-lewm', type=int, help='Collect this many episodes for LeWM')
    p.add_argument('--collection-split', choices=['train','validation'], default='train')
    p.add_argument('--collection-angles', type=int, nargs='+',
                   help='Balance new expert training episodes across these Y-axis angles')
    p.add_argument('--collection-recovery-manifest', type=Path,
                   help='Replay short prefixes from failed training expert episodes before MPC takes over')
    p.add_argument('--collection-lewm-guide', type=Path,
                   help='Run a frozen LeWM policy before teacher takeover on training grasps')
    p.add_argument('--collection-forks', nargs='+', type=int, default=[0, 2, 4, 6, 8, 10],
                   help='Scheduled teacher takeover decisions, unless the policy needs an earlier correction')
    p.add_argument('--planner-only', action='store_true', help='Measure online MPC feasibility before training')
    p.add_argument('--demo-replay', type=Path, help='Reuse matched training-only MPC replay from an earlier run')
    p.add_argument('--initialize', type=Path, help='Warm-start the actor from a validation-selected policy')
    p.add_argument('--vary-goals', action='store_true', help='Increase exposure to large rotations on training grasps')
    p.add_argument('--warmup', type=int, help='Linearly warm up online actor LR over these gradient updates')
    p.add_argument('--hold', type=int, help='Control steps per decision (training default 5, evaluation defaults to checkpoint)')
    p.add_argument('--extra-grasps', type=Path, help='Additional independently sampled training grasp bank')
    p.add_argument('--rich', action='store_true', help='Include in-palm position and contact forces, with a previous-command skip connection')
    p.add_argument('--lewm-train-manifest', type=Path, help='JSON list of completed MPC training collections')
    p.add_argument('--lewm-reference', type=Path, help='Matched validation collection for the rollout gate')
    p.add_argument('--lewm-extra-experts', nargs='+', type=Path, default=[],
                   help='Additional completed expert training collections to add to the manifest')
    p.add_argument('--lewm-interventions', nargs='+', type=Path,
                   help='Training-grasp perturbed rollouts for dynamics supervision only')
    p.add_argument('--lewm-warm-start', type=Path, help='Initialize shared LeWM weights from a matching checkpoint')
    p.add_argument('--lewm-recovery-planning', action='store_true',
                   help='Search more diverse command sequences and allow temporary regrasp error')
    p.add_argument('--lewm-drop-cost', type=float, default=5., help='CEM cost for predicted cumulative drops')
    p.add_argument('--lewm-recovery-training', action='store_true',
                   help='Balance training across large residual errors, settling, and drop-adjacent states')
    p.add_argument('--lewm-expert-plans', action='store_true',
                   help='Seed latent CEM with retrieved command sequences from successful expert training episodes')
    p.add_argument('--lewm-predict-drop', action='store_true',
                   help='Learn first-drop probability and penalize it in learned CEM')
    p.add_argument('--lewm-antipodal-seeds', action='store_true',
                   help='Try both opening directions near a 180-degree goal, scoring against the original target')
    p.add_argument('--lewm-ignore-drop-risk', action='store_true',
                   help='Evaluate a drop-aware checkpoint with the learned penalty disabled')
    p.add_argument('--lewm-plan-proposals', action='store_true',
                   help='Learn several multistep action proposals from successful expert sequences')
    p.add_argument('--evaluate-lewm', type=Path, help='Run the learned latent planner from a LeWM checkpoint')
    p.add_argument('--lewm-controller', choices=['cem', 'proposal', 'hold', 'servo', 'hybrid'],
                   help='Control with CEM, a proposal, persistence, or local pose corrections')
    p.add_argument('--lewm-hold-after-crossing', action='store_true',
                   help='In evaluation, keep the last command after the first decision within five degrees')
    p.add_argument('--lewm-mpc-after-crossing', action='store_true',
                   help='Switch to local simulator MPC after the first decision within five degrees')
    p.add_argument('--lewm-smoke', action='store_true', help='Verify the collect-to-train path without opening the online gate')
    p.add_argument('--eval-angles', type=int, nargs='+', metavar='DEGREES',
                   help='Signed Y-axis evaluation angles in degrees (defaults to ±15 and ±30)')
    p.add_argument('--eval-split', choices=['test', 'validation'], default='test')
    p.add_argument('--evaluate', type=Path, help='Evaluate saved actor only, without starting the planner')
    for name, default in [('seed', 1120), ('envs', 64), ('planner-width', 16), ('population', 48),
                          ('demo-batches', 8), ('batch', 256), ('bc', 2400), ('sarsa', 3200),
                          ('online-batches', 200), ('updates', 128), ('anneal', 6000),
                          ('eval-interval', 10), ('repeats', 3), ('planner-iterations', 3), ('planner-horizon', 2),
                          ('lewm-offline-rounds', 30), ('lewm-online-rounds', 40),
                          ('lewm-updates', 1500), ('lewm-predict-steps', 5), ('lewm-rollout-batches', 3),
                          ('lewm-population', 96), ('lewm-iterations', 4), ('lewm-horizon', 5),
                          ('lewm-opening-horizon', 0)]:
        p.add_argument('--'+name, type=int, default=default)
    args = p.parse_args()
    if (args.lewm_hold_after_crossing or args.lewm_mpc_after_crossing) and not args.evaluate_lewm:
        p.error('Crossing interventions require LeWM evaluation')
    if args.lewm_hold_after_crossing and args.lewm_mpc_after_crossing:
        p.error('Select one crossing intervention')
    if args.lewm_controller and not (
        args.evaluate_lewm or (args.lewm_train_manifest and args.lewm_controller in ('cem', 'servo', 'hybrid'))
    ):
        p.error('Select a LeWM checkpoint to evaluate or a planning controller to train')
    if args.lewm_opening_horizon < 0 or (args.lewm_opening_horizon and not args.lewm_train_manifest):
        p.error('--lewm-opening-horizon requires LeWM training')
    if args.lewm_antipodal_seeds and not args.evaluate_lewm:
        p.error('--lewm-antipodal-seeds requires LeWM evaluation')
    if args.lewm_ignore_drop_risk and not args.evaluate_lewm:
        p.error('--lewm-ignore-drop-risk requires --evaluate-lewm')
    if (args.lewm_predict_drop or args.lewm_plan_proposals or args.lewm_extra_experts) and not args.lewm_train_manifest:
        p.error('Drop risk, plan proposals, and extra expert collections require LeWM training')
    if args.lewm_train_manifest and args.lewm_predict_steps < max(args.lewm_horizon, args.lewm_opening_horizon):
        p.error('LeWM rollout supervision must cover the planning horizon')
    if args.population < 8 or any(value <= 0 for key, value in vars(args).items()
                                  if key not in ('seed', 'settling_steps', 'opening_horizon', 'lewm_opening_horizon')
                                  and type(value) is int):
        p.error('Positive budgets and population >= 8 required')
    if not 0 < args.success_target <= 1 or min(args.joint_residual_scale, args.imitation_weight) < 0:
        p.error('success-target must be in (0, 1] and residual scale and imitation weight must be nonnegative')
    if args.synergy_scale <= 0 or min(args.settling_steps, args.opening_horizon) < 0 or (args.settling_steps and not args.robust_planner):
        p.error('Positive synergy scale and a robust planner for optional settling steps are required')
    if args.local_fit and (args.population < 32 or args.joint_residual_scale <= 0):
        p.error('Local fitting requires the expanded interface and at least 32 candidates')
    if args.robust_planner and args.population < 16:
        p.error('Robust planner requires at least 16 candidates')
    if args.eval_angles:
        if not (args.evaluate or args.evaluate_lewm or args.planner_only):
            p.error('--eval-angles requires an evaluation mode')
        if any(abs(angle) > 180 for angle in args.eval_angles):
            p.error('Evaluation angles must lie between -180 and 180')
        if len(set(angle % 360 for angle in args.eval_angles)) != len(args.eval_angles):
            p.error('Evaluation angles must identify distinct orientations')
    if sum(bool(x) for x in (args.evaluate, args.evaluate_lewm, args.planner_only, args.lewm_train_manifest)) > 1:
        p.error('Select one evaluation or LeWM training mode')
    if args.lewm_train_manifest and (not args.rich or not args.joint_residual_scale or args.batch < 2
                                     or args.lewm_population < 4 or
                                     not (args.lewm_reference or args.lewm_smoke)):
        p.error('LeWM requires the expanded observation/action interface and a matched validation reference')
    if args.lewm_drop_cost < 0:
        p.error('Drop cost must be nonnegative')
    if args.evaluate_lewm and args.lewm_recovery_planning and not args.lewm_controller:
        p.error('Recovery-planning ablation requires an explicit LeWM controller')
    if (args.lewm_warm_start or args.lewm_recovery_training) and not args.lewm_train_manifest:
        p.error('Recovery training and warm starts require a LeWM training manifest')
    if args.collection_lewm_guide and (
        not args.collect_lewm or args.collection_split != 'train' or args.collection_recovery_manifest
        or any(step < 0 or step >= (HORIZON + (args.hold or 5) - 1) // (args.hold or 5)
               for step in args.collection_forks)
    ):
        p.error('A LeWM guide requires training collection with valid takeover decisions')
    if args.collect_lewm and (not args.planner_only or not args.initialize or not args.rich):
        p.error('LeWM collection requires --planner-only, --initialize and --rich')
    if args.collect_lewm and args.collection_split == 'validation' and args.extra_grasps:
        p.error('Validation collection uses the standard validation grasps')
    if args.collection_angles:
        if not args.collect_lewm or args.collection_split != 'train':
            p.error('--collection-angles requires expert training collection')
        if (any(abs(a) > 180 for a in args.collection_angles)
                or len(set(a % 360 for a in args.collection_angles)) != len(args.collection_angles)):
            p.error('Collection angles must identify distinct orientations within ±180 degrees')
    if args.collection_recovery_manifest and not args.collection_angles:
        p.error('--collection-recovery-manifest requires --collection-angles')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'settings.json').write_text(json.dumps(vars(args), default=str, indent=2))
    files = ('mpc_scaffold.py', 'env.py', 'lewm.py', 'lewm_training.py', 'lewm_library.py')
    for source in [Path(__file__), *(ROOT/'jepa_tactile/reorientation'/name for name in files)]:
        (args.output/source.name).write_bytes(source.read_bytes())
    process = None
    try:
        if args.lewm_mpc_after_crossing or not (args.evaluate or args.evaluate_lewm or args.lewm_train_manifest):
            if args.lewm_mpc_after_crossing:
                import torch
                physics = torch.load(args.evaluate_lewm, map_location='cpu', weights_only=True)['physics']
            else:
                physics = physics_config(args)
            ctx = mp.get_context('spawn')
            args.pipe, other = ctx.Pipe()
            process = ctx.Process(target=planner_worker, args=(other, physics, args.planner_width,
                                                              args.population, args.seed+1, args.planner_iterations,
                                                              args.robust_planner, args.adaptive_planner,
                                                              args.settling_steps, args.recovery_planner, args.local_fit,
                                                              args.correlated_commands, args.retention_planner))
            process.start()
            other.close()
            ready = args.pipe.recv()
            if ready != 'ready':
                raise RuntimeError(ready)
        app = start_sim()
        solve(args)
    finally:
        if process:
            if process.is_alive():
                args.pipe.send(None)
            process.join(10)
            if process.is_alive():
                process.terminate()


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)

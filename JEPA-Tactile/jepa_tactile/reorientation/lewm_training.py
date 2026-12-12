"""Offline-to-online training with a matched physical validation gate."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .lewm import LatentController, LegacyLeWM, LeWM, as_quat, sigreg
from .tactile_ppo import relative_rotvec

GRID = (15, -15, 30, -30, 45, -45, 60, -60, 90, -90, 120, -120, 150, -150, 180)
DENSE_GRID = tuple(range(-175, 181, 5))


def load_collection(paths, split, physics, hold):
    shards = []
    for path in paths:
        folder = Path(path)
        metadata = json.loads((folder / 'collection.json').read_text())
        if metadata['split'] != split or metadata['physics'] != physics or metadata['hold'] != hold:
            raise ValueError(f'Incompatible collection {folder}')
        count = 0
        for file in sorted(folder.glob('episodes-*.npz')):
            with np.load(file, allow_pickle=False) as arrays:
                shard = {k: arrays[k] for k in ('features', 'actions', 'valid', 'cases', 'success', 'dropped')}
                # Old collections used only expert actions or deliberately injected expert prefixes.
                # New mixed-policy collections explicitly identify which actions came from MPC.
                shard['teacher'] = (arrays['expert'] if metadata.get('policy_prefix')
                                    else shard['valid'])
            expected = (50+hold-1)//hold
            n = len(shard['cases'])
            if (shard['features'].shape != (n, expected+1, 99) or
                    shard['actions'].shape != (n, expected, 16) or
                    shard['valid'].shape != (n, expected) or
                    shard['teacher'].shape != (n, expected) or
                    np.any(shard['teacher'] & ~shard['valid']) or
                    not np.isfinite(shard['features']).all() or not np.isfinite(shard['actions']).all()):
                raise ValueError(f'Invalid sequence data in {file}')
            count += n
            shards.append(shard)
        if count != metadata['episodes']:
            raise ValueError(f'Incomplete collection {folder}: found {count} episodes')
    return {k: np.concatenate([s[k] for s in shards]) for k in shards[0]}


class Replay:
    def __init__(self, arrays, device, focus_from=None, balance_recovery=False):
        self.features = torch.as_tensor(arrays['features'], device=device)
        self.actions = torch.as_tensor(arrays['actions'], device=device)
        self.valid = torch.as_tensor(arrays['valid'], dtype=torch.bool, device=device)
        self.teacher = torch.as_tensor(arrays.get('teacher', arrays['valid']), dtype=torch.bool, device=device)
        self.success = torch.as_tensor(arrays['success'], dtype=torch.bool, device=device)
        self.drop = torch.as_tensor(arrays['dropped'], dtype=torch.bool, device=device)
        self.last_valid = self.valid.sum(1) - 1
        self.indices = self.valid.nonzero()
        self.openings = self.indices[self.indices[:, 1] < 5]
        self.focus = self.indices[self.indices[:, 0] >= focus_from] if focus_from is not None else None
        self.focus_openings = self.focus[self.focus[:, 1] < 5] if self.focus is not None else None
        self.recovery_groups = []
        if balance_recovery:
            episodes, steps = self.indices.unbind(-1)
            measured = self.features[episodes, steps]
            angle = measured[:, :3].norm(dim=-1).rad2deg() / 4
            speed = measured[:, 16:19].norm(dim=-1) / .2
            near_drop = self.drop[episodes] & (steps >= self.last_valid[episodes] - 2)
            # These states are rare in expert data but dominate the controller's observed failures.
            groups = ((angle >= 60, .20), ((angle <= 14) & (speed >= .35), .15), (near_drop, .10))
            self.recovery_groups = [(self.indices[mask], fraction) for mask, fraction in groups if mask.any()]

    def sample(self, batch, steps):
        # Oversample the first five commands, while retaining settled and late recovery states.
        device = self.indices.device
        def draw(indices, n):
            return indices[torch.randint(max(1, len(indices)), (n,), device=device)]

        focused = batch // 4 if self.focus is not None and len(self.focus) else 0
        recovery = [draw(indices, int(batch * fraction)) for indices, fraction in self.recovery_groups]
        ordinary = batch - focused - sum(map(len, recovery))
        opening_count = ordinary // 2 if len(self.openings) else 0
        starts = [draw(self.openings, opening_count), draw(self.indices, ordinary - opening_count), *recovery]
        if focused:
            focused_early = focused // 2 if len(self.focus_openings) else 0
            starts.extend((draw(self.focus_openings, focused_early), draw(self.focus, focused-focused_early)))
        episode, step = torch.cat(starts).unbind(-1)
        timesteps = self.actions.shape[1]
        future = (step[:, None] + torch.arange(steps, device=self.indices.device)).clamp_max(timesteps-1)
        return (self.features[episode, step], self.actions[episode[:, None], future],
                self.features[episode[:, None], future+1],
                self.valid[episode[:, None], future] &
                ((step[:, None] + torch.arange(steps, device=self.indices.device)) < timesteps),
                self.features[episode, -1], self.success[episode], self.drop[episode],
                self.drop[episode, None] & (future == self.last_valid[episode, None]),
                self.teacher[episode, step], self.teacher[episode[:, None], future])


class Learner:
    def __init__(self, replay, predict_drop=False, plan_steps=0):
        device = replay.features.device
        self.model = LeWM(predict_drop=predict_drop, plan_steps=plan_steps).to(device)
        observations = replay.features[:, :-1][replay.valid]
        self.model.center.copy_(observations.mean(0))
        self.model.scale.copy_(observations.std(0).clamp_min(.05))
        world_parameters = list(self.model.encoder.parameters()) + list(self.model.predictor.parameters())
        if predict_drop:
            world_parameters.extend(self.model.drop_head.parameters())
        self.world_opt = torch.optim.AdamW(world_parameters, lr=3e-4)
        proposal_parameters = list(self.model.proposal.parameters())
        if plan_steps:
            proposal_parameters.extend(self.model.plan_proposal.parameters())
        self.head_opt = torch.optim.AdamW(proposal_parameters, lr=3e-4)

    def update(self, batch, imitation_mask=None):
        model = self.model
        before, action, after, mask, end, success, drop, first_drop, teacher, teacher_sequence = batch
        z = model.encode(before)
        target = model.encode(after)
        predicted = z
        predicted_states = []
        risk_logits = []
        for step in range(action.shape[1]):
            if model.drop_head is None:
                predicted = model.advance(predicted, action[:, step])
            else:
                predicted, logits = model.advance(predicted, action[:, step], with_risk=True)
                risk_logits.append(logits)
            predicted_states.append(predicted)
        predicted = torch.stack(predicted_states, dim=1)
        valid_count = mask.sum().clamp_min(1)
        latent_error = (predicted[..., :model.width] - target[..., :model.width]).square().mean(-1)
        prediction = (latent_error * mask).sum() / valid_count
        regularizer = sigreg(torch.cat((z[..., :model.width], target[:, 0, :model.width])))

        # Scale the smooth chord loss at the task's five-degree acceptance radius.
        # Sign alignment gives the same loss for either quaternion representation.
        pred_q, pred_xyz = model.pose(predicted).split((4, 3), -1)
        q, xyz = model.pose(target).split((4, 3), -1)
        q = torch.where((q * pred_q).sum(-1, keepdim=True) < 0, -q, q)
        rotation_error = (q - pred_q).square().sum(-1) * (2 / (5 * torch.pi / 180))**2
        orientation = (((1 + rotation_error).sqrt() - 1) * mask).sum() / valid_count
        # Five millimeters of displacement corresponds to .25 in stored units.
        xyz_error = F.smooth_l1_loss(pred_xyz / .25, xyz / .25, reduction='none').sum(-1)
        displacement = (xyz_error * mask).sum() / valid_count
        risk = z.new_zeros(())
        if risk_logits:
            risk_step = F.binary_cross_entropy_with_logits(
                torch.stack(risk_logits, dim=1), first_drop.float(),
                pos_weight=z.new_tensor(model.DROP_POS_WEIGHT), reduction='none')
            risk = (risk_step * mask).sum() / valid_count
        self.world_opt.zero_grad(set_to_none=True)
        (prediction + .2 * regularizer + orientation + displacement + risk).backward()
        torch.nn.utils.clip_grad_norm_(self.world_opt.param_groups[0]['params'], 5)
        self.world_opt.step()

        # Keep the requested goal on all successful expert/self trajectories.
        # Only retained failures are useful as hindsight behavior examples.
        hindsight = relative_rotvec(as_quat(before[:, 3:6]/4), as_quat(end[:, 3:6]/4))
        task = before.clone()
        task[:, :3] = torch.where(success[:, None], before[:, :3], 4 * hindsight)
        output = model.propose(z.detach(), task)
        scale = model.command_scale(task)
        error = F.smooth_l1_loss((output - action[:, 0]) / scale,
                                 torch.zeros_like(output), reduction='none', beta=.25).mean(-1)
        imitate = ~drop & teacher
        if imitation_mask is not None:
            imitate &= imitation_mask
        bc = (error * imitate).sum() / imitate.sum().clamp_min(1)
        plan_loss = z.new_zeros(())
        if model.plan_proposal is not None:
            plans = model.propose_plans(before, action.shape[1])
            sequence_error = ((plans - action[:, None]) / scale[:, None, None]).abs().mean(-1)
            plan_mask = mask & teacher_sequence
            sequence_error = ((sequence_error * plan_mask[:, None]).sum(-1) /
                              plan_mask.sum(-1, keepdim=True).clamp_min(1))
            # Let the best matching plan learn each example. A small shared loss
            # gives every branch gradients while the different modes specialize.
            error = sequence_error.amin(-1) + .05 * sequence_error.mean(-1)
            plan_rows = imitate & success & (before[:, :3].norm(dim=-1) > 4 * torch.pi / 9)
            plan_loss = (error * plan_rows).sum() / plan_rows.sum().clamp_min(1)
        self.head_opt.zero_grad(set_to_none=True)
        (bc + plan_loss).backward()
        self.head_opt.step()
        losses = [prediction.detach(), regularizer.detach(), orientation.detach(), bc.detach()]
        if model.drop_head is not None:
            losses.append(risk.detach())
        if model.plan_proposal is not None:
            losses.append(plan_loss.detach())
        return torch.stack(losses)


def save_checkpoint(path, model, physics, hold, iteration, round_type, args):
    path = Path(path)
    torch.save(dict(format_version=2, model=model.state_dict(), physics=physics, hold=hold, iteration=iteration,
                    round_type=round_type, population=args.lewm_population, horizon=args.lewm_horizon,
                    iterations=args.lewm_iterations, opening_horizon=args.lewm_opening_horizon,
                    controller_mode=args.lewm_controller or 'cem', plan_steps=model.plan_steps,
                    recovery_planning=args.lewm_recovery_planning, drop_cost=args.lewm_drop_cost),
               path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)


def load_controller(path, device):
    record = torch.load(path, map_location=device, weights_only=True)
    version = record.get('format_version', 1)
    if version == 1:
        from .lewm import LegacyLatentController
        model, controller = LegacyLeWM(), LegacyLatentController
    elif version == 2:
        model = LeWM(predict_drop='drop_head.0.weight' in record['model'], plan_steps=record.get('plan_steps', 0))
        controller = LatentController
        if any(key.startswith('expert_library.') for key in record['model']):
            from .lewm_library import restore_expert_library
            restore_expert_library(model, record['model'])
    else:
        raise ValueError(f'Unsupported LeWM checkpoint version {version}')
    model = model.to(device)
    model.load_state_dict(record['model'])
    settings = dict(mode=record.get('controller_mode', 'cem'),
                    opening_horizon=record.get('opening_horizon', 0),
                    episode_decisions=(50+record['hold']-1)//record['hold'],
                    recovery_planning=record.get('recovery_planning', False),
                    drop_cost=record.get('drop_cost', 5.)) if version == 2 else {}
    return controller(model.eval(), record['horizon'], record['population'], record['iterations'], **settings), record


def train(args, config, device, groups, env_count, episode, evaluate, report, rng):
    base_paths = json.loads(args.lewm_train_manifest.read_text())
    train_paths = base_paths + [str(p) for p in args.lewm_extra_experts]
    if len({Path(path).resolve() for path in train_paths}) != len(train_paths):
        raise ValueError('Duplicate expert collection')
    (args.output/'expert-manifest.json').write_text(json.dumps(train_paths, indent=2))
    expert_arrays = load_collection(train_paths, 'train', config, args.hold)
    if not set(expert_arrays['cases'][:, 0]).issubset(groups['train']):
        raise ValueError('Non-training grasp ID found in expert replay')
    n = len(expert_arrays['cases'])
    focus_from = None
    if args.lewm_extra_experts:
        added = sum(json.loads((p/'collection.json').read_text())['episodes'] for p in args.lewm_extra_experts)
        focus_from = n - added
        report(stage='lewm_targeted_experts', episodes=added, additional_expert_minibatch_fraction=.25)
    expert = Replay(expert_arrays, device, focus_from=focus_from, balance_recovery=args.lewm_recovery_training)
    report(stage='lewm_imitation_labels', teacher_decisions=int(expert.teacher.sum()),
           policy_prefix_decisions=int((expert.valid & ~expert.teacher).sum()))
    intervention = None
    if args.lewm_interventions:
        alternatives = load_collection(args.lewm_interventions, 'intervention', config, args.hold)
        if not set(alternatives['cases'][:, 0]).issubset(groups['train']):
            raise ValueError('Non-training grasp ID found in intervention replay')
        intervention = Replay(alternatives, device, balance_recovery=args.lewm_recovery_training)
        report(stage='lewm_interventions', episodes=len(alternatives['cases']),
               transitions=len(intervention.indices), paths=[str(p) for p in args.lewm_interventions])
    learner = Learner(expert, predict_drop=args.lewm_predict_drop,
                      plan_steps=args.lewm_predict_steps if args.lewm_plan_proposals else 0)
    model = learner.model
    if args.lewm_warm_start:
        source = torch.load(args.lewm_warm_start, map_location='cpu', weights_only=True)
        if source.get('format_version') != 2 or source['physics'] != config or source['hold'] != args.hold:
            raise ValueError('Warm-start checkpoint physics and control interval must match')
        shared = {key: value for key, value in source['model'].items()
                  if key in model.state_dict() and model.state_dict()[key].shape == value.shape}
        missing, _ = model.load_state_dict(shared, strict=False)
        if any(not key.startswith(('plan_proposal.', 'drop_head.')) for key in missing):
            raise ValueError(f'Warm-start checkpoint lacks shared LeWM weights: {missing}')
        report(stage='lewm_warm_start', weights=len(shared), initialized_heads=missing,
               checkpoint_sha256=hashlib.sha256(args.lewm_warm_start.read_bytes()).hexdigest())
    if args.lewm_expert_plans:
        from .lewm_library import attach_expert_library
        library = attach_expert_library(model, expert)
        report(stage='lewm_plan_library', successful_expert_episodes=len(library.commands))
    actor = LatentController(model, args.lewm_horizon, args.lewm_population, args.lewm_iterations,
                             args.lewm_controller or 'cem', args.lewm_opening_horizon,
                             episode_decisions=expert.actions.shape[1],
                             recovery_planning=args.lewm_recovery_planning, drop_cost=args.lewm_drop_cost)
    if args.lewm_smoke:
        baseline = None
        angles, repeats = (15, -30, 90, 180), 1
    else:
        reference = load_collection([args.lewm_reference], 'validation', config, args.hold)
        repeats, rem = divmod(len(reference['cases']), len(groups['validation'])*len(GRID))
        expected = [(g, a) for g in groups['validation'] for a in GRID for _ in range(repeats)]
        if rem or not repeats or not np.array_equal(reference['cases'], expected):
            raise ValueError('MPC validation reference does not cover the complete matched grid')
        angles = GRID
        baseline = {str(a): float(reference['success'][reference['cases'][:, 1]==a].mean()) for a in GRID}
    report(stage='lewm_dataset', expert_episodes=n, expert_transitions=len(expert.indices),
           mpc_per_goal=baseline)
    # Smoke validates collection format, update paths and real simulation execution only.
    own_arrays = {}
    own = None
    best = (-1., -1.)
    accepted = False
    handoff_round = None
    missed_goals = GRID
    rounds = args.lewm_offline_rounds + args.lewm_online_rounds
    for iteration in range(1, rounds+1):
        if iteration > args.lewm_offline_rounds and not accepted:
            break
        phase = 'self' if accepted else 'offline'
        if accepted and iteration - handoff_round > args.lewm_online_rounds:
            break
        if accepted:
            new_rollouts = []
            for _ in range(args.lewm_rollout_batches):
                ids = rng.choice(groups['train'], size=env_count)
                goals = rng.uniform(-180, 180, size=env_count)
                goals[::2] = rng.choice(missed_goals, size=len(goals[::2]))
                trace = {}
                _, valid, sources, error, dropped = episode(ids, goals, actor=actor, trace=trace)
                if sources.any():
                    raise RuntimeError('MPC command found in self-collected replay')
                seen = {key: np.stack(trace[key], axis=1) for key in ('features', 'actions')}
                seen.update(valid=valid.T.cpu().numpy(), cases=np.stack((ids, goals), axis=1),
                            success=((error<=5)&~dropped).cpu().numpy(), dropped=dropped.cpu().numpy())
                new_rollouts.append(seen)
            seen = {key: np.concatenate([batch[key] for batch in new_rollouts]) for key in new_rollouts[0]}
            own_arrays = {key: np.concatenate((own_arrays.get(key, value[:0]), value))[-12000:]
                          for key, value in seen.items()}
            dest = args.output/f'self-{iteration:04d}.npz'
            with dest.with_suffix('.tmp').open('wb') as handle:
                np.savez_compressed(handle, **seen)
            dest.with_suffix('.tmp').replace(dest)
            own = Replay(own_arrays, device, balance_recovery=args.lewm_recovery_training)
        loss = torch.zeros(4 + args.lewm_predict_drop + args.lewm_plan_proposals, device=device)
        for _ in range(args.lewm_updates):
            steps = args.lewm_predict_steps
            alternate_n = args.batch // 3 if intervention is not None else 0
            remaining = args.batch - alternate_n
            own_n = remaining // 2 if own is not None else 0
            samples = [expert.sample(remaining - own_n, steps)]
            if own_n:
                samples.append(own.sample(own_n, steps))
            if alternate_n:
                samples.append(intervention.sample(alternate_n, steps))
            batch = samples[0] if len(samples) == 1 else tuple(torch.cat(v) for v in zip(*samples))
            # Perturbed commands identify physical responses. They have no expert policy label.
            imitate = torch.arange(args.batch, device=device) < remaining if alternate_n else None
            loss += learner.update(batch, imitation_mask=imitate)
        summary, _ = evaluate(actor, 'validation', goals=angles, repeats=repeats)
        rates = summary['per_goal']
        gate = baseline is not None and (
            summary["success"] >= float(np.mean(list(baseline.values()))) - .05 and
            all(rates[k] >= baseline[k] - .15 for k in baseline))
        report(stage='lewm_validation', phase=phase, iteration=iteration,
               expert_episodes=n, own_episodes=len(own_arrays.get('cases', [])),
               loss=(loss / args.lewm_updates).tolist(), gate=gate, **summary)
        save_checkpoint(args.output/'latest-lewm.pt', model, config, args.hold, iteration, phase, args)
        score = (min(rates.values()), summary['success'])
        if score > best:
            best = score
            save_checkpoint(args.output/'best-lewm.pt', model, config, args.hold, iteration, phase, args)
        if not accepted and gate:
            accepted = True
            handoff_round = iteration
            report(stage='lewm_handoff', iteration=iteration, mpc_baseline=baseline)
        if phase == 'self' and score[0] == 1:
            report(stage='lewm_validation_target', iteration=iteration)
            dense, _ = evaluate(actor, 'validation', goals=DENSE_GRID, repeats=repeats)
            missed_goals = tuple(angle for angle in DENSE_GRID if dense['per_goal'][str(angle)] < 1)
            report(stage='lewm_dense_validation', iteration=iteration, missed_goals=missed_goals, **dense)
            if missed_goals:
                continue
            summary, outcomes = evaluate(actor, 'test', goals=DENSE_GRID)
            digest = hashlib.sha256((args.output/'latest-lewm.pt').read_bytes()).hexdigest()
            (args.output/'evaluation.json').write_text(json.dumps(
                dict(summary=summary, episodes=outcomes, checkpoint_sha256=digest), indent=2))
            report(stage='lewm_test', **summary)
            break
    report(stage='lewm_finished', handoff=accepted, best_validation_worst_goal=best[0],
           best_validation_success=best[1])

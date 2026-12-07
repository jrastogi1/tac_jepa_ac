"""Measure a LeWM checkpoint on recorded commands from a separate validation collection."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jepa_tactile.reorientation.lewm import as_quat
from jepa_tactile.reorientation.lewm_training import load_collection, load_controller
from jepa_tactile.reorientation.tactile_ppo import quaternion_multiply, relative_rotvec


def degrees_between(a, b):
    return relative_rotvec(a, b).norm(dim=-1).rad2deg()


def summarize(values, steps):
    groups = {'all': torch.ones_like(steps, dtype=torch.bool),
              'opening': steps == 0, 'steps_1_to_7': (steps >= 1) & (steps <= 7),
              'steps_8_onward': steps >= 8}
    return {label: {'count': int(mask.sum()), **{
        key: float(value[mask].double().mean()) for key, value in values.items()
    }} for label, mask in groups.items() if mask.any()}


def compare_openings(model, features, actions, valid, poses, grasps, angles, horizons):
    """Rank previously executed candidate sequences from the same bank grasp."""
    partitions = [torch.where(grasps == grasp)[0] for grasp in grasps.unique()]
    reset_errors = {'orientation_deg': [], 'position_mm': [], 'joint_rms_deg': []}
    for ids in partitions:
        i, j = torch.triu_indices(len(ids), len(ids), offset=1, device=ids.device)
        a, b = features[ids[i], 0], features[ids[j], 0]
        reset_errors['orientation_deg'].append(degrees_between(a[:, 6:10], b[:, 6:10]))
        reset_errors['position_mm'].append((a[:, 84:87] - b[:, 84:87]).norm(dim=-1) * 20)
        reset_errors['joint_rms_deg'].append((a[:, 19:35] - b[:, 19:35]).square().mean(-1).sqrt().rad2deg())
    reset = {}
    for key, parts in reset_errors.items():
        values = torch.cat(parts)
        if len(values):
            reset[key] = {'mean': float(values.mean()), 'max': float(values.max()), 'pairs': len(values)}

    results = {}
    for horizon in horizons:
        best_errors, selected_errors, random_errors, query_angles = [], [], [], []
        comparisons, concordant, ordered, candidates_scored = 0, 0., 0, 0
        for ids in partitions:
            candidates = ids[valid[ids, :horizon + 1].all(-1)]
            if len(candidates) < 2:
                continue
            # Each query starts from its own observed reset. The measured candidate endpoints
            # are relative to their respective resets, all restored from the same bank grasp.
            start, count = features[ids, 0], len(candidates)
            target = quaternion_multiply(as_quat(start[:, :3]/4), poses[ids, 0])[:, None]
            latent = model.encode(start)[:, None].expand(-1, count, -1)
            for k in range(horizon):
                commands = actions[candidates, k][None].expand(len(ids), -1, -1)
                latent = model.advance(latent, commands)
            predicted = degrees_between(model.pose(latent)[..., :4], target)
            measured = degrees_between(poses[candidates, horizon][None], target)
            chosen = predicted.argmin(-1)
            selected_errors.append(measured.gather(1, chosen[:, None]).squeeze(1))
            best_errors.append(measured.min(-1).values)
            random_errors.append(measured.mean(-1))
            query_angles.append(angles[ids])
            candidates_scored += measured.numel()
            i, j = torch.triu_indices(count, count, offset=1, device=ids.device)
            predicted_diff = predicted[:, i] - predicted[:, j]
            measured_diff = measured[:, i] - measured[:, j]
            ordered_mask = measured_diff.abs() > 1  # ignore near-ties in directional agreement
            product = predicted_diff * measured_diff
            concordant += float(((product > 0) & ordered_mask).sum()) + .5 * float(((product == 0) & ordered_mask).sum())
            ordered += int(ordered_mask.sum())
            comparisons += measured_diff.numel()
        if best_errors:
            best = torch.cat(best_errors)
            selected = torch.cat(selected_errors)
            random = torch.cat(random_errors)
            goals = torch.cat(query_angles)
            by_angle = {}
            for goal in goals.unique():
                mask = goals == goal
                by_angle[str(int(goal))] = dict(
                    queries=int(mask.sum()), with_candidate_within_5deg=int((best[mask] <= 5).sum()),
                    selected_within_5deg=int((selected[mask] <= 5).sum()))
            results[str(horizon)] = {
                'candidate_availability_by_angle': by_angle,
                'queries': len(best), 'candidate_scores': candidates_scored, 'pairwise_comparisons': comparisons,
                'pairs_separated_by_over_1deg': ordered, 'agreement_on_those_pairs': concordant / ordered if ordered else None,
                'oracle_endpoint_error_deg': float(best.mean()), 'selected_endpoint_error_deg': float(selected.mean()),
                'random_endpoint_error_deg': float(random.mean()), 'selected_regret_deg': float((selected-best).mean()),
                'random_regret_deg': float((random-best).mean()),
            }
    return {'reset_variation_within_grasp': reset, 'orientation_ranking_by_horizon': results}


@torch.inference_mode()
def measure(model, data, horizons, batch_size, device):
    features = torch.as_tensor(data['features'], device=device)
    actions = torch.as_tensor(data['actions'], device=device)
    valid = torch.as_tensor(data['valid'], device=device, dtype=torch.bool)
    poses = as_quat(features[..., 3:6] / 4)
    episodes, steps = valid.nonzero(as_tuple=True)
    direct = []
    proposal = []
    persistence = []
    for ei, si in zip(episodes.split(batch_size), steps.split(batch_size)):
        obs = features[ei, si]
        z = model.encode(obs)
        direct.append(degrees_between(model.pose(z)[..., :4], poses[ei, si]))
        command = actions[ei, si]
        proposal.append((model.propose(z, obs) - command).abs().mean(-1))
        prior = obs[..., 67:67+model.actions]
        persistence.append((prior - command).abs().mean(-1))
    observed = summarize({
        'observed_pose_error_deg': torch.cat(direct),
        'proposed_command_mae': torch.cat(proposal),
        'previous_command_mae': torch.cat(persistence),
    }, steps)

    rollouts = {}
    for horizon in horizons:
        complete = valid.unfold(1, horizon, 1).all(-1)
        # Permute intact action sequences among episodes at the same start time.
        # This preserves temporal correlation and matches opening/settling distributions.
        matched = torch.zeros_like(complete, dtype=torch.long)
        random = torch.Generator().manual_seed(0)
        for t in range(complete.shape[1]):
            ids = complete[:, t].nonzero().flatten()
            if len(ids) > 1:
                order = ids[torch.randperm(len(ids), generator=random).to(device)]
                matched[order, t] = order.roll(1)
            elif len(ids):
                matched[ids, t] = ids
        episodes, steps = complete.nonzero(as_tuple=True)
        prediction, shuffle, hold, displacement = [], [], [], []
        for ei, si in zip(episodes.split(batch_size), steps.split(batch_size)):
            latent = model.encode(features[ei, si])
            alternate = latent
            other = matched[ei, si]
            for k in range(horizon):
                latent = model.advance(latent, actions[ei, si+k])
                alternate = model.advance(alternate, actions[other, si+k])
            prediction_pose = model.pose(latent)
            target = poses[ei, si+horizon]
            prediction.append(degrees_between(prediction_pose[..., :4], target))
            shuffle.append(degrees_between(model.pose(alternate)[..., :4], target))
            hold.append(degrees_between(poses[ei, si], target))
            # The replay scales displacement, in meters, by 50.
            delta = prediction_pose[..., 4:] - features[ei, si+horizon, 10:13]
            displacement.append(20 * delta.norm(dim=-1))
        rollouts[str(horizon)] = summarize({
            'predicted_pose_error_deg': torch.cat(prediction),
            'shuffled_command_pose_error_deg': torch.cat(shuffle),
            'hold_pose_error_deg': torch.cat(hold),
            'displacement_error_mm': torch.cat(displacement),
        }, steps)
    grasps, angles = torch.as_tensor(data['cases'], device=device).T
    return {'observed': observed, 'recorded_rollouts': rollouts,
            'opening_candidates': compare_openings(model, features, actions, valid, poses, grasps, angles, horizons)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('validation_collection', type=Path)
    parser.add_argument('--horizons', nargs='+', type=int, default=[1, 5])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    # Checkpoints are atomically replaced during fitting. Hash and load the same file.
    with args.checkpoint.open('rb') as checkpoint:
        digest = hashlib.sha256(checkpoint.read()).hexdigest()
        checkpoint.seek(0)
        controller, record = load_controller(checkpoint, args.device)
    data = load_collection([args.validation_collection], 'validation', record['physics'], record['hold'])
    if args.batch_size < 1 or any(h < 1 or h > data['actions'].shape[1] for h in args.horizons):
        parser.error('Batch size must be positive and horizons must fit within an episode')
    measurements = measure(controller.model, data, args.horizons, args.batch_size, args.device)
    report = json.dumps({
        'checkpoint': str(args.checkpoint),
        'checkpoint_sha256': digest, 'checkpoint_iteration': record['iteration'],
        'validation_collection': str(args.validation_collection),
        'episodes': len(data['features']),
        **measurements,
    }, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + '\n')


if __name__ == '__main__':
    main()

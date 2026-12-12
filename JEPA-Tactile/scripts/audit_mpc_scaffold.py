"""Independently score saved physical reorientation trajectories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def audit(folder, checkpoint=None, proposal=None):
    with np.load(folder/'rollouts.npz') as file:
        cases, initial, states, target, actions = (file[key] for key in
            ('cases', 'initial', 'states', 'target', 'actions'))
    report = json.loads((folder/'evaluation.json').read_text())
    summary = report['summary']
    settings = json.loads((folder/'settings.json').read_text())
    groups = json.loads((Path(__file__).resolve().parents[1]/
                         'runs/reorientation-progress-v1/protocol.json').read_text())['grasp_groups']
    goals = summary.get('angles') or settings.get('eval_angles') or (15, -15, 30, -30)
    expected = [(g, a) for g in groups[summary['split']] for a in goals
                for _ in range(summary.get('repeats', settings['repeats']))]
    np.testing.assert_array_equal(cases, expected)
    if states.shape != (len(cases), 50, 13) or not np.isfinite(states).all():
        raise ValueError('Incomplete or nonfinite physics state history')
    if not np.isfinite(actions).all() or np.abs(actions).max() > 1.000001:
        raise ValueError('Invalid hand command')
    def rotation(q):
        return Rotation.from_quat(q[..., [1, 2, 3, 0]])
    requested = Rotation.from_euler('y', cases[:, 1], degrees=True) * rotation(initial[:, 3:7])
    target_error = np.rad2deg((rotation(target) * requested.inv()).magnitude())
    np.testing.assert_allclose(target_error, 0, atol=.001)
    errors = np.rad2deg((rotation(states[:, -1, 3:7]) * requested.inv()).magnitude())
    displacement = np.linalg.norm(states[:, :, :3] - initial[:, None, :3], axis=-1)
    drops = displacement.max(1) >= .1
    retained = (displacement < .1).cumprod(1, dtype=bool)
    step_rotation = rotation(states[:, :, 3:7].reshape(-1, 4))
    step_target = Rotation.from_quat(np.repeat(requested.as_quat(), states.shape[1], axis=0))
    step_errors = np.rad2deg((step_rotation * step_target.inv()).magnitude()).reshape(displacement.shape)
    aligned = (step_errors <= 5) & retained
    reset_aligned = np.abs(cases[:, 1]) <= 5
    acquired = reset_aligned | aligned.any(1)
    lost_alignment = acquired & ~drops & (errors > 5)
    closest = np.min(np.where(retained, step_errors, np.inf), axis=1)
    closest = np.minimum(closest, np.abs(cases[:, 1]))
    first_alignment_step = np.where(reset_aligned, 0, aligned.argmax(1) + 1)
    success = (errors <= 5) & ~drops
    np.testing.assert_array_equal(drops, [e['dropped'] for e in report['episodes']])
    np.testing.assert_array_equal(success, [e['success'] for e in report['episodes']])
    np.testing.assert_allclose(errors, [e['error'] for e in report['episodes']], atol=.07)
    np.testing.assert_allclose(success.mean(), summary['success'])
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest() if checkpoint else None
    if digest != report['checkpoint_sha256']:
        raise ValueError('Checkpoint hash differs from evaluation')
    proposal_digest = hashlib.sha256(proposal.read_bytes()).hexdigest() if proposal else None
    if proposal and proposal_digest != report.get('proposal_sha256'):
        raise ValueError('Proposal hash differs from evaluation')
    per_goal = {}
    for angle in goals:
        selected = cases[:, 1] == angle
        per_goal[str(angle)] = dict(
            successes=int(success[selected].sum()), episodes=int(selected.sum()),
            drops=int(drops[selected].sum()), mean_error=float(errors[selected].mean()),
            median_error=float(np.median(errors[selected])), min_error=float(errors[selected].min()),
            acquired=int(acquired[selected].sum()), lost_alignment=int(lost_alignment[selected].sum()),
            mean_closest_error=float(closest[selected].mean()),
            median_first_alignment_step=(float(np.median(first_alignment_step[selected & acquired]))
                                         if acquired[selected].any() else None))
        np.testing.assert_allclose(success[selected].mean(), summary['per_goal'][str(angle)])
    return dict(split=summary['split'], checkpoint_sha256=digest, proposal_sha256=proposal_digest, episodes=len(cases),
                successes=int(success.sum()), drops=int(drops.sum()), mean_error=float(errors.mean()),
                median_error=float(np.median(errors)), acquired=int(acquired.sum()),
                lost_alignment=int(lost_alignment.sum()), per_goal=per_goal)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('checkpoint', type=Path, nargs='?')
    parser.add_argument('--proposal', type=Path, help='Verify the policy used to seed the planner')
    args = parser.parse_args()
    print(json.dumps(audit(args.folder, args.checkpoint, args.proposal), indent=2))

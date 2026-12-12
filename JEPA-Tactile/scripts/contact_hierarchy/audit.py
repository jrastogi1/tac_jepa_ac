"""Exercise the probability, return and orientation conventions on CPU."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import softplus

from jepa_tactile.reorientation.poise import gae
from jepa_tactile.reorientation.tactile_ppo import quaternion_error, relative_rotvec


def timeout_gae(reward, value, transition_value, terminated, episode_boundary, gamma=.99, lam=.95):
    """Bootstraps from pre-reset observations and stops traces at episode boundaries."""
    delta = reward + gamma * transition_value * (~terminated) - value
    advantage = torch.empty_like(delta)
    trace = torch.zeros_like(delta[-1])
    for step in range(len(delta) - 1, -1, -1):
        trace = delta[step] + gamma * lam * (~episode_boundary[step]) * trace
        advantage[step] = trace
    return advantage, advantage + value


def audit():
    dtype = torch.float64
    raw = torch.tensor([-100., -2., 0., 2., 100.], dtype=dtype)
    old = torch.distributions.Normal(0., 1.)
    new = torch.distributions.Normal(.1, 1.)
    log_jacobian = 2 * (torch.log(raw.new_tensor(2.)) - raw - softplus(-2 * raw))
    raw_ratio = new.log_prob(raw) - old.log_prob(raw)
    squashed_ratio = (new.log_prob(raw) - log_jacobian) - (old.log_prob(raw) - log_jacobian)
    torch.testing.assert_close(raw_ratio, squashed_ratio, atol=1e-11, rtol=0)

    reward = torch.tensor([[0., 0.], [1., 1.], [100., 100.]], dtype=dtype)
    value = torch.zeros_like(reward)
    transition_value = torch.tensor([[0., 0.], [10., 10.], [0., 0.]], dtype=dtype)
    terminated = torch.tensor([[False, False], [False, True], [False, False]])
    boundary = torch.tensor([[False, False], [True, True], [False, False]])
    adv, returns = timeout_gae(reward, value, transition_value, terminated, boundary, gamma=.9, lam=.5)
    torch.testing.assert_close(adv, torch.tensor([[4.5, .45], [10., 1.], [100., 100.]], dtype=dtype))
    torch.testing.assert_close(adv, returns)
    legacy_adv, _ = gae(reward, boundary, value, value[-1], gamma=.9, lam=.5)
    torch.testing.assert_close(legacy_adv[1], torch.ones(2, dtype=dtype))

    angle = torch.arange(0., 726., dtype=dtype)
    half = angle.deg2rad() / 2
    q = torch.stack((half.cos(), torch.zeros_like(half), half.sin(), torch.zeros_like(half)), dim=-1)
    flipped = q.clone()
    flipped[::2] *= -1
    forward = relative_rotvec(flipped[:-1], flipped[1:]).rad2deg()
    reverse = relative_rotvec(flipped[1:], flipped[:-1]).rad2deg()
    torch.testing.assert_close(forward[:, 1], torch.ones_like(angle[1:]))
    torch.testing.assert_close(reverse[:, 1], -torch.ones_like(angle[1:]))
    torch.testing.assert_close(forward[:, (0, 2)], torch.zeros_like(forward[:, (0, 2)]))
    torch.testing.assert_close(quaternion_error(q, flipped), torch.zeros_like(angle), atol=1e-5, rtol=0)
    torch.testing.assert_close(quaternion_error(q[179], q[181]), angle.new_tensor(2.))
    return {
        'squashed_action_log_ratio_max_difference': abs(raw_ratio - squashed_ratio).max().item(),
        'raw_tanh_saturation_cases_tested': raw.tolist(),
        'legacy_boundary_advantages': legacy_adv[1].tolist(),
        'timeout_aware_boundary_advantages': adv[1].tolist(),
        'signed_forward_degrees': forward[:, 1].sum().item(),
        'signed_reverse_degrees': reverse[:, 1].sum().item(),
        'quaternion_sign_max_error_degrees': quaternion_error(q, flipped).max().item(),
        'across_180_error_degrees': quaternion_error(q[179], q[181]).item(),
        'notes': [
            'Legacy raw Normal entropy is an exploration proxy.',
            'External time limits bootstrap at the final observation before reset.',
            'An intrinsic finite-horizon task deadline can be a true termination.',
            'Synthetic checks do not validate contact dynamics or skill training.',
        ],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.dumps(audit(), indent=2, allow_nan=False) + '\n'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report)
    print(report, end='')

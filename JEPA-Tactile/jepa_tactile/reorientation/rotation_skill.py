"""Privileged rotation skill targets, rewards, and curriculum."""
import torch

from .tactile_ppo import goal_quaternion, relative_rotvec

STAGES = (15, 30, 60, 90, 120, 150, 180)


def target_quaternion(quaternion, angle):
    angle = angle.to(quaternion)
    axis = angle.new_zeros((len(angle), 3))
    axis[:, 1] = angle / 30
    return goal_quaternion(quaternion, axis)


def sample_goals(count, stage, rng, device):
    """Rehearse every earlier exact target while focusing on the current frontier."""
    exposed = torch.tensor(STAGES[:stage+1], dtype=torch.float32, device=device)
    old = torch.randint(len(exposed), (count,), generator=rng, device=device)
    frontier = torch.rand(count, generator=rng, device=device) < .7
    angle = torch.where(frontier, exposed[-1], exposed[old])
    sign = torch.where(torch.rand(count, generator=rng, device=device) < .5, -1., 1.)
    return angle * sign


def reward(previous_error, error, reached, dropped):
    """Signed angular progress with time cost, one completion bonus and one drop penalty."""
    return (.12 * (previous_error-error) - .02 - .12 * error / 180
            + 12. * reached - 16. * dropped)


def gate(stage, rows):
    angle = STAGES[stage]
    threshold = .90 if angle >= 90 else .70
    field = 'reach5' if angle >= 90 else 'reach10'
    requested = [angle] if angle == 180 else [angle, -angle]
    rates = []
    for a in requested:
        values = [row[field] for row in rows if row['angle'] == a]
        if not values:
            raise ValueError(f'Missing validation target {a}')
        rates.append(sum(values)/len(values))
    return min(rates) >= threshold, min(rates)


def canonical(q):
    return torch.where(q[..., :1]<0,-q,q)

def observe(env, fingertip, last_command, state, target):
    hand, joint_ids = env.hand.data, env.ids
    tip = hand.body_state_w[:,fingertip]
    tip_delta = tip[:,:,:3]-env.scene.env_origins[:,None]-state[:,None,:3]
    features = (canonical(state[:,3:7]),canonical(target),
                relative_rotvec(state[:,3:7],target),10*state[:,:3],
                3*state[:,7:10],.3*state[:,10:13],
                hand.joint_pos[:,joint_ids],.2*hand.joint_vel[:,joint_ids],env.targets,
                (10*tip_delta).flatten(1),canonical(tip[:,:,3:7]).flatten(1),
                (.25*tip[:,:,7:13]).flatten(1),last_command)
    return torch.cat(features,dim=-1)


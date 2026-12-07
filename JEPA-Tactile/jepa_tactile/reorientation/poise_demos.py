"""Convert archived, successful MPC rollouts to POISE observation and action pairs."""
import json
from pathlib import Path

import numpy as np
import torch

from .lewm import as_quat
from .poise import task_goal
from .tactile_ppo import quaternion_multiply, relative_rotvec


def convert(manifest, allowed_grasps, env, step_scale, seed, limit=2304):
    from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse

    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(6)]
    folders = json.loads(manifest.read_text())
    for folder in folders:
        directory = Path(folder)
        metadata = json.loads((directory/'collection.json').read_text())
        physical = {k: v for k, v in metadata['physics'].items()
                    if k not in ('action_scale', 'joint_residual_scale')}
        expected = {k: v for k, v in env.cfg.items()
                    if k not in ('action_scale', 'joint_residual_scale')}
        if metadata['split'] != 'train' or metadata['hold'] != 2 or physical != expected:
            raise ValueError(f'Incompatible MPC training collection: {directory}')
        for path in sorted(directory.glob('episodes-*.npz')):
            with np.load(path) as file:
                cases, ok = file['cases'], file['success']
                if not set(cases[:, 0]).issubset(allowed_grasps):
                    raise ValueError('Demonstration source contains evaluation grasps')
                for row in np.flatnonzero(ok):
                    magnitude = abs(cases[row,1])
                    buckets[min(5,int(magnitude//30))].append((path,int(row),float(cases[row,1])))
    chosen = {}
    for bucket in buckets:
        count = min(len(bucket), limit//len(buckets))
        for i in rng.choice(len(bucket),count,replace=False):
            path,row,angle = bucket[i]
            chosen.setdefault(path,[]).append((row,angle))
    actions_list, features_list, valid_list, goals_list = [], [], [], []
    for path, entries in chosen.items():
        rows, angles = zip(*entries)
        with np.load(path) as file:
            features_list.append(file['features'][list(rows)])
            actions_list.append(file['actions'][list(rows)])
            valid_list.append(file['valid'][list(rows)])
        goals_list.extend(angles)

    device = env.device
    features = torch.as_tensor(np.concatenate(features_list),device=device)
    actions = torch.as_tensor(np.concatenate(actions_list),device=device)
    valid = torch.as_tensor(np.concatenate(valid_list),device=device)
    assert torch.allclose(features[:,1:,67:83][valid],actions[valid],atol=1e-5)
    q,_ = torch.linalg.qr(env.synergies.cpu(),mode='complete')
    basis = torch.cat((.48*env.synergies,.70*q[:,4:].to(device)),dim=1)
    base = features[:,0,19:35] - features[:,0,35:51]/3
    previous = (base[:,None] + features[:,:-1,67:83] @ basis.T).clamp(env.bounds[:,0],env.bounds[:,1])
    next_cmd = (base[:,None] + actions @ basis.T).clamp(env.bounds[:,0],env.bounds[:,1])
    delta = (next_cmd-previous)/step_scale

    # The fixed palm transform is common to all clone origins.
    palm_index = env.hand.body_names.index('palm_link')
    palm = env.hand.data.body_state_w[0,palm_index,:7]
    palm_pos = palm[:3]-env.scene.env_origins[0]
    palm_q = palm[3:7]

    def palm_vector(vector):
        return quat_apply_inverse(palm_q.expand(*vector.shape[:-1],4),vector)

    f = features[:,:-1]
    orient = quaternion_multiply(as_quat(f[...,3:6]/4),f[...,6:10])
    axes = matrix_from_quat(orient)[...,:2].transpose(-1,-2)
    initial = f.new_zeros((len(f),13))
    initial[:,3:7] = f[:,0,6:10]
    target = task_goal(initial,torch.as_tensor(goals_list,dtype=f.dtype,device=device))
    target_axes = palm_vector(matrix_from_quat(target)[...,:2].transpose(-1,-2)).flatten(1)
    goal_error = palm_vector(relative_rotvec(orient,target[:,None].expand_as(orient)))
    measured = torch.cat((f[...,19:35],previous,8*palm_vector(f[...,84:87]/50-palm_pos),
                          palm_vector(axes).flatten(-2),.4*palm_vector(f[...,13:16]),
                          1.25*palm_vector(f[...,16:19]),f[...,51:67]),dim=-1)
    sequence = torch.cat((measured[:,:1].expand(-1,2,-1),measured),dim=1)
    history = torch.cat([sequence[:,k:k+f.shape[1]] for k in range(3)],dim=-1)
    observations = torch.cat((history,target_axes[:,None].expand(-1,f.shape[1],-1),goal_error),dim=-1)
    early = torch.arange(f.shape[1],device=device)[None,:] < 6
    weights = torch.where(early.expand_as(valid),2.5,1.)
    report = dict(episodes=len(f), transitions=int(valid.sum()), saturated_component_fraction=float(
                  (delta[valid].abs()>1).float().mean()), training_only=True)
    return observations[valid],delta[valid].clamp(-1,1),weights[valid],report

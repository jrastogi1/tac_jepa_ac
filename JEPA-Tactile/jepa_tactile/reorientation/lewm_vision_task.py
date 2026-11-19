"""Shared camera task for matched RGB and RGB-plus-tactile policy runs."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .gym_env import GymReorientationEnv
from .lewm_rgb import ReorientationRGB
from .lewm_control import goal_panel


def vision_goal_panel(grasps, seed):
    ids, goals, labels = goal_panel(grasps,seed)
    near = np.concatenate([np.zeros((1,3)),5*np.eye(3),-5*np.eye(3)]).astype('float32')
    return (np.concatenate([ids,np.repeat(grasps,len(near))]),
            np.concatenate([goals,np.tile(near,(len(grasps),1))]),
            labels + [('near_identity','small',0.)]*(len(grasps)*len(near)))


class VisionTask:
    decisions = 24
    hold = 5
    actions = 20

    def __init__(self, envs, source, device='cuda', *, batch_substeps=False):
        self.device = torch.device(device)
        protocol = json.loads((source/'protocol.json').read_text())
        bank_path = source/'bootstrap/stable-grasps.pt'
        self.bank_hash = hashlib.sha256(bank_path.read_bytes()).hexdigest()
        if self.bank_hash != protocol['hashes']['bootstrap/stable-grasps.pt']:
            raise ValueError('Native grasp bank hash mismatch')
        self.groups = protocol['grasp_groups']
        self.bank = torch.load(bank_path, map_location='cpu', weights_only=False)
        config = json.loads(Path('configs/reorientation-v1.json').read_text())
        config['action_scale'] = .3
        self.env = GymReorientationEnv(envs, config, batch_substeps=batch_substeps)
        center = self.bank['object_state'][self.groups['train'],:3].mean(0)
        self.rgb = ReorientationRGB(self.env, center, device)

    def restore(self, ids, *, record_tactile=True):
        self.env.restore(self.bank,ids,record_tactile=record_tactile)
        initial = self.env.object_state()
        render_pose = self.rgb.observed_poses()[:,0].cpu()
        if (render_pose[:,:3]-initial[:,:3]).abs().max() > 1e-4:
            raise RuntimeError('Renderer and simulator positions use different coordinates')
        return initial

    def state(self):
        return self.env.object_state()

    def frames(self, ids=None):
        tactile = self.env.last_force if ids is None else self.env.last_force[ids]
        return self.rgb.render(self.rgb.observed_poses(ids)), tactile.to(self.device)

    def step(self, action, position, *, record_tactile=True):
        action = action.detach().cpu().clamp(-1,1)
        target = self.env.base + .3*(action[:,:4]@self.env.synergies.T) + .15*action[:,4:]
        dropped = torch.zeros(len(action),dtype=torch.bool)
        for _ in range(self.hold):
            self.env.command(target,record_tactile=record_tactile,return_history=False)
            state = self.state()
            dropped |= (state[:,:3]-position).norm(dim=-1) >= self.env.cfg['drop_distance']
        return state,dropped

    def close(self):
        self.env.close()

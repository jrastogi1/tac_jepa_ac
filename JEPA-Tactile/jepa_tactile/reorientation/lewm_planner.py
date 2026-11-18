"""Latent goal CEM with a training-only tactile goal library for numerical rotations."""
import json
from pathlib import Path
import numpy as np
import torch
from .tactile_ppo import goal_quaternion, relative_rotvec


class LatentPlanner:
    @torch.no_grad()
    def __init__(self, world, source, action_ratio=2., collection=None):
        self.action_ratio = action_ratio
        self.world = world
        device = world.center.device
        def encode_library(initial, end, origin_force, terminal_force, stride):
            rotation = relative_rotvec(initial[...,3:7].expand_as(end[...,3:7]), end[...,3:7])
            retained = ((end[..., :3]-initial[..., :3]).norm(dim=-1)<.1).int().cumprod(1).bool()
            retained = retained[:,stride-1::stride]
            origin = world.encode(origin_force.to(device))[:,None].expand(-1,retained.shape[1],-1)
            terminal_force = terminal_force[:,stride-1::stride][retained].to(device)
            terminal = world.encode(terminal_force)
            return rotation[:,stride-1::stride][retained].to(device), origin[retained.to(device)], terminal

        if collection:
            entries = []
            archive = Path(collection)
            manifest = json.loads((archive/'manifest.json').read_text())
            groups = json.loads((source/'protocol.json').read_text())['grasp_groups']['train']
            for shard in manifest['shards']:
                if shard['split'] != 'train':
                    continue
                with np.load(archive/shard['file']) as data:
                    assert set(data['grasp_id']).issubset(groups)
                    pose = torch.from_numpy(data['poses'])
                    tactile = torch.from_numpy(data['frames'])
                    entries.append(encode_library(pose[:,:1],pose[:,1:],tactile[:,0],tactile[:,1:],5))
            self.rotation, self.origin, self.terminal = (torch.cat(xs) for xs in zip(*entries))
        else:
            with np.load(source/'shared/transitions.npz') as data, np.load(source/'temporal/index.npz') as index:
                step = index['step']
                rows = np.flatnonzero((data['split'] == 'train') & (step >= 0))
                episode = data['episode_id']
                rows = rows[np.lexsort((step[rows], episode[rows]))].reshape(-1, 50)
                assert (step[rows] == np.arange(50)).all() and (episode[rows] == episode[rows[:, :1]]).all()
                self.rotation, self.origin, self.terminal = encode_library(
                    torch.from_numpy(data['object_states'][rows[:, :1]]),
                    torch.from_numpy(data['next_object_states'][rows]),
                    torch.from_numpy(data['observations'][rows[:, 0], -1]),
                    torch.from_numpy(data['next_observations'][rows, -1]),1)
        identity = torch.zeros_like(self.rotation[:, :1]).expand(-1,4).clone()
        identity[:, 0] = 1
        self.quats = goal_quaternion(identity, self.rotation / (torch.pi/6))

    def set_goal(self, history, goal):
        identity = torch.zeros(len(goal),4,device=goal.device)
        identity[:,0] = 1
        goal_q = goal_quaternion(identity, goal/30.)
        similarity, ids = (goal_q @ self.quats.T).abs().topk(16)
        origin = self.world.encode(history[:,-1])
        index = (self.origin[ids]-origin[:,None]).square().mean(-1).argmin(-1)
        row = torch.arange(len(ids), device=ids.device)
        self.goal = self.terminal[ids[row,index]]
        return torch.rad2deg(2*similarity[row,index].clamp(max=1.).acos())

    def command(self, history, previous, generator):
        batch, samples = len(previous), 24
        origin = self.world.encode(history[:,-3:]).repeat_interleave(samples, 0)
        prior = (self.action_ratio*previous[:,None].expand(-1,2,-1)).repeat_interleave(samples,0)
        mean, std = torch.zeros_like(previous), torch.full_like(previous,.4)
        for _ in range(2):
            noise = torch.randn(batch,samples,4,device=mean.device,generator=generator)
            candidate = (mean[:,None] + std[:,None]*noise).clamp(-1/self.action_ratio,1/self.action_ratio)
            candidate[:,0] = mean
            z, actions = origin, prior
            proposed = self.action_ratio*candidate.reshape(-1,1,4)
            for step in range(5):
                actions = torch.cat([actions, proposed], 1)[:, -3:]
                next_z = self.world.predict(z, actions)[:, -1:]
                z = torch.cat([z[:,1:],next_z],1)
            cost = (next_z.reshape(batch,samples,-1)-self.goal[:,None]).square().mean(-1)
            ids = cost.topk(5,largest=False).indices
            elite = candidate.gather(1, ids[:,:,None].expand(-1,-1,4))
            mean, std = elite.mean(1), elite.std(1).clamp_min(.04)
        return mean

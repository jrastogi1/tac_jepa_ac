"""Fast-LeWM CEM over precomputed observation and goal latents."""

import time

import gymnasium as gym
import numpy as np
import stable_worldmodel as swm
import torch


def predict_prefixes(backbone, latent, actions, last_only=False):
    anchor = latent[:, None]
    prefixes = backbone.action_encoder(actions, latent=anchor, return_last_only=last_only)
    return backbone.predict(anchor, prefixes)


class LatentCost:
    def __init__(self, backbone, blocks, block_size, consistency):
        self.backbone = backbone
        self.blocks = blocks
        self.block_size = block_size
        self.consistency = consistency

    def get_cost(self, info, actions):
        batch, samples, rollout, _ = actions.shape
        if rollout != 1:
            raise ValueError("The Push-T planner expects one packed sequence per candidate")
        packed = actions.reshape(batch * samples, self.blocks, 2 * self.block_size)
        initial = info["belief"].reshape(batch * samples, -1)
        goal = info["goal_latent"].reshape(batch * samples, -1)
        end = predict_prefixes(self.backbone, initial, packed, last_only=True)[:, -1]
        cost = (end - goal).square().sum(-1)
        if self.consistency:
            middle = predict_prefixes(self.backbone, initial, packed[:, :2], last_only=True)[:, -1]
            decomposed = predict_prefixes(self.backbone, middle, packed[:, 2:], last_only=True)[:, -1]
            cost += self.consistency * (decomposed - end).square().sum(-1)
        return cost.reshape(batch, samples)


class Planner:
    def __init__(self, backbone, prediction, settings, normalization, seed, device):
        blocks = prediction["blocks"]
        block_size = prediction["block_size"]
        horizon = blocks * block_size
        execute = settings["execute"]
        if not 1 <= execute <= horizon:
            raise ValueError(f"Execution interval must be within [1, {horizon}]")
        self.solver = swm.solver.CEMSolver(
            model=LatentCost(backbone, blocks, block_size, settings["consistency"]),
            num_samples=settings["samples"], topk=settings["elites"],
            n_steps=settings["iterations"], batch_size=1, device=device, seed=seed,
        )
        self.solver.configure(
            action_space=gym.spaces.Box(-1, 1, shape=(1, 2), dtype=np.float32),
            n_envs=1, config=swm.PlanConfig(horizon=1, receding_horizon=1, action_block=horizon),
        )
        self.execute = execute
        self.action_scale = np.asarray(normalization["scale"], dtype=np.float32)
        self.action_mean = np.asarray(normalization["mean"], dtype=np.float32)
        self.latencies = []

    @torch.inference_mode()
    def plan(self, belief, goal):
        before = time.perf_counter()
        proposal = self.solver.solve({"belief": belief, "goal_latent": goal})
        self.latencies.append(time.perf_counter() - before)
        packed = proposal["actions"].numpy().reshape(-1, 2)
        return packed[:self.execute] * self.action_scale + self.action_mean

"""Frozen variable-horizon latent and proprioceptive CEM objectives."""

import time

import numpy as np
import torch

from .planning import LatentCost, Planner


def planning_blocks(horizon, execute, spec):
    block = spec["block_size"]
    if horizon not in range(block, spec["blocks"] * block + 1, block):
        raise ValueError("Horizon must be a supported whole number of action blocks")
    if not 1 <= execute <= horizon:
        raise ValueError("Execution interval must fit in the raw-action horizon")
    return {**spec, "blocks": horizon // block}


class PDModel:
    """Exact kinematic PD response for the pinned relative-action Push-T pusher."""

    def __init__(self, env):
        if not env.relative or env.agent.body_type != env.agent.KINEMATIC:
            raise ValueError("Expected the checkpoint-compatible kinematic relative-action pusher")
        dt = env.dt
        substep = np.array([[1 - env.k_p*dt**2, dt*(1-env.k_v*dt), env.k_p*dt**2],
                            [-env.k_p*dt, 1-env.k_v*dt, env.k_p*dt], [0, 0, 1]])
        step = np.linalg.matrix_power(substep, int(1 / (dt * env.control_hz)))
        self.transition = step[:2, :2].copy()
        self.transition[:, 0] += step[:2, 2]
        self.control = step[:2, 2] * env.action_scale

    def response(self, horizon, device, dtype):
        powers = np.stack([np.linalg.matrix_power(self.transition, i) for i in range(horizon+1)])
        velocity = powers[1:, 0, 1]
        response = (powers[:-1] @ self.control)[:, 0]
        delta = np.arange(horizon)[:, None] - np.arange(horizon)
        weights = np.where(delta >= 0, response[delta.clip(0)], 0.)
        return (torch.as_tensor(velocity, device=device, dtype=dtype),
                torch.as_tensor(weights, device=device, dtype=dtype))

    @staticmethod
    def predict(proprio, actions, response, terminal=False):
        velocity, weights = response
        if terminal:
            return proprio[:2] + velocity[-1] * proprio[2:] + (actions * weights[-1, :, None]).sum(-2)
        return proprio[:2] + velocity[:, None] * proprio[2:] + torch.matmul(weights, actions)


class ProfiledCost(LatentCost):
    def __init__(self, backbone, prediction, settings, normalization, model, options, device):
        super().__init__(backbone, prediction["blocks"], prediction["block_size"], settings["consistency"])
        self.options = options
        self.mean = torch.as_tensor(normalization["mean"], device=device, dtype=torch.float32)
        self.scale = torch.as_tensor(normalization["scale"], device=device, dtype=torch.float32)
        self.device = device
        self.response = model.response(self.blocks*self.block_size, device, torch.float32)
        self.events = []
        self.count = 0
        self.components = None

    def get_cost(self, info, actions):
        opt = self.options
        wall = time.perf_counter()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(3)] if self.device == "cuda" else None
        if events:
            events[0].record()
        latent = super().get_cost(info, actions) if not opt.get("pusher_only") else torch.zeros(
            actions.shape[:2], device=actions.device)
        if events:
            events[1].record()
        second = time.perf_counter()
        pusher = torch.zeros_like(latent)
        workspace = torch.zeros_like(latent)
        if opt["weight"] or opt.get("pusher_only") or opt.get("workspace"):
            raw = actions.reshape(*actions.shape[:2], self.blocks*self.block_size, 2) * self.scale + self.mean
            trajectory = PDModel.predict(self.current, raw, self.response, terminal=not opt.get("workspace"))
            terminal = trajectory[..., -1, :] if opt.get("workspace") else trajectory
            pusher = (terminal - self.target).square().sum(-1)
            if opt.get("workspace"):
                workspace = ((7 - trajectory).relu().square() + (505 - trajectory).neg().relu().square()).sum(-1).mean(-1)
        if events:
            events[2].record()
            self.events.append(events)
        else:
            self.events.append((second-wall, time.perf_counter()-second))
        self.count += latent.numel()
        self.components = (latent, pusher, workspace)
        if opt.get("pusher_only"):
            return pusher / opt["pusher_scale"]
        if not opt["weight"] and not opt.get("workspace"):
            return latent
        return latent / opt["latent_scale"] + (opt["weight"]*pusher + opt.get("workspace", 0)*workspace) / opt["pusher_scale"]


class HorizonPlanner(Planner):
    def __init__(self, backbone, prediction, settings, normalization, seed, device, pd, options, goal):
        prediction = planning_blocks(options["horizon"], options["execute"], prediction)
        super().__init__(backbone, prediction, {**settings, "execute": options["execute"]}, normalization, seed, device)
        self.cost = ProfiledCost(backbone, prediction, settings, normalization, pd, options, device)
        self.solver.model = self.cost
        self.cost.target = torch.as_tensor(goal, dtype=torch.float32, device=device)
        self.compute = []
        self.device = device

    def observe(self, proprio, target):
        self.cost.current = torch.as_tensor(proprio, dtype=torch.float32, device=self.device)
        self.cost.target = torch.as_tensor(target[:2], dtype=torch.float32, device=self.device)

    @torch.inference_mode()
    def plan(self, belief, goal):
        self.cost.events.clear()
        self.cost.count = 0
        if goal is None and self.cost.options.get("pusher_only"):
            goal = torch.zeros((len(belief), 1), device=belief.device, dtype=belief.dtype)
        actions = super().plan(belief, goal)
        if self.device == "cuda":
            torch.cuda.synchronize()
            times = [(a.elapsed_time(b)/1000, b.elapsed_time(c)/1000) for a,b,c in self.cost.events]
        else:
            times = self.cost.events
        self.compute.append({"candidate_trajectories": self.cost.count,
                             "predicted_blocks": self.cost.count * self.cost.blocks if not self.cost.options.get("pusher_only") else 0,
                             "dynamics_seconds": sum(t[0] for t in times), "pusher_seconds": sum(t[1] for t in times),
                             "mean_last_iteration_components": [v.mean().item() for v in self.cost.components]})
        return actions

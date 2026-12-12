"""Bounded grasp initialization and label-only contact timing."""
import torch

from scripts.precision_stock_ppo.task_math import angle


class Initializer:
    def __init__(self, env, mode):
        self.mode = mode
        self.origin = env.object_rot.clone()
        self.nominal = (2 * (env.hand.data.default_joint_pos - env.hand_dof_lower_limits)
                        / (env.hand_dof_upper_limits - env.hand_dof_lower_limits) - 1).clamp(-1, 1)
        self.command = self.nominal.clone()
        self.close = self.nominal.clone()
        self.close[:, 1:] = (self.close[:, 1:] + .1).clamp(-1, 1)
        self.latch = torch.zeros((len(self.origin), 4), device=env.device, dtype=torch.bool)
        from sensor import LINKS
        from fnmatch import fnmatchcase
        self.finger_joints = torch.tensor([[fnmatchcase(name, f"{finger}_*")
                                           for name in env.hand.joint_names]
                                           for finger in ("index", "middle", "ring", "thumb")],
                                          device=env.device)
        # The stock asset names joints numerically. Use its explicit per-link parent joint.
        if not (self.finger_joints.sum(1) == 4).all():
            from pxr import UsdPhysics
            from isaaclab.sim import get_all_matching_child_prims
            joints = get_all_matching_child_prims("/World/envs/env_0/Robot",
                                                  lambda p: p.IsA(UsdPhysics.Joint))
            children = {prim.GetName(): UsdPhysics.Joint(prim).GetBody1Rel().GetTargets()
                        for prim in joints}
            self.finger_joints = torch.tensor([[bool(children.get(name)) and
                                                children[name][0].name in LINKS[i:i+4]
                                                for name in env.hand.joint_names]
                                               for i in range(0, 16, 4)], device=env.device)
        if not (self.finger_joints.sum(1) == 4).all():
            raise RuntimeError(f"Cannot verify stock finger-joint mapping: {env.hand.joint_names}")
        self.debounce = self.latch.long()
        self.stable = self.latch[:, 0].long()
        shape = (len(self.origin), 3)
        self.first = torch.full(shape, -1, device=env.device, dtype=torch.long)
        self.rotation = self.origin.new_zeros(shape)
        self.peak = self.origin.new_zeros(len(self.origin))

    def step(self, tick, measurement, pose, oracle, alive):
        forces = measurement.reshape(-1, 16, 3) * 20
        if tick == 0:
            forces = torch.zeros_like(forces)
        strength = forces.norm(dim=-1)
        peak, idx = strength.max(-1)
        self.peak = torch.maximum(self.peak, peak * alive)
        direction = forces / strength[..., None].clamp_min(1e-8)
        reference = direction[torch.arange(len(idx), device=idx.device), idx]
        valid = strength > .0025
        diverse = (valid & ((direction * reference[:, None]).sum(-1).abs() < .5)).any(-1)
        fingers = strength.reshape(-1, 4, 4).amax(-1)
        present = fingers > torch.where(self.latch, .0020, .0025)
        self.debounce = torch.where(present, self.debounce + 1, 0)
        self.latch = (self.latch & present) | (self.debounce >= 2)
        self.stable = torch.where((present.sum(-1) >= 2) & diverse, self.stable + 1, 0)
        event = torch.stack((valid.any(-1), diverse, self.stable >= 4), -1)
        fresh = event & (self.first < 0) & alive[:, None]
        self.first = torch.where(fresh, tick, self.first)
        self.rotation = torch.where(fresh, angle(pose, self.origin).rad2deg()[:, None], self.rotation)
        if self.mode in ("original", "fixed"):
            return oracle
        delta = (self.close - self.command).clamp(-.03, .03)
        if self.mode in ("latch", "probe"):
            latched = (self.latch[:, :, None] & self.finger_joints).any(1)
            delta = delta.masked_fill(latched, 0)
        if self.mode != "settle":
            self.command = (self.command + delta).clamp(-1, 1)
        command = self.command
        if self.mode == "probe":
            joint = self.finger_joints[min(3, tick // 8)]
            pulse = .02 if tick % 8 in (1, 2) else 0.
            command = (command + pulse * joint).clamp(-1, 1)
        ready = self.first[:, 2] >= 0
        handoff = ready & ((self.mode != "probe") | (tick >= 24))
        return torch.where(handoff[:, None], oracle, command)

    def events(self):
        return [dict(contact_ticks=t, rotation_at_contact_deg=r, peak_initial_force_N=f)
                for t,r,f in zip(self.first.tolist(), self.rotation.tolist(), self.peak.tolist())]

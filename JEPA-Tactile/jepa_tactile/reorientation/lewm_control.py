"""Goal sampling, asymmetric teacher policies and tactile-only LeWM students."""
import numpy as np
import torch
from torch import nn
from .tactile_ppo import relative_rotvec

AXES = np.eye(3)


def sample_goals(rng, count, fraction):
    # Retain small angles throughout training, continuously expand arbitrary-axis support.
    cap = min(180., 30. + 150.*fraction)
    axis = rng.normal(size=(count, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    angle = rng.uniform(10., cap, count)
    family = rng.random(count)
    principal = family < .5
    axis[principal] = AXES[rng.integers(3, size=principal.sum())] * rng.choice([-1, 1], (principal.sum(),1))
    historic = family < .2
    axis[historic] = AXES[1]
    angle[historic] = rng.choice([-30., -15., 15., 30.], historic.sum())
    return (axis * angle[:, None]).astype('float32')


def goal_panel(grasps, seed):
    # Cartesian product: every grasp receives every goal family and difficulty.
    rng = np.random.default_rng(seed)
    goals, labels = [], []
    for angle in (15, 30, 60, 90, 120, 150, 180):
        for i, axis in enumerate(AXES):
            for sign in ((1,) if angle == 180 else (-1, 1)):
                goals.append(axis * sign * angle)
                group = 'legacy_y' if i == 1 and angle <= 30 else 'principal_'+str(angle)
                labels.append((group, 'xyz'[i], sign*angle))
        for _ in range(2):
            axis = rng.normal(size=3)
            goals.append(axis / np.linalg.norm(axis) * angle)
            labels.append(('oblique_'+str(angle), 'oblique', angle))
    # A normalized Gaussian quaternion is Haar-uniform on SO(3).
    for _ in range(8):
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        quat *= np.sign(quat[0])
        angle = np.degrees(2*np.arccos(quat[0]))
        goals.append(quat[1:] / np.linalg.norm(quat[1:]) * angle)
        labels.append(('haar', 'haar', angle))
    return (np.repeat(grasps, len(goals)), np.tile(np.float32(goals), (len(grasps), 1)),
            labels * len(grasps))


def goal_features(rotvec):
    length = rotvec.norm(dim=-1, keepdim=True)
    return torch.cat([rotvec / length.clamp_min(1e-6), length / 180.], -1)


def pose_inputs(current, target, goal, previous, time_left):
    err = relative_rotvec(current,target)
    return torch.cat([err, goal_features(goal), previous, torch.full_like(err[:, :1],time_left)],-1)


def mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 192), nn.Tanh(), nn.Linear(192, 192),
                         nn.Tanh(), nn.Linear(192, outputs))


class AsymmetricTeacher(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.actor = mlp(12 + (16 if variant == 'pose-joints' else 0), 4)
        self.critic = mlp(12 + 16 + 16 + 3 + 6, 1)
        self.log_std = nn.Parameter(torch.full((4,), -.8))
        nn.init.orthogonal_(self.actor[-1].weight, gain=.01)
        nn.init.zeros_(self.actor[-1].bias)

    def inputs(self, env, initial, target, goal, previous, time_left):
        device = previous.device
        state = env.score_state()['state'].to(device)
        core = pose_inputs(state[:, 3:7],target,goal,previous,time_left)
        q = env.dofs[:, env.ids, 0].to(device)
        qd = env.dofs[:, env.ids, 1].to(device)
        observed_joints = torch.cat([core, q], -1)
        critic = torch.cat([observed_joints, .1*qd, 10*(state[:, :3]-initial[:, :3]), state[:, 7:]], -1)
        return (observed_joints if self.variant == 'pose-joints' else core), critic

    def distribution(self, obs):
        return torch.distributions.Normal(self.actor(obs), self.log_std.clamp(-2.5,.2).exp())


class LeWMStudent(nn.Module):
    """Frozen world model supplies observed and predicted tactile features to a recurrent action head."""
    def __init__(self, world, action_ratio=2.):
        super().__init__()
        self.action_ratio = action_ratio
        self.world = world.eval().requires_grad_(False)
        self.memory = nn.GRU(2*world.latent + 4 + 4 + 1, 128, batch_first=True)
        self.head = nn.Linear(128, 4)

    @torch.no_grad()
    def observe(self, history, previous, goal, time_left):
        z = self.world.encode(history[:, -3:])
        # The previous decision is held for five ticks. Reset warmup executes zeros.
        actions = previous[:, None].expand(-1, 2, -1) * self.action_ratio
        forecast = self.world.predict(z[:, :2], actions)[:, -1]
        return torch.cat([z[:, -1], forecast, previous, goal_features(goal),
                          torch.full_like(previous[:, :1], time_left)], -1)

    def forward(self, features, hidden=None):
        belief, hidden = self.memory(features, hidden)
        return self.head(belief).tanh(), hidden

"""Passive sensing on stable-worldmodel 0.0.6 Push-T."""

import math

import gymnasium as gym
import numpy as np
from stable_worldmodel.envs.pusht.env import PushT


class TactileRing:
    def __init__(self, taxels):
        if taxels not in (16, 32, 64):
            raise ValueError("Tactile rings support 16, 32 or 64 taxels")
        self.values = np.zeros((taxels, 3), dtype=np.float32)
        self.samples = 0

    def clear(self):
        self.values.fill(0)
        self.samples = 0

    def add(self, angle, impulse, weight=1.0):
        count = len(self.values)
        fractional = angle * count / math.tau % count
        left = int(fractional) % count
        fraction = fractional - int(fractional)
        for index, amount in ((left, 1 - fraction), ((left + 1) % count, fraction)):
            if not amount:
                continue
            axis = index * math.tau / count
            x, y = impulse
            normal = max(0.0, -(x * math.cos(axis) + y * math.sin(axis)))
            tangential = -x * math.sin(axis) + y * math.cos(axis)
            self.values[index, :2] += (normal * amount * weight, tangential * amount * weight)
            self.values[index, 2] = max(self.values[index, 2], amount)
        self.samples += 1


class TactilePushT(PushT):
    def __init__(self, num_taxels=32, reset_camera=True, **kwargs):
        super().__init__(**kwargs)
        self.reset_camera = reset_camera
        self._resetting = False
        self.ring = TactileRing(num_taxels)
        self.observation_space.spaces["tactile"] = gym.spaces.Box(
            np.tile([0, -np.inf, 0], (num_taxels, 1)).astype(np.float32),
            np.tile([np.inf, np.inf, 1], (num_taxels, 1)).astype(np.float32),
        )

    def reset(self, **kwargs):
        self._resetting = True
        try:
            observation, info = super().reset(**kwargs)
        finally:
            self._resetting = False
        self.ring.clear()
        observation["tactile"] = self.ring.values.copy()
        return observation, info

    def render(self):
        if self._resetting and not self.reset_camera:
            return None
        return super().render()

    def step(self, action):
        self.ring.clear()
        observation, reward, done, truncated, info = super().step(action)
        observation["tactile"] = self.ring.values.copy()
        return observation, reward, done, truncated, info

    def _handle_collision(self, arbiter, space, data):
        # _setup registers this same method as upstream's (0, 0) post-solve hook.
        super()._handle_collision(arbiter, space, data)
        a, b = arbiter.shapes
        if a.body is self.agent:
            first = True
        elif b.body is self.agent:
            first = False
        else:
            return
        points = arbiter.contact_point_set.points
        impulse = arbiter.total_impulse * (1 if first else -1)
        impulse = impulse.rotated(-self.agent.angle)
        for point in points:
            position = self.agent.world_to_local(point.point_a if first else point.point_b)
            self.ring.add(math.atan2(position.y, position.x), impulse, 1 / len(points))


def restore(env, state, goal, seed, initial_velocity=True):
    """Replicate the evaluator's reset followed by its state/goal callables."""
    env.reset(seed=seed)
    state = np.asarray(state, dtype=np.float64)
    goal_state = np.asarray(goal, dtype=np.float64)
    env._set_state(state)
    env._set_goal_state(goal_state)
    env.goal_pose = goal_state[2:5].copy()
    if initial_velocity:
        # _set_state advances physics by one substep. Dataset state is measured
        # at a frame boundary and should preserve the recorded pusher velocity.
        env.agent.position = tuple(state[:2])
        env.agent.velocity = tuple(state[-2:])
        env.space.reindex_shapes_for_body(env.agent)
    if isinstance(env, TactilePushT):
        env.ring.clear()
    return env._get_obs()


def sensing(env, pixels=False):
    state = env._get_obs()
    observation = {"proprio": state[[0, 1, 5, 6]].astype(np.float32),
                   "tactile": env.ring.values.copy()}
    if pixels:
        observation["pixels"] = env.render()
    return observation

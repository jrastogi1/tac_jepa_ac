"""Goal-independent physical approach for paired Push-T contact starts."""
import math

import h5py
import numpy as np
from shapely.geometry import Point

from .env import TactilePushT, restore, sensing
from .generalization_rollout import block_geometry, errors, placed

POSITION_TOLERANCE = .35
ANGLE_TOLERANCE = .005


def build_contact(row, env):
    source = np.asarray(row["state"])
    goal = np.asarray(row["goal_state"])
    restore(env, source, goal, 42, initial_velocity=False)
    geometry = block_geometry(env)
    radius = next(iter(env.agent.shapes)).radius
    boundary = placed(geometry, source[2:4], source[4]).buffer(radius, resolution=32).exterior
    rng = np.random.default_rng(190000 + row["episode"])
    for attempt in range(128):
        position = rng.uniform(0, boundary.length)
        center = np.array(boundary.interpolate(position).coords[0])
        block = placed(geometry, source[2:4], source[4])
        touch = np.array(block.exterior.interpolate(block.exterior.project(Point(center))).coords[0])
        outward = center - touch
        outward /= np.linalg.norm(outward)
        start = source.copy()
        start[:2] = touch + (radius + 1.) * outward
        if np.any(start[:2] < 25) or np.any(start[:2] > 487):
            continue
        for depth in (.10, .25, .50, .80, 1.2):
            restore(env, start, goal, 42, initial_velocity=False)
            actions = [np.zeros(2) for _ in range(6)]
            actions.append(-(1. + depth) * outward / (env.action_scale * .30))
            for command in actions:
                obs, *_ = env.step(command)
            actual = env._get_obs()
            e = errors(actual, source)
            goal_error = errors(actual, goal)
            separation = placed(geometry, actual[2:4], actual[4]).distance(Point(actual[:2]))
            if (obs["tactile"][:, 2].any() and np.linalg.norm(obs["tactile"][:, :2]) > 0
                    and separation >= radius - env.space.collision_slop and e[1] <= POSITION_TOLERANCE
                    and e[2] <= ANGLE_TOLERANCE and (goal_error[1] >= 20 or goal_error[2] >= math.pi / 9)):
                return {**row, "contact_start": {"approach_state": start.tolist(),
                        "actions": [a.tolist() for a in actions], "state": actual.tolist(),
                        "surface_position": touch.tolist(), "seed": 190000 + row["episode"],
                        "attempt": attempt, "block_displacement": e[1], "block_rotation_rad": e[2],
                        "pusher_block_separation": separation,
                        "pusher_radius": radius, "solver_collision_slop": env.space.collision_slop,
                        "tactile_impulse_norm": float(np.linalg.norm(obs["tactile"][:, :2]))}}
    raise RuntimeError(f'No valid contact initialization for episode {row["episode"]}')


def initial_history(env, row, goal, seed):
    contact = row.get("contact_start")
    restore(env, contact["approach_state"] if contact else row["state"], goal, seed, initial_velocity=False)
    yield sensing(env), None
    if contact:
        for action in contact["actions"]:
            command = np.asarray(action)
            observation, *_ = env.step(command)
            yield observation, command
        np.testing.assert_allclose(env._get_obs(), contact["state"], rtol=0, atol=1e-6)
        assert env.ring.values[:, 2].any()


def audit_bank(rows, upstream):
    def key(state):
        return np.round(np.asarray(state[:5], dtype=np.float32), 3).tobytes()

    keys = {key(row["contact_start"]["state"]) for row in rows}
    keys.update(key(row["contact_start"]["approach_state"]) for row in rows)
    keys.update(key(row["goal_state"]) for row in rows)
    matches = 0
    with h5py.File(upstream, "r") as file:
        states = file["state"]
        for start in range(0, len(states), 65536):
            matches += sum(key(state) in keys for state in states[start:start + 65536, :5])
    if matches:
        raise RuntimeError(f"{matches} exact overlaps in the upstream dataset")
    return {"matches": matches, "states_checked": len(keys), "method": "First five coordinates rounded to 3 decimals in float32",
            "position_tolerance": POSITION_TOLERANCE, "angular_tolerance_radians": ANGLE_TOLERANCE}

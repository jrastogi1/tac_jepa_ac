"""Restore a generated trajectory window without discarding physical state."""

import numpy as np

from .env import restore


def restore_window(env, ds, row):
    spec = row["expert_window"]
    goal = row["goal_state"]
    restore(env, spec["reset_state"], goal, spec["seed"], initial_velocity=False)
    for action in ds["action"][spec["offset"]:row["initial_row"]]:
        env.step(action)
    state = env._get_obs()
    np.testing.assert_allclose(state, row["state"], atol=1e-8, rtol=0)
    # The original final bank starts with one sensing observation and no incoming action.
    env.ring.clear()
    return state

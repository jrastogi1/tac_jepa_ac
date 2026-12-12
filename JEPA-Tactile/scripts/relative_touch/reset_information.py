"""Quantify how much rotation occurs before contact and teacher ambiguity at reset."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def summary(x):
    x = np.asarray(x)
    return dict(n=len(x), median=float(np.median(x)), p90=float(np.quantile(x, .9)),
                above_5_fraction=float((x > 5).mean()))


def main():
    from scipy.spatial.transform import Rotation

    root = Path("runs/spatial-tactile-online-distillation/data/fixed")
    events = defaultdict(list)
    ticks = defaultdict(list)
    acts = defaultdict(list)
    counted = 0
    for path in sorted(root.glob("*/transitions.npz")):
        with np.load(path) as f:
            active = f["active"]
            force = f["F1"].astype(np.float32).reshape(*active.shape, 16, 3) * 20
            q = f["state"][..., :4]
            first = f["common"][0]
            teacher = f["clipped"][0]
        magnitude = np.linalg.norm(force, axis=-1)
        valid = magnitude > .0025
        # Pick the largest signal as the reference. Parallel and antiparallel
        # forces on opposing faces convey only one normal direction.
        direction = force / np.maximum(magnitude[..., None], 1e-8)
        ref = np.take_along_axis(direction, magnitude.argmax(-1)[..., None, None], axis=2)
        nonparallel = (valid & (np.abs((direction * ref).sum(-1)) < .5)).any(-1)
        n = active.shape[1]
        counted += n
        for label, mask in (("any_link", valid.any(-1)), ("two_directions", nonparallel)):
            seen = mask & active
            lane = np.flatnonzero(seen.any(0))
            t = seen[:, lane].argmax(0)
            dot = np.abs((q[t, lane] * q[0, lane]).sum(-1))
            err = np.rad2deg(2 * np.arccos(dot.clip(0, 1)))
            events[label].extend(err)
            ticks[label].extend(t)
        assert not valid[0].any() and np.all(first[:, 32:48] == 0)
        # The archived collector specifies the first half of lanes as world Y.
        # Use measured goals, including the quaternion sign equivalence at 180.
        convert = lambda x: Rotation.from_quat(x[:, [1, 2, 3, 0]])
        req = (convert(first[:, 70:74]) * convert(first[:, 66:70]).inv()).as_rotvec()
        for vec, act in zip(np.rad2deg(req[:n // 2]), teacher[:n // 2]):
            assert np.linalg.norm(vec[[0, 2]]) < .01
            key = round(float(vec[1]))
            acts[180 if abs(key) == 180 else key].append(act)
    sse = total = disagreement = joints = 0
    for values in acts.values():
        a = np.array(values)
        sse += ((a - a.mean(0)) ** 2).sum()
        total += a.size
        # Two different uniform resets within the same goal group.
        p, m = (a > .99).sum(0), (a < -.99).sum(0)
        disagreement += (2 * p * m / (len(a) - 1)).sum()
        joints += a.size
    result = dict(episodes=counted, thresholds=dict(force_N=.0025, abs_dot_below=.5),
                  angle_at_first_signal_deg={k: summary(v) for k, v in events.items()},
                  ticks_at_first_signal={k: {"median": float(np.median(v)), "p90": float(np.quantile(v,.9))}
                                        for k, v in ticks.items()},
                  identical_world_y_commands={str(k):len(v) for k,v in sorted(acts.items())},
                  empirical_minimum_first_action_rmse=float(np.sqrt(sse/total)),
                  pairwise_opposite_saturated_joint_fraction=float(disagreement/joints))
    output = Path("runs/relative-touch-so3/reset-information.json")
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()

"""Numerical tests and sensor-only boundary tests for the frozen candidate."""
import numpy as np
import torch

from scripts.active_perception_jepa.teacher import cubic, load, read, DATA
from scripts.active_tactile_stage1.model import rotation, symmetry
from .runtime import GROUPS, Observation, SENSOR_FIELDS, Tracker, group_error


@torch.inference_mode()
def verify(teacher):
    dev = teacher.device
    rng = torch.Generator(device=dev).manual_seed(763419)
    sym = symmetry().to(dev)
    probes = rotation(torch.randn(128,4,device=dev,generator=rng))
    encoded = cubic(probes)
    equivalent = cubic(probes[:,None] @ sym)
    torch.testing.assert_close(equivalent,encoded[:,None].expand_as(equivalent),atol=2e-6,rtol=2e-6)
    inversion = group_error(0,encoded,probes)
    assert float(inversion.max()) < .003
    torch.testing.assert_close(teacher.embeddings[0](equivalent),
                               teacher.embeddings[0](encoded)[:,None].expand(-1,24,-1),
                               atol=5e-5, rtol=5e-5)
    # Real observations run independently through the frozen baseline and final teacher.
    episode = load(read(DATA/"train-split.json")[0]["path"])
    baseline = Tracker(dev,teacher.bundle["normals"].numpy(), 1)
    student_target = teacher.tracker(1)
    perturbed_target = teacher.tracker(1)
    final = []
    try:
        for t in range(8):
            obs = {k: torch.as_tensor(episode[k][t:t+1],device=dev) for k in SENSOR_FIELDS[:5]}
            obs["palm_q"] = torch.tensor([[1.,0,0,0]],device=dev)
            obs["palm_p"] = torch.zeros(1,3,device=dev)
            active = np.array([True])
            measured = Observation(*(obs[k] for k in SENSOR_FIELDS))
            original = baseline.measure(measured,active)
            candidate = student_target.measure(measured,active)
            torch.testing.assert_close(original["q"],candidate["q"],atol=0,rtol=0)
            for name in ("geom","acc","inc"):
                torch.testing.assert_close(original[name],candidate[name],atol=0,rtol=0)
            target = teacher.targets_from_estimate(candidate,t==0)
            # Keep observations fixed and poison all privileged scoring labels.
            payload = dict(obs, **{k: torch.full((1,4),float("nan"),device=dev)
                                   for k in ("world","geometric","accum","increment","position")})
            poisoned_obs = Observation(*(payload[k] for k in SENSOR_FIELDS))
            poisoned = teacher.targets(perturbed_target,poisoned_obs,active)
            for key, group in target.items():
                for field,val in group.items():
                    torch.testing.assert_close(val,poisoned[key][field],atol=0,rtol=0)
            altered = dict(candidate)
            source = candidate["physical"]
            altered["physical"] = (source[0],source[1]+17,source[2],source[3])
            changed_position = teacher.targets_from_estimate(altered,t==0)
            for i in (0,2,3,4):
                if GROUPS[i] in target:
                    for field,val in target[GROUPS[i]].items():
                        torch.testing.assert_close(val,changed_position[GROUPS[i]][field],atol=0,rtol=0)
            final.append(len(target))
    finally:
        for tracker in (baseline,student_target,perturbed_target):
            tracker.close()
    assert final == [6,4,4,4,4,4,4,4]
    return dict(symmetry=True, symmetry_max_abs=float((equivalent-encoded[:,None]).abs().max()),
                cube_inversion_max_deg=float(inversion.max()), orientation_bit_exact=True,
                labels_isolated=True, position_groups_isolated=True, real_frames_checked=8)

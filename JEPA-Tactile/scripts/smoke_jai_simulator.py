"""Run a real Isaac Gym physics/tensor smoke test in Jai's Python 3.8 runtime.

This tests the native simulator, not the still-unported JEPA task environments.
Import Isaac Gym before PyTorch, as required by Gym's native bindings.
"""
import argparse
import importlib.metadata
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'logs/jai-simulator-smoke.json')
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 8):
        parser.error('Isaac Gym TacSL requires Python 3.8')
    from isaacgym import gymapi, gymtorch
    import isaacgym
    import torch
    import numpy as np

    version = importlib.metadata.version('isaacgym')
    if version != '1.0rc4':
        raise RuntimeError('Expected isaacgym 1.0rc4, found ' + version)
    if torch.__version__.split('+')[0] != '2.4.1' or np.__version__ != '1.23.3':
        raise RuntimeError('Run scripts/jai_runtime.py --check-env: torch/numpy differ from Jai')
    if not torch.cuda.is_available():
        raise RuntimeError('Run on an allocated CUDA GPU node')
    gym = gymapi.acquire_gym()
    required = ('acquire_sdf_view_tensor', 'refresh_sdf_view_tensor',
                'acquire_pairwise_contact_force_tensor', 'refresh_pairwise_contact_force_tensor')
    for name in required:
        if not hasattr(gym, name):
            raise RuntimeError('TacSL-specific Gym API missing: ' + name)
    parameters = gymapi.SimParams()
    parameters.dt = 1.0 / 120
    parameters.substeps = 2
    parameters.up_axis = gymapi.UP_AXIS_Z
    parameters.gravity = gymapi.Vec3(0, 0, -9.81)
    parameters.use_gpu_pipeline = True
    parameters.physx.use_gpu = True
    parameters.physx.num_position_iterations = 8
    sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, parameters)
    if sim is None:
        raise RuntimeError('Isaac Gym could not create the GPU PhysX simulator')
    try:
        # Custom pairwise reporting excludes the infinite ground plane. Use a
        # physical fixed box so contact filtering is exercised as well.
        fixed = gymapi.AssetOptions()
        fixed.fix_base_link = True
        ground = gym.create_box(sim, 2., 2., .1, fixed)
        asset = gym.create_box(sim, .05, .05, .05, gymapi.AssetOptions())
        env = gym.create_env(sim, gymapi.Vec3(-1, -1, 0), gymapi.Vec3(1, 1, 1), 1)
        pose = gymapi.Transform()
        pose.p = gymapi.Vec3(0, 0, -.05)
        gym.create_actor(env, ground, pose, 'ground_box', 0, 0)
        pose.p = gymapi.Vec3(0, 0, .5)
        gym.create_actor(env, asset, pose, 'falling_box', 0, 0)
        gym.prepare_sim(sim)
        states = gymtorch.wrap_tensor(gym.acquire_actor_root_state_tensor(sim))
        contacts = gymtorch.wrap_tensor(gym.acquire_pairwise_contact_force_tensor(sim)).view(1, 2, 2, 3)
        gym.refresh_actor_root_state_tensor(sim)
        initial_z = float(states[1, 2])
        for _ in range(240):
            gym.simulate(sim)
            gym.fetch_results(sim, True)
        gym.refresh_actor_root_state_tensor(sim)
        gym.refresh_pairwise_contact_force_tensor(sim)
        final_z = float(states[1, 2])
        if not bool(torch.isfinite(states).all()) or not (0.01 < final_z < .06):
            raise AssertionError('Box did not settle on the ground: ' + str(final_z))
        if not math.isfinite(initial_z) or initial_z - final_z < .3:
            raise AssertionError('Gravity did not move the box')
        force = float(contacts[0, 0, 1].norm())
        if not bool(torch.isfinite(contacts).all()) or force <= 0:
            raise AssertionError('TacSL pairwise contact reporting did not detect ground contact')
        report = dict(passed=True, python=sys.version.split()[0], isaacgym=version,
                      isaacgym_path=isaacgym.__file__, torch=torch.__version__, numpy=np.__version__,
                      cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                      initial_z=initial_z, final_z=final_z, steps=240,
                      pairwise_contact_force=force, custom_tacsl_api=True,
                      gpu_tensor=states.is_cuda, jepa_tasks_verified=False,
                      scope='Native GPU physics, collision, and Gym/PyTorch tensor interop only')
        if not states.is_cuda:
            raise AssertionError('GPU tensor pipeline was not enabled')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
    finally:
        gym.destroy_sim(sim)


if __name__ == '__main__':
    main()

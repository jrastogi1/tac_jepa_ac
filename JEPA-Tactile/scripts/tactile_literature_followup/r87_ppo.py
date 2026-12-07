"""Direct R87 PPO screening with preserved mean actions and episodic SO(3) noise."""
import argparse
from pathlib import Path
import sys

import torch

from noise import OrientationNoise

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tactile_motion_tracking'))
from common_motion import R87, launch
from adapt import main


def mixture(env, rng):
    calibration = env.calibrated
    process = OrientationNoise(calibration, rng)
    modes = torch.zeros(len(calibration), device=env.device)
    calls = 0

    def corrupt(orientation, calibration, reset):
        nonlocal modes, calls
        calls += 1
        draw = torch.rand(len(modes), device=env.device, generator=rng)
        modes = torch.where(reset, draw, modes)
        millions = calls * len(modes) / 1e6
        magnitude = 1. if millions < 10 else 3. if millions < 25 else 5.
        delayed = process.step(orientation, calibration, reset, delay=1)
        delay_lanes = modes >= .9
        # Use one measurement process for all lanes, and independent noise
        # state for the undelayed corruption to avoid advancing latency twice.
        noisy = local.step(orientation, calibration, reset, iid_deg=magnitude)
        correlated = smooth.step(orientation, calibration, reset, ou_deg=magnitude)
        biased = fixed.step(orientation, calibration, reset, bias_deg=magnitude)
        chosen = torch.where((modes >= .25)[:, None], noisy, orientation)
        chosen = torch.where((modes >= .5)[:, None], correlated, chosen)
        chosen = torch.where((modes >= .75)[:, None], biased, chosen)
        return torch.where(delay_lanes[:, None], delayed, chosen)

    local = OrientationNoise(calibration, rng)
    smooth = OrientationNoise(calibration, rng)
    fixed = OrientationNoise(calibration, rng)
    return corrupt


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=R87)
    p.add_argument('--envs', type=int, default=32)
    p.add_argument('--iterations', type=int, default=10)
    p.add_argument('--calibrate', type=int, default=2)
    p.add_argument('--seed', type=int, default=8337)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--corrupt', action='store_true')
    p.add_argument('--coupled',action='store_true')
    p.add_argument('--hold',type=int,default=1)
    p.add_argument('--decay',type=int,default=4)
    p.add_argument('--lanes',type=int,default=256)
    p.add_argument('--passes',type=int,default=1)
    p.add_argument('--estimator-batch',type=int,default=256)
    p.add_argument('--goal-interval',type=int)
    p.add_argument('--goal-fraction',type=float,default=1.)
    args = p.parse_args()
    if args.goal_interval is not None:
        from goals import scheduled
        args.goal_factory=lambda env:scheduled(env,args.goal_interval,args.goal_fraction)
    if args.coupled and args.corrupt:
        p.error('Estimator coupling and synthetic corruption are separate treatments')
    if args.coupled:
        from coupled import Observer
        args.coupled_factory=lambda env,steps:Observer(env,steps,args.hold,args.decay,args.lanes,args.passes,args.estimator_batch)
    if not 0 <= args.calibrate < args.iterations or args.envs < 4 or args.envs % 4:
        p.error('Calibration must precede actor updates, and environments must be divisible by four')
    args.noise = 'clean'
    args.amount = 0.
    args.ticks = 600
    args.method = None
    args.update_estimator = args.uncertainty = False
    args.verify_warm_start = args.fresh_critic = args.fixed_learning_rates = True
    args.initial_std = .03
    args.noise_factory = mixture if args.corrupt else None
    args.noise_mixture = dict(clean=.25, gaussian=.25, correlated=.25, bias=.15, delay=.10) if args.corrupt else None
    launch(main, args)

"""Contact-directed and random causal replay; run through sim_python.sh on a GPU.

Scripted teachers use privileged poses, but replay contains actor observations only.
Failures are retained. This is force-domain simulation data, not calibrated Xela.
"""
import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLLECTOR_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--task', choices=['grasp', 'door', 'valve'], required=True)
p.add_argument('--env-config', type=Path)
p.add_argument('--seeds', type=int, nargs='+', required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--steps', type=int, default=195)
args = p.parse_args()
if args.steps < 4:
    p.error('At least four transitions are required')

from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'fast_shutdown': True, 'limit_cpu_threads': 2},
                    experience=str(ROOT / 'configs/physics-headless.kit'))
try:
    import numpy as np
    import torch
    torch.set_num_threads(2)
    from scipy.spatial.transform import Rotation
    from jepa_tactile.learning.experiment import create_env
    from jepa_tactile.learning.replay import actor_packet, make_episode, save_episode
    from jepa_tactile.manipulation import ArmKinematics, JOINT_NAMES
    from jepa_tactile.scripted_tasks import ScriptedSession, run_door, run_valve

    class EpisodeEnd(Exception):
        pass

    class Session(ScriptedSession):
        """Reuse teacher IK/path helpers without the diagnostic video recorder."""
        def __init__(self, env, seed, policy, noise):
            self.env = env
            self.task = args.task
            self.seed = seed
            self.policy = policy
            self.noise = noise
            self.rng = np.random.default_rng(seed)
            self.kin = ArmKinematics(env.robot_metadata)
            self.limits = env.robot.data.soft_joint_pos_limits[0, env.q_indices].cpu().numpy().copy()
            self.steps = 0
            self.ik_jumps = []
            self.phase = 'warmup'
            self.success = False
            self.actions, self.terminal, self.truncated, self.phases = [], [], [], []
            self.packets = []
            obs, _ = env.reset(seed=seed)
            self.warmups = 0
            while not obs['history_ready'][0]:
                obs, _, term, trunc, _ = env.step(env.hold_action())
                self.warmups += 1
                if term or trunc or self.warmups > 10:
                    raise RuntimeError('Reset failed to produce a causal tactile history')
            self.packets.append(actor_packet(obs))

        def solve_arm(self, pose, previous):
            try:
                return super().solve_arm(pose, previous)
            except ValueError as exc:
                if str(exc) != 'Unreachable diagnostic palm target':
                    raise
                raise RuntimeError(str(exc)) from exc

        def command(self, q):
            q = np.asarray(q) + self.rng.normal(0, self.noise, 22)
            action = np.clip(2 * (q - self.limits[:, 0]) /
                             (self.limits[:, 1] - self.limits[:, 0]) - 1, -1, 1).astype(np.float32)
            obs, _, term, trunc, info = self.env.step(action)
            if not info.get('finite', True):
                raise ValueError('Nonfinite simulator state; reject episode')
            packet = actor_packet(obs)
            if not all(np.isfinite(packet[k]).all() for k in ('history', 'proprio')):
                raise ValueError('Nonfinite actor observation; reject episode')
            self.actions.append(action)
            self.terminal.append(term)
            self.truncated.append(trunc)
            self.phases.append(self.phase)
            self.packets.append(packet)
            self.steps += 1
            self.success |= bool(info.get('success', False))
            if self.steps % 50 == 0:
                print(json.dumps(dict(task=args.task, seed=self.seed, phase=self.phase,
                                      step=self.steps, current_contact=packet['contact'])), flush=True)
            if term or trunc or self.steps >= args.steps:
                raise EpisodeEnd()

    def grasp(s):
        env = s.env
        # Privileged pose is used only by this explicitly labelled data teacher.
        initial = env.object.data.root_pos_w[0].cpu().numpy().copy()
        offset = np.array([-.015, -.045, .095]) + s.rng.uniform(-.012, .012, 3)
        center = initial + offset
        rotation = Rotation.from_euler('y', 90 + s.rng.uniform(-12, 12), degrees=True).as_matrix()
        opened = np.array([0, .25, .25, .25] * 3 + [.3, 0, 0, 0])
        closed = np.array([0, .7, .9, .8] * 3 + [.68031, .75955, .71648, 1.22314])

        def move(xyz, hand, steps, phase):
            s.phase = phase
            start = env.targets[0, env.q_indices].cpu().numpy().copy()
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = rotation, xyz
            end = start.copy()
            end[:6] = s.solve_arm(pose, start[:6])
            end[6:] = hand
            for i in range(1, steps + 1):
                u = i / steps
                u = 10 * u**3 - 15 * u**4 + 6 * u**5
                s.command(start + (end - start) * u)

        move(center + [-.13, 0, .15], opened, 20, 'approach')
        move(center + [-.09, 0, 0], opened, 15, 'align')
        move(center, opened, 15, 'reach')
        move(center, closed, 18, 'close')
        move(center + [0, 0, .10], closed, 25, 'lift')
        # Standardized wrist perturbation/return supplies stability examples.
        q = env.targets[0, env.q_indices].cpu().numpy().copy()
        s.phase = 'wrist_probe'
        for shift in np.r_[np.linspace(0, .05, 4), np.linspace(.05, 0, 4)]:
            probe = q.copy()
            probe[5] += shift
            s.command(probe)
        move([center[0], env.cfg.goal_position[1] + offset[1], center[2] + .10], closed, 20, 'transport')
        move(np.asarray(env.cfg.goal_position) + offset + [0, 0, .10], closed, 20, 'above_goal')
        move(np.asarray(env.cfg.goal_position) + offset, closed, 20, 'lower')
        move(np.asarray(env.cfg.goal_position) + offset, opened, 12, 'release')

    env = create_env(args.task, args.env_config)
    args.output.mkdir(parents=True, exist_ok=True)
    config = asdict(env.cfg)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    source_hash = COLLECTOR_SHA256
    object_id = env.cfg.object_id if args.task == 'grasp' else args.task
    for ordinal, seed in enumerate(args.seeds):
        policy = 'random_walk' if ordinal % 4 == 3 else 'scripted_contact_teacher'
        noise = [0., .01, .03, 0.][ordinal % 4]
        identity = f'v1-{args.task}-{object_id}-{seed}-{policy}'
        output = args.output / f'{identity}.npz'
        if output.exists():
            # Resume verifies rather than silently accepting a partial archive.
            from jepa_tactile.learning.replay import load_episode
            old = load_episode(output)
            old_hash = old['metadata'].get('collector_sha256', '')
            archived = args.output.parent / 'provenance' / f'{old_hash}.py'
            compatible = (archived.is_file() and
                          hashlib.sha256(archived.read_bytes()).hexdigest() == old_hash)
            if old_hash != source_hash and not compatible:
                raise RuntimeError(f'Collector changed since {output}; use a new output directory')
            if (old['metadata'].get('environment_sha256') != config_hash or
                    old['metadata'].get('joint_noise_std_rad') != noise or
                    old['metadata'].get('collection_step_budget', 195) != args.steps):
                raise RuntimeError(f'Collection parameters changed since {output}')
            continue
        s = Session(env, seed, policy, noise)
        reason = 'teacher_completed'
        try:
            # Preserve an observable failure prefix even if the first IK target
            # is unreachable. It also supplies a valid four-step training window.
            s.phase = 'settle'
            for _ in range(4):
                s.command(env.targets[0, env.q_indices].cpu().numpy().copy())
            if policy == 'random_walk':
                s.phase = 'random_exploration'
                q = env.targets[0, env.q_indices].cpu().numpy().copy()
                for _ in range(args.steps):
                    q = np.clip(q + s.rng.uniform(-1, 1, 22) * np.array([.025] * 6 + [.10] * 16),
                                s.limits[:, 0], s.limits[:, 1])
                    s.command(q)
            elif args.task == 'grasp':
                grasp(s)
            elif args.task == 'door':
                run_door(s, tilt=2.6 + s.rng.uniform(-.04, .04))
            else:
                run_valve(s, tilt=2.1 + s.rng.uniform(-.04, .04), depth=.008 + s.rng.uniform(-.002, .002))
        except EpisodeEnd:
            reason = 'environment_or_budget_end'
        except RuntimeError as exc:
            # IK reach failures and unsuccessful teacher strokes are useful negatives.
            reason = str(exc)
        if not s.actions:
            raise RuntimeError(f'No transitions for {identity}: {reason}')
        if not s.terminal[-1] and not s.truncated[-1]:
            s.truncated[-1] = True
        metadata = dict(schema='tactile-episode-v1', episode_id=identity,
            split_group=f'collection-v1-{args.task}-{object_id}-{seed}',
            task=args.task, object_id=object_id, seed=seed, domain='force',
            control_hz=10, tactile_hz=100, action_mode='position', joint_names=JOINT_NAMES,
            environment_config=config, environment_sha256=config_hash,
            collector_sha256=source_hash, collection_policy=policy,
            teacher_uses_privileged_state=policy != 'random_walk',
            magnetic_calibration_available=False, joint_noise_std_rad=noise,
            collection_step_budget=args.steps,
            task_success=s.success, end_reason=reason, phases=s.phases,
            warmup_control_steps=s.warmups)
        episode = make_episode(s.packets, s.actions, s.terminal, s.truncated, s.limits, metadata)
        save_episode(output, episode)
        print(json.dumps(dict(file=str(output), transitions=len(s.actions), success=s.success,
                              contact_fraction=float(episode['contact'].mean()), end_reason=reason)), flush=True)
    env.close()
except BaseException:
    import os
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
# Use the installed SDK's immediate-exit path only after all writes succeed.
# fast_shutdown must be set at startup; changing it late did not release Kit.
import os
sys.stdout.flush()
sys.stderr.flush()
app.close(wait_for_replicator=False, skip_cleanup=True)
os._exit(0)

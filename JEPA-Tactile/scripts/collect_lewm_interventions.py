"""Replay training-only expert command prefixes, then vary the applied controls in PhysX."""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from train_mpc_scaffold import HORIZON, ROOT, start_sim


def collect(args):
    import numpy as np
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.lewm_training import load_collection
    from jepa_tactile.reorientation.mpc_scaffold import observation
    from jepa_tactile.reorientation.tactile_ppo import goal_quaternion, quaternion_error

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    sources = json.loads(args.manifest.read_text())
    metadata = json.loads((Path(sources[0])/'collection.json').read_text())
    cfg, hold = metadata['physics'], metadata['hold']
    expert = load_collection(sources, 'train', cfg, hold)
    groups = json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())['grasp_groups']
    device = 'cuda:0'
    bank = torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',
                      map_location=device, weights_only=False)
    extra = torch.load(args.extra_grasps, map_location=device, weights_only=True)
    allowed = set(groups['train']) | set(range(len(bank['base']), len(bank['base']) + len(extra['base'])))
    if not set(expert['cases'][:, 0]).issubset(allowed):
        raise ValueError('Interventions require training grasps')
    bank = {k: torch.cat((v, extra[k])) for k, v in bank.items()}
    env = ReorientationEnv(args.envs, config=cfg)
    try:
        steps = expert['actions'].shape[1]
        siblings = 8
        with torch.no_grad():
            for start in range(0, args.episodes, args.envs):
                base_count = (args.envs + siblings - 1) // siblings
                source = rng.integers(len(expert['cases']), size=base_count).repeat(siblings)[:args.envs]
                cases = expert['cases'][source]
                env.restore(bank, cases[:, 0].astype(int))
                initial = env.object_state()
                goal = torch.zeros(args.envs, 3, device=device)
                goal[:, 1] = torch.as_tensor(cases[:, 1], device=device) / 30
                target = goal_quaternion(initial[:, 3:7], goal)
                commands = torch.as_tensor(expert['actions'][source], device=device)
                # Siblings share a prefix but receive independent locally or widely perturbed controls.
                starts = rng.integers(0, steps, size=base_count)
                starts[::2] = rng.integers(0, min(5, steps), size=len(starts[::2]))
                fork = torch.as_tensor(starts.repeat(siblings)[:args.envs], device=device)
                sigma = torch.as_tensor(rng.choice([.015, .04, .10, .22, .40], size=args.envs),
                                        dtype=torch.float32, device=device)[:, None]
                previous = torch.zeros_like(commands[:, 0])
                noise = torch.zeros_like(previous)
                dropped = torch.zeros(args.envs, dtype=torch.bool, device=device)
                features = [observation(env, initial, target, previous, 0, rich=True)]
                actions, valid = [], []
                for i in range(steps):
                    refresh = (i == fork)[:, None] | (torch.rand(args.envs, 1, device=device) < .35)
                    noise = torch.where(refresh, torch.randn_like(noise) * sigma, noise)
                    center = torch.where(torch.rand(args.envs, 1, device=device) < .35, previous, commands[:, i])
                    changed = (center + noise).clamp(-1, 1)
                    command = torch.where((i >= fork)[:, None], changed, commands[:, i])
                    actions.append(command)
                    valid.append(~dropped)
                    for _ in range(min(hold, HORIZON-i*hold)):
                        env.step(command)
                        state = env.object_state()
                        dropped |= (state[:, :3] - initial[:, :3]).norm(dim=-1) >= cfg['drop_distance']
                    features.append(observation(env, initial, target, command, min(HORIZON,(i+1)*hold), rich=True))
                    previous = command
                count = min(args.envs, args.episodes-start)
                arrays = {k: torch.stack(v, dim=1)[:count].cpu().numpy()
                          for k, v in dict(features=features, actions=actions, valid=valid).items()}
                error = quaternion_error(state[:, 3:7], target)
                arrays.update(cases=cases[:count], fork=fork[:count].cpu().numpy(), source_episode=source[:count],
                              success=((error <= 5) & ~dropped)[:count].cpu().numpy(),
                              dropped=dropped[:count].cpu().numpy())
                np.savez_compressed(args.output/f'episodes-{start//args.envs:05}.npz', **arrays)
                print(f'Collected {start+count}/{args.episodes} intervention episodes', flush=True)
        (args.output/'collection.json').write_text(json.dumps(dict(split='intervention', episodes=args.episodes,
            physics=cfg, hold=hold, train_sources=sources, seed=args.seed), indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--extra-grasps', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--episodes', default=12288, type=int)
    parser.add_argument('--envs', default=256, type=int)
    parser.add_argument('--seed', default=89173, type=int)
    args = parser.parse_args()
    if min(args.episodes, args.envs) < 1:
        parser.error('Positive episode and environment counts required')
    args.output.mkdir(parents=True, exist_ok=False)
    app = start_sim()
    try:
        collect(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    # Kit can hang during interpreter shutdown after successful collection.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

"""Continuous tactile-only frozen-policy evaluation under declared sensor shifts."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--run', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--seed', type=int, required=True)
p.add_argument('--repeats', type=int, default=3)
p.add_argument('--friction', type=float, choices=[.6, 1.4], required=True)
p.add_argument('--arms', nargs='+', default=['terminal', 'contact', 'mae', 'random'])
p.add_argument('--iterations', type=int, default=100)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
(a.output/'source.py').write_bytes(Path(__file__).read_bytes())
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'fast_shutdown': True, 'limit_cpu_threads': 4}, experience=str(ROOT/'configs/physics-headless.kit'))
try:
    import numpy as np
    import torch
    from jepa_tactile.reorientation.contact_jepa import corrupt
    CONDITIONS = ('clean',)
    ARMS = a.arms
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.progress import restore_causal
    from jepa_tactile.reorientation.tactile_ppo import load_actor, goal_quaternion, quaternion_error
    torch.set_num_threads(2)
    torch.manual_seed(61000+a.seed)
    protocol = json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())
    grasps = protocol['grasp_groups']['validation']
    ids = np.repeat(grasps, 4*a.repeats)
    angles = np.tile(np.repeat([15., -15., 30., -30.], a.repeats), len(grasps))
    paths = {arm: a.run/arm/'latest.pt' for arm in ARMS}
    hashes = {arm: hashlib.sha256(path.read_bytes()).hexdigest() for arm, path in paths.items()}
    _, settings = load_actor(paths[ARMS[0]])
    physics = dict(settings['physics'])
    physics['friction'] = a.friction
    env = ReorientationEnv(len(ids), config=physics)
    bank = torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt', map_location='cuda:0', weights_only=False)
    env.restore(bank, ids)
    canonical = {key: value.clone() for key, value in env.snapshot().items()}
    initial_contacts = env.score_state()['contacts'].cpu().numpy()
    initial_two_contact_fraction = float((initial_contacts >= 2).mean())
    torch.save({key: value.cpu() for key, value in canonical.items()}, a.output/'canonical.pt')
    requested = torch.zeros(len(ids), 3, device='cuda:0')
    requested[:, 1] = torch.as_tensor(angles/30, device='cuda:0', dtype=torch.float32)
    # Fixed random ordering, including one clean reference repeat per seed.
    order = [(arm, condition, False) for arm in ARMS for condition in CONDITIONS]
    order = [order[i] for i in np.random.default_rng(62000+a.seed).permutation(len(order))]
    order.append((ARMS[0], 'clean', True))
    (a.output/'order.json').write_text(json.dumps(order, indent=2)+'\n')
    results = []
    with torch.no_grad():
        for arm, condition, repeat in order:
            actor, current = load_actor(paths[arm], 'cuda:0')
            assert current['physics'] == settings['physics']
            assert current['frozen_encoder'] and current['privileged_inputs'] is False
            checkpoint = torch.load(paths[arm], map_location='cpu', weights_only=False)
            assert checkpoint['iterations'] == a.iterations, 'Evaluate declared final checkpoint only'
            scale = torch.tensor(current['force_scale'], device='cuda:0')
            restore_causal(env, canonical, np.arange(len(ids)))
            initial = env.score_state()['state'].clone()
            torch.testing.assert_close(initial, canonical['object_state'], atol=3e-5, rtol=1e-5)
            target = goal_quaternion(initial[:, 3:7], requested)
            hidden = None
            previous = torch.zeros(len(ids), 4, device='cuda:0')
            dropped = torch.zeros(len(ids), dtype=torch.bool, device='cuda:0')
            states, commands, inputs, contacts = [], [], [], []
            for step in range(50):
                tactile = corrupt(env.observe(), condition, scale)
                mean, hidden = actor(tactile[:, None], previous[:, None], requested[:, None], hidden)
                if step % 5 == 0:
                    previous = mean[:, 0]
                env.step(previous)
                score = env.score_state()
                state = score['state'].clone()
                dropped |= (state[:, :3]-initial[:, :3]).norm(dim=-1) >= .1
                states.append(state.cpu().numpy())
                commands.append(previous.cpu().numpy())
                inputs.append(tactile.cpu().numpy())
                contacts.append(score['contacts'].cpu().numpy())
            errors = quaternion_error(torch.as_tensor(np.asarray(states), device='cuda:0')[:, :, 3:7], target[None])
            success = ((errors[-1] <= 5) & ~dropped).cpu().numpy()
            hold = ((errors[-10:] <= 5).all(0) & ~dropped).cpu().numpy() & (np.asarray(contacts)[-10:] >= 2).all(0)
            # Replay the full observed sequence without simulator/pose inputs.
            observed = torch.as_tensor(np.asarray(inputs).swapaxes(0, 1), device='cuda:0')
            executed = torch.as_tensor(np.asarray(commands).swapaxes(0, 1), device='cuda:0')
            prior = torch.cat((torch.zeros_like(executed[:, :1]), executed[:, :-1]), 1)
            reproduced, _ = actor(observed, prior, requested[:, None].expand(-1, 50, -1))
            replay_error = float((reproduced[:, ::5]-executed[:, ::5]).abs().max())
            assert replay_error < 1e-5, replay_error
            per_grasp = {str(g): dict(success=float(success[ids == g].mean()), hold=float(hold[ids == g].mean())) for g in grasps}
            record = dict(arm=arm, condition=condition, repeat=repeat, seed=a.seed,
                success=float(success.mean()), hold=float(hold.mean()), error=float(errors[-1].mean()),
                drops=float(dropped.float().mean()), per_grasp=per_grasp, action_replay_max_error=replay_error,
                goals=[dict(degrees=g, success=float(success[angles == g].mean())) for g in (15., -15., 30., -30.)])
            tag = f'{arm}-{condition}' + ('-repeat' if repeat else '')
            np.savez_compressed(a.output/f'{tag}.npz', states=np.asarray(states), actions=np.asarray(commands),
                tactile_inputs=np.asarray(inputs), contacts=np.asarray(contacts), grasp_id=ids, angles=angles,
                initial=initial.cpu().numpy(), goal=target.cpu().numpy(), success=success, hold=hold)
            results.append(record)
            report = dict(seed=a.seed, split='validation', test_accessed=False, checkpoint_hashes=hashes, rows=results,
                actual_physics=physics, initial_two_contact_fraction=initial_two_contact_fraction,
                caveats='Prospectively declared friction shift on ten reused validation grasps; no object/task transfer claim. Matched measured resets do not restore hidden PhysX caches. Reference repeat estimates solver variation.')
            (a.output/'results.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(record), flush=True)
            assert hashlib.sha256(paths[arm].read_bytes()).hexdigest() == hashes[arm]
    env.close()
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush(); os._exit(1)
sys.stdout.flush(); sys.stderr.flush(); os._exit(0)

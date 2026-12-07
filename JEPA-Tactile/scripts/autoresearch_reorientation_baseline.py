"""Prospective harder-goal evaluation; no fitting or test-time pose feedback."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--seed', type=int, default=1)
p.add_argument('--repeats', type=int, default=3)
p.add_argument('--steps', type=int, default=50)
p.add_argument('--angles', type=float, nargs='+', default=[15, -15, 30, -30])
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'fast_shutdown': True, 'limit_cpu_threads': 4},
                    experience=str(ROOT / 'configs/physics-headless.kit'))
try:
    import numpy as np
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.models import load
    from jepa_tactile.reorientation.progress import angular_error, relative_goal
    from jepa_tactile.reorientation.progress_control import ProgressActor

    torch.set_num_threads(2)
    run = ROOT / 'runs/reorientation-progress-v1'
    protocol = json.loads((run / 'protocol.json').read_text())
    choices = json.loads((run / 'ranking-features.json').read_text())['selection']
    source = np.repeat(protocol['grasp_groups']['test'], a.repeats)
    bank = torch.load(ROOT / 'runs/reorientation-bootstrap-v2/stable-grasps.pt',
                      map_location='cuda:0', weights_only=False)
    risk, _ = load(ROOT / f'runs/action-temporal-jepa-v1/models/seed-{a.seed}/jepa_action_k1/model.pt', 'cuda:0')
    risk.requires_grad_(False)
    env = ReorientationEnv(len(source))
    rows, trajectories, hashes = [], {}, {}
    for name in ['jepa--current', 'action-k1--current', 'action-only--current']:
        path = ROOT / choices[name]['paths'][str(a.seed)]
        hashes[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        actor = ProgressActor(path, ROOT)
        for angle in a.angles:
            torch.manual_seed(3300)
            env.restore(bank, source)
            initial = env.score_state()['state'].cpu().numpy().copy()
            target = relative_goal(initial[:, 3:7], angle)
            command = torch.zeros(len(source), 3, device='cuda:0')
            # Existing head has only signed 15-degree training commands. This
            # deliberately measures magnitude transfer; it cannot see angle size.
            command[:, 1] = 1 if angle > 0 else -1
            actor.reset(env.observe(), command)
            dropped = np.zeros(len(source), bool)
            states, actions = [], []
            for step in range(0, a.steps, 5):
                k = min(5, a.steps-step)
                if k != 5:
                    raise ValueError('Steps must be divisible by five')
                action = actor.cem(env.observe(), risk, 5,
                                   0. if name.startswith('action-only') else 5., 3300+step)
                for _ in range(k):
                    history = env.step(action)
                    actor.update(history, action)
                    state = env.score_state()['state'].cpu().numpy().copy()
                    dropped |= np.linalg.norm(state[:, :3]-initial[:, :3], axis=1) >= env.cfg['drop_distance']
                    states.append(state)
                    actions.append(action.cpu().numpy().copy())
            errors = angular_error(state[:, 3:7], target)
            success = (errors <= env.cfg['success_error_degrees']) & ~dropped
            key = f'{name}__{angle:g}'
            trajectories[key+'__initial'] = initial
            trajectories[key+'__goal'] = target
            trajectories[key+'__states'] = np.asarray(states)
            trajectories[key+'__actions'] = np.asarray(actions)
            row = dict(method=name, seed=a.seed, goal_degrees=angle,
                       success_rate=float(success.mean()), error_degrees=float(errors.mean()),
                       drop_rate=float(dropped.mean()), episodes=[dict(grasp_id=int(g),
                       repeat=i % a.repeats, success=bool(s), error_degrees=float(e),
                       dropped=bool(d)) for i, (g, s, e, d) in enumerate(zip(source, success, errors, dropped))])
            rows.append(row)
            (a.output / 'partial.json').write_text(json.dumps(rows, indent=2)+'\n')
            print(json.dumps({k:v for k,v in row.items() if k != 'episodes'}), flush=True)
    np.savez_compressed(a.output / 'trajectories.npz', grasp_id=source, **trajectories)
    (a.output / 'results.json').write_text(json.dumps(dict(rows=rows, checkpoint_sha256=hashes,
        unique_test_grasps=sorted(set(source.tolist())), physical_steps=a.steps,
        interpretation='Signed-15-degree heads; no goal magnitude input; harder angles are transfer diagnostics. '
                       'All held-out grasps included without reference-success filtering. '
                       'Action-only has no risk term, so it is a pipeline baseline, not a pure tactile ablation.',
        success='Final full quaternion error <=5 degrees and no displacement drop during rollout.'), indent=2)+'\n')
    env.close()
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)

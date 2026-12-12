"""Revalidate settled MPC endpoint grasps for the POISE training reset cache."""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
p.add_argument('--manifest', type=Path, required=True)
p.add_argument('--num-envs', type=int, default=192)
p.add_argument('--candidates', type=int, default=384)
p.add_argument('--seed', type=int, default=724)
args = p.parse_args()
args.output.mkdir(parents=True, exist_ok=False)

from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'fast_shutdown': True, 'limit_cpu_threads': 4},
                    experience=str(ROOT/'configs/physics-headless.kit'))

try:
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.poise import task_goal, error_degrees

    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    folders = [ROOT/folder for folder in json.loads(args.manifest.read_text())]
    reference = json.loads((folders[0]/'collection.json').read_text())
    physics, hold = reference['physics'], reference['hold']
    env = ReorientationEnv(args.num_envs, config=physics)
    device = env.device
    bank = torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt', map_location=device, weights_only=False)
    extra = torch.load(ROOT/'runs/mpc-scaffold-grasps-8485189/stable-grasps.pt', map_location=device, weights_only=True)
    split = json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())['grasp_groups']
    allowed = set(split['train']) | set(range(len(bank['base']),len(bank['base'])+len(extra['base'])))
    bank = {key: torch.cat((v, extra[key])) for key, v in bank.items()}
    bins = np.linspace(0, 180, 7)
    eligible = [[] for _ in range(len(bins)-1)]
    for folder in folders:
        record = json.loads((folder/'collection.json').read_text())
        if record['split'] != 'train' or record['physics'] != physics or record['hold'] != hold:
            raise ValueError(f'Incompatible training collection {folder}')
        for path in sorted(folder.glob('episodes-*.npz')):
            with np.load(path) as data:
                cases, success = data['cases'], data['success']
                if not set(cases[:, 0]).issubset(allowed):
                    raise ValueError(f'Found evaluation grasps in {path}')
                for row in np.flatnonzero(success):
                    angle = cases[row,1]
                    band = np.searchsorted(bins[1:-1], abs(angle), side='right')
                    eligible[band].append((path,int(row),int(cases[row,0]),float(angle)))
    selected = []
    quotas = np.full(len(eligible), args.candidates//len(eligible))
    quotas[:args.candidates % len(eligible)] += 1
    for pool, quota in zip(eligible,quotas):
        selected.extend(pool[i] for i in rng.choice(len(pool), quota, replace=False))
    rng.shuffle(selected)
    accepted, provenance = [], []
    for start in range(0,len(selected),env.n):
        real = selected[start:start+env.n]
        batch = real + [real[-1]]*(env.n-len(real))
        paths, rows, grasps, angles = zip(*batch)
        action_cache = {}
        for path in set(paths):
            with np.load(path) as data:
                action_cache[path] = data['actions']
        actions = torch.as_tensor(np.stack([action_cache[path][row] for path,row in zip(paths,rows)]),device=device)
        env.restore(bank, grasps)
        initial = env.object_state()
        goal = task_goal(initial, torch.tensor(angles,device=device,dtype=torch.float32))
        kept = torch.ones(env.n,device=device,dtype=torch.bool)
        for i, command in enumerate(actions.transpose(0,1)):
            for _ in range(min(hold, 50-i*hold)):
                env.step(command)
                kept &= (env.object_state()[:,:3]-initial[:,:3]).norm(dim=-1)<physics['drop_distance']
        checkpoint = env.object_state()
        stable = kept & (error_degrees(checkpoint,goal) <= 12)
        for _ in range(60):
            env.command(env.targets,track_tactile=False)
            state = env.object_state()
            stable &= (state[:,:3]-checkpoint[:,:3]).norm(dim=-1) <= .015
            stable &= error_degrees(state,checkpoint[:,3:7]) <= 8
        state = env.score_state()
        stable &= (state['contacts'] >= 2) & (state['state'][:,10:13].norm(dim=-1)<.5)
        good = stable[:len(real)].nonzero().flatten()
        snapshot = env.snapshot()
        snapshot['base'] = snapshot['targets'].clone()
        # Histories reflect the earlier executed rollout. Resetting a lane starts a fresh history.
        snapshot['history'].zero_()
        accepted.append({key: v[good].cpu() for key,v in snapshot.items()})
        provenance.extend(dict(collection=str(paths[i].parent.relative_to(ROOT)),shard=paths[i].name,
                               row=rows[i],grasp=grasps[i],angle=angles[i]) for i in good.tolist())
        print(json.dumps(dict(attempted=start+len(real),stable=len(provenance))),flush=True)
    if not provenance:
        raise ValueError('No endpoint grasps survived physical stability checks')
    torch.save({key: torch.cat([s[key] for s in accepted]) for key in accepted[0]},args.output/'bank.pt')
    counts = np.histogram([r['angle'] for r in provenance],np.arange(-180,181,30))[0].tolist()
    (args.output/'provenance.json').write_text(json.dumps(dict(split='train',candidates=len(selected),
        stable=len(provenance),signed_bins=list(range(-180,181,30)),counts=counts,rows=provenance),indent=2))
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)

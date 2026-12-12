"""Reconstruct hand motion from saved commands, with exact recorded object poses."""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('evaluation', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('rows', nargs=2, type=int)
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({'headless': True, 'fast_shutdown': True, 'limit_cpu_threads': 4},
                    experience=str(ROOT/'configs/physics-headless.kit'))
try:
    import torch
    from pxr import Usd
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.usd_scene import render_only

    evaluation = json.loads((args.evaluation/'evaluation.json').read_text())
    settings = json.loads((args.evaluation/'settings.json').read_text())
    record = torch.load(settings['evaluate_lewm'], map_location='cpu', weights_only=True)
    rows = [evaluation['episodes'][i] for i in args.rows]
    assert [row['success'] for row in rows] == [True, False]
    assert all(row['angle'] == 60 and row['grasp_id'] == rows[0]['grasp_id'] for row in rows)
    saved = np.load(args.evaluation/'rollouts.npz')
    env = ReorientationEnv(2, config=record['physics'])
    bank = torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',
                      map_location='cuda:0', weights_only=False)
    env.restore(bank, [row['grasp_id'] for row in rows])
    origins = env.scene.env_origins.cpu().numpy()

    def hand_poses():
        return env.hand.data.body_state_w[:, :, :7].cpu().numpy().copy()

    frames = [hand_poses()]
    commands = np.repeat(saved['actions'][args.rows], record['hold'], axis=1)
    states = saved['states'][args.rows]
    for commands_at_tick in commands[:, :states.shape[1]].transpose(1, 0, 2):
        env.step(commands_at_tick)
        frames.append(hand_poses())

    args.output.mkdir(parents=True, exist_ok=False)
    manifest = []
    for lane, (name, row, index) in enumerate(zip(('success', 'failure'), rows, args.rows)):
        stage = Usd.Stage.Open(env.sim.stage.Flatten())
        for child in list(stage.GetPrimAtPath('/World/envs').GetChildren()):
            if child.GetName() != f'env_{lane}':
                stage.RemovePrim(child.GetPath())
        render_only(stage)
        prefix = f'/World/envs/env_{lane}'
        paths = [f'{prefix}/Robot/{body}' for body in env.hand.body_names] + [f'{prefix}/Object']
        assert all(stage.GetPrimAtPath(path).IsValid() for path in paths)
        stage.Export(str(args.output/f'{name}-display.usdc'))
        object_poses = np.vstack((saved['initial'][index, :7], saved['states'][index, :, :7]))
        errors = np.degrees(2 * np.arccos(np.clip(np.abs(object_poses[:, 3:7] @ saved['target'][index]), 0, 1)))
        assert abs(errors[-1] - row['error']) < .1
        object_poses[:, :3] += origins[lane]
        poses = np.concatenate((np.asarray(frames)[:, lane], object_poses[:, None]), axis=1)
        dt = record['physics']['physics_dt'] * record['physics']['decimation']
        np.savez_compressed(args.output/f'{name}-poses.npz', poses=poses, paths=paths,
                            errors=errors, time=np.arange(len(poses)) * dt)
        meta = dict(name=name, title='Successful rollout' if row['success'] else 'Unsuccessful rollout',
                    caption=f"Target: +60° about world Y | Grasp {row['grasp_id']} | Trial {index}",
                    run_label='3× LeWM', end_label='FINAL ERROR ≤ 5°' if row['success'] else 'FINAL ERROR > 5°',
                    success=row['success'], dropped=row['dropped'], final_error_degrees=row['error'],
                    evaluation_row=index, checkpoint_sha256=evaluation['checkpoint_sha256'],
                    object_motion='Recorded validation poses', hand_motion='Replay of recorded commands')
        (args.output/f'{name}.json').write_text(json.dumps(meta, indent=2))
        manifest.append(meta)
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    print(args.output, flush=True)
except Exception:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
os._exit(0)

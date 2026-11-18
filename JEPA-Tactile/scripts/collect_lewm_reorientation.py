"""Collect contiguous, grasp-disjoint tactile trajectories across the full control range."""
import argparse
import json
from pathlib import Path
from isaacgym import gymapi
import numpy as np
import torch
from jepa_tactile.reorientation.gym_env import GymReorientationEnv
from train_tactile_lewm import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('runs/gym-equivalent-v1'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--train-batches',type=int,default=128)
    parser.add_argument('--val-batches',type=int,default=10)
    parser.add_argument('--envs',type=int,default=128)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    config=json.loads(Path('configs/reorientation-v1.json').read_text())
    config['action_scale']=.3
    protocol=json.loads((args.source/'protocol.json').read_text())
    bank_path=args.source/'bootstrap/stable-grasps.pt'
    assert digest(bank_path)==protocol['hashes']['bootstrap/stable-grasps.pt']
    bank=torch.load(bank_path,map_location='cpu',weights_only=False)
    env=GymReorientationEnv(args.envs, config)
    shards=[]
    try:
        for split,batches,seed in [('train',args.train_batches,18321),('validation',args.val_batches,28418)]:
            rng=np.random.default_rng(seed)
            for batch in range(batches):
                ids=rng.choice(protocol['grasp_groups'][split],args.envs)
                env.restore(bank,ids)
                frames=[env.last_force.numpy().copy()]
                poses=[env.score_state()['state'][:,:7].numpy().copy()]
                actions=[]
                hold=rng.choice([1,3,5,5,10,25],args.envs)
                amplitude=rng.choice([.25,.5,.75,1.],(args.envs,1))
                # Include coherent pushes and a small no-motion control cohort.
                amplitude[rng.random(args.envs)<.05]=0.
                action=np.zeros((args.envs,4),dtype='float32')
                for t in range(50):
                    change=t%hold==0
                    action[change]=amplitude[change]*rng.uniform(-1,1,(change.sum(),4))
                    env.step(action)
                    frames.append(env.last_force.numpy().copy())
                    poses.append(env.score_state()['state'][:,:7].numpy().copy())
                    actions.append(action.copy())
                path=args.out/f'{split}-{batch:03d}.npz'
                np.savez_compressed(path,frames=np.stack(frames,1),actions=np.stack(actions,1),
                                    poses=np.stack(poses,1),grasp_id=ids)
                shards.append(dict(file=path.name,split=split,sha256=digest(path)))
                if batch%16==0:
                    print(split,batch,flush=True)
    finally:
        env.close()
    manifest=dict(action_scale=.3,backend='native-isaacgym',protocol_sha256=digest(args.source/'protocol.json'),
                  bank_sha256=digest(bank_path),seeds=[18321,28418],shards=shards,
                  train_transitions=args.train_batches*args.envs*50,validation_transitions=args.val_batches*args.envs*50)
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))


if __name__=='__main__':
    main()

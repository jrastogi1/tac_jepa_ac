"""Training-only hindsight action labels from retained, actually achieved rotations."""
import json
import numpy as np
import torch
from .tactile_ppo import relative_rotvec
from .lewm_control import pose_inputs


def load_hindsight(collection, source, device):
    manifest = json.loads((collection/'manifest.json').read_text())
    assert manifest['backend']=='native-isaacgym' and manifest['action_scale']==.3
    protocol = json.loads((source/'protocol.json').read_text())
    assert manifest['bank_sha256']==protocol['hashes']['bootstrap/stable-grasps.pt']
    X, Y, angles = [], [], []
    for shard in manifest['shards']:
        if shard['split']!='train':
            continue
        with np.load(collection/shard['file']) as data:
            assert set(data['grasp_id']).issubset(protocol['grasp_groups']['train'])
            pose = torch.from_numpy(data['poses'])
            command = torch.from_numpy(data['actions'])
        retained = ((pose[:,:,:3]-pose[:,:1,:3]).norm(dim=-1)<.1).all(1)
        target = pose[:,-1,3:7]
        goal = torch.rad2deg(relative_rotvec(pose[:,0,3:7],target))
        amplitude = goal.norm(dim=-1)
        for t in range(0,50,5):
            stable_action = (command[:,t:t+5]==command[:,t:t+1]).all(-1).all(1)
            eligible = retained & stable_action & (amplitude>=8)
            if eligible.any():
                prev = command[:,t-1] if t else torch.zeros_like(command[:,0])
                features = pose_inputs(pose[:,t,3:7],target,goal,prev,1.-t/50.)
                X.append(features[eligible])
                Y.append(command[eligible,t])
                angles.append(amplitude[eligible])
    if not X:
        raise RuntimeError('Replay contains no retained nontrivial hindsight rotations')
    angles = torch.cat(angles)
    stats = dict(labels=len(angles),angle_quantiles_deg=torch.quantile(angles,torch.tensor([.1,.5,.9])).tolist(),
                 held_steps=5,min_goal_deg=8,split='train',warm_updates=1500,ppo_anchor_weight=.25)
    return torch.cat(X).to(device), torch.cat(Y).to(device), stats

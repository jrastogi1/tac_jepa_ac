"""Empirical goal coverage from retained training trajectories at the 50-step endpoint."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from jepa_tactile.reorientation.lewm_control import goal_panel


def rotations(wxyz):
    return Rotation.from_quat(wxyz[:,[1,2,3,0]])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('collection',type=Path)
    a=p.parse_args()
    manifest=json.loads((a.collection/'manifest.json').read_text())
    endpoints, grasps=[],[]
    for shard in manifest['shards']:
        if shard['split']!='train':
            continue
        with np.load(a.collection/shard['file']) as f:
            state=f['poses']
            retained=(np.linalg.norm(state[:,:,:3]-state[:,:1,:3],axis=-1)<.1).all(1)
            delta=rotations(state[:,-1,3:7])*rotations(state[:,0,3:7]).inv()
            endpoints.append(delta.as_quat()[retained])
            grasps.append(f['grasp_id'][retained])
    endpoints,grasps=np.concatenate(endpoints),np.concatenate(grasps)
    _,goals,labels=goal_panel([0],7123)
    target=Rotation.from_rotvec(np.radians(goals)).as_quat()
    # Compare observations from the same initial grasp only.
    nearest=[]
    for grasp in np.unique(grasps):
        agreement=np.abs(target@endpoints[grasps==grasp].T).max(1)
        nearest.append(np.degrees(2*np.arccos(agreement.clip(0,1))))
    nearest=np.stack(nearest)
    group=np.array([label[0] for label in labels])
    report=dict(grasps=len(nearest),retained_training_episodes=len(grasps),
                within_5deg=float((nearest<=5).mean()),groups={})
    for name in np.unique(group):
        errors=nearest[:,group==name]
        report['groups'][name]=dict(within_5deg=float((errors<=5).mean()),median_nearest_deg=float(np.median(errors)))
    print(json.dumps(report),flush=True)
    (a.collection/'goal-coverage.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()

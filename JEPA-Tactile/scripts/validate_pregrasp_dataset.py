"""Audit every accepted pregrasp demonstration before BC packaging."""
import argparse,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args()
count=0;steps=0;families=set();seen=set();minimum=float('inf');worst_drift=0.
for root in a.inputs:
 for f in sorted((root/'accepted').glob('*.npz')):
  if not f.with_suffix('.json').is_file():continue
  with np.load(f,allow_pickle=False)as z:
   m=json.loads(str(z['metadata']));assert m['valid']
   n=len(z['actions']);bounds=z['bounds'];hold=m.get('acceptance',{}).get('hold_steps',5);threshold=m.get('acceptance',{}).get('min_lift',.04)
   assert z['observations'].shape==(n,1173) and z['actions'].shape==(n,22)
   assert z['forces'].shape==(n+1,368,3) and z['proprio'].shape==(n+1,69)
   assert z['object_states'].shape==(n+1,13) and z['joint_positions'].shape==(n+1,22)
   assert np.isfinite(z['observations']).all() and np.isfinite(z['actions']).all()
   assert (np.abs(z['actions'])<=1.00001).all()
   assert np.min(z['lift_heights'][-hold:])>=threshold and z['opposing'][-hold:].all()
   assert np.max(z['relative_drift'][-hold:])<.035
   assert np.all(z['joint_targets']>=bounds[:,0]-1e-5)and np.all(z['joint_targets']<=bounds[:,1]+1e-5)
   assert z['arm_configuration'].shape==(6,)and z['hand_configuration'].shape==(16,)
   assert z['reset_robot_joint_pos'].shape==z['reset_joint_targets'].shape
   key=str(f.resolve());assert key not in seen;seen.add(key)
   families.add(m['candidate'].get('root_group',str(root)+m['candidate']['root']))
   minimum=min(minimum,float(np.min(z['lift_heights'][-hold:])));worst_drift=max(worst_drift,float(np.max(z['relative_drift'][-hold:])))
   count+=1;steps+=n
print(json.dumps(dict(validated_demonstrations=count,transitions=steps,anchor_families=len(families),minimum_final_hold_lift_m=minimum if count else None,maximum_final_hold_relative_drift_m=worst_drift),indent=2))
if count==0:raise RuntimeError('No accepted demonstration data found')

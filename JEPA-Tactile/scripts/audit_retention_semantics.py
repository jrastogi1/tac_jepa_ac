"""Compare historical retained labels with contact and position definitions."""
import argparse
import json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--old-data',type=Path,required=True)
p.add_argument('--old-index',type=Path,required=True)
p.add_argument('--native-data',type=Path,required=True)
p.add_argument('--native-index',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();report={}
for label,path,index in [('old',a.old_data,a.old_index),('native',a.native_data,a.native_index)]:
 with np.load(path) as f:
  d={k:f[k] for k in ['object_states','next_object_states','next_observations','episode_id','next_retained']}
 with np.load(index) as f:steps=f['step']
 forces=d['next_observations'][:,-1].reshape(-1,4,4,3).sum(2)
 two=(np.linalg.norm(forces,axis=-1)>.05).sum(1)>=2
 position=np.zeros(len(steps),bool);valid=np.zeros(len(steps),bool)
 for episode in np.unique(d['episode_id']):
  m=d['episode_id']==episode;first=np.flatnonzero(m&(steps==0))
  if not len(first):continue
  origin=d['object_states'][first[0],:3]
  position[m]=np.linalg.norm(d['next_object_states'][m,:3]-origin,axis=-1)<.1
  valid[m]=True
 report[label]=dict(recorded_retained_fraction=float(d['next_retained'].mean()),
  two_finger_contact_fraction=float(two.mean()),recorded_matches_two_finger_contact=float((two==d['next_retained']).mean()),
  position_audited_transitions=int(valid.sum()),position_retained_fraction=float(position[valid].mean()),
  recorded_matches_position_retention=float((position[valid]==d['next_retained'][valid]).mean()))
assert report['old']['recorded_matches_two_finger_contact']==1.
assert report['native']['recorded_matches_position_retention']==1.
report['interpretation']='Historical retained meant two-finger contact; native retained meant position within 0.1m. The 54.7%/99.3% figures are not comparable. Both position-based rates are about 99.3%.'
report['learning_scope']='Selected terminal JEPA pretraining loads only forces/actions/splits/IDs, not these labels. PPO rewards compute position drops online. BC uses separate teacher-branch retention labels.'
a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

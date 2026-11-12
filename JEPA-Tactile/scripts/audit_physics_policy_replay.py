"""Replay saved force/action histories to separate inference from physics effects."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from jepa_tactile.reorientation.tactile_ppo import load_actor
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--root',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();torch.set_num_threads(2);rows=[]
files={'old':'old-policy.pt','native':'native-policy.pt','native-fork':'native-fork-policy.pt'}
for folder in ['lab-policies','gym-v2']:
 with np.load(a.root/folder/'policies.npz') as f:
  data={k:f[k] for k in ['initial_history','forces','angles','policy','actions']}
 for name,file in files.items():
  actor,settings=load_actor(a.root/'inputs'/file,'cpu')
  indices=np.flatnonzero(data['policy']==name);maximum=0.
  for batch in np.array_split(indices,4):
   history=torch.from_numpy(data['initial_history'][batch].copy())
   goal=torch.zeros(len(batch),3);goal[:,1]=torch.tensor(data['angles'][batch]/30,dtype=torch.float32)
   previous=torch.zeros(len(batch),4);hidden=None
   with torch.inference_mode():
    for step in range(50):
     mean,hidden=actor(history[:,None],previous[:,None],goal[:,None],hidden)
     if step%settings.get('decision_interval',1)==0:prediction=mean[:,0]
     else:prediction=torch.from_numpy(data['actions'][batch,step-1])
     maximum=max(maximum,float((prediction-torch.from_numpy(data['actions'][batch,step])).abs().max()))
     previous=torch.from_numpy(data['actions'][batch,step])
     history=torch.cat((history[:,1:],torch.from_numpy(data['forces'][batch,step])[:,None]),dim=1)
  assert maximum<3e-5,(folder,name,maximum)
  rows.append(dict(reference_runtime=folder,policy=name,maximum_absolute_action_difference=maximum,passed=True))
a.output.write_text(json.dumps(dict(passed=True,replay_runtime=torch.__version__,rows=rows),indent=2)+'\n')
print(json.dumps(rows,indent=2))

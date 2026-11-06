"""Validate progress sign, explicit goals, history restore and shared split controls."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
import numpy as np,torch
from jepa_tactile.reorientation.progress import *
q=np.array([[1.,0,0,0]])
assert np.allclose(angular_error(q,relative_goal(q,15)),15)
after=relative_goal(q,5);assert np.allclose(progress_labels(q,q,after,15),5)and np.allclose(progress_labels(q,q,after,-15),-5)
assert np.allclose(signed_rotation(q,after),[[0,5,0]])
class Dummy:
 device='cpu'
 def __init__(self):self.history=torch.ones(4,10,16,3)
 def restore(self,snapshot,ids,warmup=0):self.history.zero_()
 def observe(self):return self.history.clone()
snapshot={'history':torch.randn(2,10,16,3)};e=Dummy();restore_causal(e,snapshot,[1,0,0,1]);assert torch.equal(e.history,snapshot['history'][[1,0,0,1]])
p=json.loads((progress_run(ROOT)/'protocol.json').read_text());groups=[set(p['grasp_groups'][x])for x in ('train','validation','test')];assert not any(groups[i]&groups[j]for i in range(3)for j in range(i))
print('PASS: geodesic errors, positive/negative progress signs, explicit goal rotations, signed rotation, causal snapshot-history restoration, and grasp-disjoint splits.')

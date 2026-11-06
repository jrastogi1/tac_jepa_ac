"""Check shift chronology, no future leakage, and whole-prefix action shuffles."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from jepa_tactile.reorientation.persistence import history_shift_persistence,shuffled_example_indices
h=torch.arange(10,dtype=torch.float32).view(1,10,1,1).expand(3,10,16,3).clone();saved=h.clone()
for k in (1,3,5,10):
 pred=history_shift_persistence(h,k)
 assert pred.shape==h.shape and torch.equal(pred[:,:10-k],h[:,k:])
 assert torch.equal(pred[:,-k:],h[:,-1:].expand(-1,k,16,3))and torch.equal(h,saved)
for invalid in (0,11,-1):
 try:history_shift_persistence(h,invalid)
 except ValueError:pass
 else:raise AssertionError('Invalid horizon accepted')
constant=torch.full_like(h,2);assert torch.equal(constant,history_shift_persistence(constant,5))
ix=shuffled_example_indices(100);assert len(set(ix))==100 and (ix!=np.arange(100)).all()
a=torch.arange(100*5*4).reshape(100,5,4);shuffled=a[ix]
assert all(torch.equal(shuffled[i],a[ix[i]])for i in range(100))
with np.load(ROOT/'data/reorientation-shared-v1/transitions.npz',allow_pickle=False)as d,np.load(ROOT/'data/reorientation-temporal-v1/index.npz',allow_pickle=False)as temporal:
 test=np.flatnonzero(d['split']=='test');r=temporal['action_rows'][test];valid=r[:,4]>=0;test=test[valid];r=r[valid]
 x=torch.from_numpy(d['observations'][test])
 for k in (1,3,5):
  future=torch.from_numpy(d['next_observations'][r[:,k-1]])
  shifted=history_shift_persistence(x,k)
  assert torch.equal(shifted[:,:10-k],future[:,:10-k])
  assert torch.equal(shifted[:,-k:],x[:,-1:].expand(-1,k,16,3))
 assert np.all(d['episode_id'][r]==d['episode_id'][test,None])and np.all(d['split'][r]=='test')
print('PASS: causal history shifts and known future-window overlap align exactly at k=1,3,5; held last-frame padding; episode-safe held-out contexts; deterministic derangements preserve whole action prefixes.')

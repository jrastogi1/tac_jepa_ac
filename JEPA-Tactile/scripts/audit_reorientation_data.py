"""Validate shared force histories, causal transitions and grasp-disjoint splits."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser(description=__doc__);p.add_argument('data',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
z=np.load(a.data,allow_pickle=False);x=z['observations'];y=z['next_observations'];n=len(x)
assert x.shape==y.shape==(n,10,16,3);assert np.array_equal(x[:,1:],y[:,:-1]);assert np.isfinite(x).all()and np.isfinite(y).all()
assert z['actions'].shape==(n,4)and np.isfinite(z['actions']).all()and abs(z['actions']).max()<=1
sets={s:set(z['grasp_id'][z['split']==s].tolist())for s in ['train','validation','test']}
assert all(sets.values());assert not(sets['train']&sets['test']or sets['train']&sets['validation']or sets['validation']&sets['test'])
for episode in np.unique(z['episode_id']):assert len(set(z['split'][z['episode_id']==episode]))==1
for k in ['object_states','next_object_states']:
 assert z[k].shape==(n,13)and np.isfinite(z[k]).all();assert np.max(abs(np.linalg.norm(z[k][:,3:7],axis=1)-1))<1e-4
report=dict(passed=True,transitions=n,shape=list(x.shape[1:]),split_counts={s:int((z['split']==s).sum())for s in sets},independent_grasps={s:len(v)for s,v in sets.items()},history_alignment=True,finite=True,bounded_actions=True,sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),force_abs_percentiles_N=np.percentile(abs(x),[95,99,100]).tolist())
(a.output or a.data.parent/'audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))

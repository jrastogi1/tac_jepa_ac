"""Audit actual physical-retention failure onset, excluding already-lost states."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from jepa_tactile.reorientation.models import load
from jepa_tactile.reorientation.supervised_diagnostics import EventHead,binary_metrics
r=ROOT/'runs/jepa-supervised-diagnostics-v1';torch.set_num_threads(2)
with np.load(ROOT/'data/contact-slip-measured-v1/transitions.npz')as f:data={k:f[k]for k in ('observations','actions','retained','next_retained','split')}
val=np.flatnonzero(data['split']=='validation');test=np.flatnonzero(data['split']=='test');pack=np.load(r/'measured-contact/predictions.npz');path=r/'measured-contact/results.json';result=json.loads(path.read_text());result['rows']=[x for x in result['rows']if x['event']!='physical_retention_loss_onset']
for seed in (1,2,3):
 model,_=load(ROOT/f'runs/action-temporal-jepa-v1/models/seed-{seed}/jepa_action_k1/model.pt');model.requires_grad_(False);ck=torch.load(r/f'event-contact/seed-{seed}/action-k1/head.pt',map_location='cpu',weights_only=False);head=EventHead();head.load_state_dict(ck['head'])
 with torch.no_grad():
  z=model.encode(torch.as_tensor(data['observations'][val]));a=torch.as_tensor(data['actions'][val]);p=(head(z,a)*ck['extra']['platt_scale']+ck['extra']['platt_bias']).sigmoid().numpy()[:,2];_,old=model.dynamics(z,a);old=(1-old.sigmoid()).numpy()
 masks=data['retained'][val];truth=~data['next_retained'][val];testmask=data['retained'][test];testtruth=~data['next_retained'][test];predictions=pack[f'events__seed{seed}']
 for estimator,vp,tp in [('new_event_head',p,predictions[:,5]),('original_contact_head',old,predictions[:,6])]:
  scores=[]
  for threshold in np.linspace(.01,.99,99):
   m=binary_metrics(vp[masks],truth[masks],threshold);pr=m['precision'];rec=m['recall'];scores.append(5*pr*rec/max(4*pr+rec,1e-12))
  threshold=float(np.linspace(.01,.99,99)[np.argmax(scores)]);result['rows'].append(dict(seed=seed,event='physical_retention_loss_onset',estimator=estimator,**binary_metrics(tp[testmask],testtruth[testmask],threshold)))
result['onset_audit']='Physical retention-loss onset is evaluated only while currently physically retained; already-lost states are excluded. Both threshold choices use only validation onset labels.'
path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print('PASS: actual retention-loss onset evaluation added, excluding already-lost states.')

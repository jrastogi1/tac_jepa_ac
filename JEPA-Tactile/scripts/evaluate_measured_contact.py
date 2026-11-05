"""Measured contact-loss/slip/instability PR and frozen physical-risk ablations."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from scipy.stats import spearmanr
from jepa_tactile.reorientation.models import load
from jepa_tactile.reorientation.supervised_diagnostics import EventHead,event_labels,binary_metrics
r=ROOT/'runs/jepa-supervised-diagnostics-v1';out=r/'measured-contact';out.mkdir(exist_ok=False);torch.set_num_threads(2)
with np.load(ROOT/'data/contact-slip-measured-v1/transitions.npz')as f:data={k:f[k]for k in f.files}
labels,risk=event_labels(data);val=np.flatnonzero(data['split']=='validation');test=np.flatnonzero(data['split']=='test');train=np.flatnonzero(data['split']=='train');assert not set(data['grasp_id'][test])&set(data['grasp_id'][train]);events=['contact_loss_onset','measured_tangential_slip','grasp_instability'];rows=[];ranking=[];arrays={}
pack=np.load(r/'physical/counterfactuals.npz');groups=np.unique(pack['grasp_id']);count=len(groups);population=64;truth=pack['physical_cost'].reshape(count,population)
for seed in (1,2,3):
 model,_=load(ROOT/f'runs/action-temporal-jepa-v1/models/seed-{seed}/jepa_action_k1/model.pt','cuda');model.requires_grad_(False);ck=torch.load(r/f'event-contact/seed-{seed}/action-k1/head.pt',map_location='cuda',weights_only=False);head=EventHead().to('cuda');head.load_state_dict(ck['head']);head.eval()
 with torch.no_grad():
  x=model.encode(torch.as_tensor(data['observations'],device='cuda'));actions=torch.as_tensor(data['actions'],device='cuda');prob=(head(x,actions)*ck['extra']['platt_scale']+ck['extra']['platt_bias']).sigmoid().cpu().numpy();_,logit=model.dynamics(x,actions);old=(1-logit.sigmoid()).cpu().numpy()
 for k,name in enumerate(events):
  vm=risk[val]if k==0 else np.ones(len(val),bool);scores=[]
  for threshold in np.linspace(.01,.99,99):
   mm=binary_metrics(old[val][vm],labels[val][vm,k],threshold);p=mm['precision'];re=mm['recall'];scores.append(5*p*re/max(4*p+re,1e-12))
  old_threshold=float(np.linspace(.01,.99,99)[np.argmax(scores)]);mask=risk[test]if k==0 else np.ones(len(test),bool)
  for estimator,values,threshold in [('new_event_head',prob[test][mask,k],ck['extra']['thresholds'][k]),('original_contact_head',old[test][mask],old_threshold)]:
   rows.append(dict(seed=seed,event=name,estimator=estimator,**binary_metrics(values,labels[test][mask,k],threshold)))
 with torch.no_grad():
  z=model.encode(torch.as_tensor(pack['before_history'],device='cuda'));goal=np.load(ROOT/'data/reorientation-goals-v1/references.npz')['goal_history'][pack['grasp_id']];g=model.encode(torch.as_tensor(goal,device='cuda'));act=torch.as_tensor(pack['actions'],device='cuda');pred,logit=model.dynamics(z,act)
  raw=np.load(ROOT/'data/reorientation-shared-v1/transitions.npz');calx=raw['observations'][raw['split']=='train'];scale=float((2*model.encode(torch.as_tensor(calx,device='cuda')).var(0).mean()).clamp_min(1e-6));distance=(pred-g).square().mean(-1)/scale;newprob=(head(z,act)*ck['extra']['platt_scale']+ck['extra']['platt_bias']).sigmoid();costs={'no_contact_penalty':distance,'original_contact_penalty':distance+2*torch.sigmoid(-logit),'measured_event_penalty':distance+2*newprob.max(-1).values}
  for mode,cost in costs.items():
   v=cost.cpu().numpy().reshape(count,population);corr=[];regret=[]
   for predicted,actual in zip(v,truth):corr.append(float(spearmanr(predicted,actual).statistic)if predicted.std()>1e-8 else 0.);regret.append(float(actual[predicted.argmin()]-actual.min()))
   ranking.append(dict(seed=seed,mode=mode,action_ranking_spearman=float(np.mean(corr)),best_action_regret_degrees=float(np.mean(regret)),per_grasp_correlation=corr,per_grasp_regret=regret));arrays[f'ranking__{seed}__{mode}']=v
 arrays[f'events__seed{seed}']=np.c_[labels[test],prob[test],old[test],risk[test]]
np.savez_compressed(out/'predictions.npz',test_rows=test,grasp_id=data['grasp_id'][test],**arrays)
report=dict(rows=rows,ranking_rows=ranking,physical_grasps=groups.tolist(),test_examples=len(test),test_grasps=np.unique(data['grasp_id'][test]).tolist(),label_definitions=ck['extra']['label_definitions'],slip_measurement='Relative object/hand tangential rigid-body velocity at averaged loaded pair contact points; normal force >0.05 N and tangential speed >0.02 m/s. Added contact-point telemetry is used only for training/evaluation labels; original force observations and actions remain actor inputs.',event_thresholds='Both heads use validation-only thresholds maximizing F2, separately for each event. AP is threshold-free.',physics='Same nominal object and simulator parameters; only contact-point reporting enabled during separate label collection',ranking='Identical cached physical candidate outcomes from B; only the contact penalty is changed')
(out/'results.json').write_text(json.dumps(report,indent=2)+'\n');print('COMPLETE measured contact evaluation',flush=True)

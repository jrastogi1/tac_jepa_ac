"""Strict held-out grasp/object probe, cost-calibration and contact-event tests."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from scipy.stats import spearmanr
from jepa_tactile.reorientation.models import load
from jepa_tactile.reorientation.supervised_diagnostics import *
torch.set_num_threads(2);r=ROOT/'runs/jepa-supervised-diagnostics-v1';out=r/'offline';out.mkdir(exist_ok=True);rows=[];arrays={};old_threshold_cache={}
with np.load(ROOT/'data/reorientation-shared-v1/transitions.npz')as f:training_grasps=set(f['grasp_id'][f['split']=='train'])
for domain,file in [('nominal','reorientation-shared-v1'),('unseen-large','diagnostic-unseen-large-matched-v1'),('unseen-aspect','diagnostic-unseen-aspect-matched-v1')]:
 with np.load(ROOT/f'data/{file}/transitions.npz',allow_pickle=False)as f:data={k:f[k]for k in f.files}
 ix=np.flatnonzero(data['split']=='test');assert not training_grasps&set(data['grasp_id'][ix]);q=data['object_states'][ix,3:7];labels,at_risk=event_labels(data);use_stable=at_risk[ix];groups=data['grasp_id'][ix];observations=torch.as_tensor(data['observations'][ix],device='cuda');actions=torch.as_tensor(data['actions'][ix],device='cuda')
 for seed in (1,2,3):
  for kind in ('jepa','action-k1','mae','raw'):
   probe=torch.load(r/f'probe/seed-{seed}/{kind}/head.pt',map_location='cuda',weights_only=False);model,ck=load(probe['metrics']['source'],'cuda');model.requires_grad_(False)
   with torch.no_grad():
    x=model.encode(observations);head=OrientationProbe(x.shape[-1]).to('cuda');head.load_state_dict(probe['head']);mlp=six_quaternion(head(x).cpu().numpy());design=torch.cat((x,torch.ones(len(x),1,device='cuda')),1);linear=six_quaternion((design@probe['extra']['ridge_weights'].to('cuda')).cpu().numpy());constant=np.broadcast_to(probe['extra']['constant_quaternion'],q.shape)
   for name,prediction in [('mlp',mlp),('linear',linear),('constant',constant)]:
    per_grasp=[dict(grasp_id=int(g),**orientation_metrics(prediction[groups==g],q[groups==g]))for g in np.unique(groups)]
    row=dict(experiment='A',domain=domain,seed=seed,kind=kind,probe=name,examples=len(ix),retained_contact_rich_examples=int(use_stable.sum()),all=orientation_metrics(prediction,q),retained_contact_rich=orientation_metrics(prediction[use_stable],q[use_stable])if use_stable.any()else None,per_grasp=per_grasp);rows.append(row)
    arrays[f'A__{domain}__{seed}__{kind}__{name}']=angle(prediction,q)
   if kind!='action-k1':continue
   cost=torch.load(r/f'cost/seed-{seed}/action-k1/head.pt',map_location='cuda',weights_only=False);head=AngularCost().to('cuda');head.load_state_dict(cost['head']);rng=np.random.default_rng(7751);i=rng.integers(len(ix),size=8000);j=np.array([rng.choice(np.flatnonzero(groups==groups[k]))for k in i]);truth=angle(q[i],q[j])
   with torch.no_grad():pred=head(x[i],x[j]).cpu().numpy();distance=(x[i]-x[j]).square().mean(-1).cpu().numpy()
   cal=cost['extra']['latent_distance_angular_calibration'];calibrated=(cal[0]*distance+cal[1]).clip(0,180);constant=np.full_like(truth,cost['extra']['constant_angle_degrees'])
   for name,value in [('angular_head',pred),('calibrated_latent_distance',calibrated),('constant',constant)]:
    error=np.abs(value-truth);corr=float(spearmanr(value,truth).statistic)if np.ptp(value)>1e-8 and np.ptp(truth)>1e-8 else None;rows.append(dict(experiment='B',domain=domain,seed=seed,kind=kind,estimator=name,examples=len(truth),angular_mae_degrees=float(error.mean()),median_absolute_error_degrees=float(np.median(error)),spearman=corr,target_mean_degrees=float(truth.mean()),per_grasp=[dict(grasp_id=int(g),angular_mae_degrees=float(error[groups[i]==g].mean()))for g in np.unique(groups)]));arrays[f'B__{domain}__{seed}__{name}']=np.stack((truth,value),1)
   event=torch.load(r/f'event/seed-{seed}/action-k1/head.pt',map_location='cuda',weights_only=False);head=EventHead().to('cuda');head.load_state_dict(event['head'])
   with torch.no_grad():prob=(head(x,actions)*event['extra']['platt_scale']+event['extra']['platt_bias']).sigmoid().cpu().numpy();_,oldlogit=model.dynamics(x,actions);old=(1-oldlogit.sigmoid()).cpu().numpy()
   if domain=='nominal':
    vi=np.flatnonzero(data['split']=='validation')
    with torch.no_grad():vz=model.encode(torch.as_tensor(data['observations'][vi],device='cuda'));_,vl=model.dynamics(vz,torch.as_tensor(data['actions'][vi],device='cuda'));vold=(1-vl.sigmoid()).cpu().numpy()
    thresholds=[]
    for kk in range(3):
     use=at_risk[vi]if kk==0 else np.ones(len(vi),bool);scores=[]
     for threshold in np.linspace(.01,.99,99):
      mm=binary_metrics(vold[use],labels[vi][use,kk],threshold);pr=mm['precision'];re=mm['recall'];scores.append(5*pr*re/max(4*pr+re,1e-12))
     thresholds.append(float(np.linspace(.01,.99,99)[np.argmax(scores)]))
    old_threshold_cache[seed]=thresholds
   for k,name in enumerate(('contact_loss_onset','downward_slip_proxy','grasp_instability')):
    mask=at_risk[ix]if k==0 else np.ones(len(ix),bool);truth=labels[ix][mask,k];pvalue=prob[mask,k];threshold=event['extra']['thresholds'][k];rows.append(dict(experiment='C',domain=domain,seed=seed,event=name,estimator='new_event_head',**binary_metrics(pvalue,truth,threshold),per_grasp=[dict(grasp_id=int(g),**binary_metrics(pvalue[groups[mask]==g],truth[groups[mask]==g],threshold))for g in np.unique(groups[mask])]))
    rows.append(dict(experiment='C',domain=domain,seed=seed,event=name,estimator='original_contact_head',**binary_metrics(old[mask],truth,old_threshold_cache[seed][k])))
   arrays[f'C__{domain}__{seed}']=np.c_[labels[ix],prob,old,at_risk[ix]]
 np.savez_compressed(out/f'{domain}-context-labels.npz',rows=ix,grasp_id=groups,quaternion=q,retained_contact_rich=use_stable)
np.savez_compressed(out/'predictions.npz',**arrays)
(out/'results.json').write_text(json.dumps(dict(rows=rows,training='Only nominal training rows; no OOD data used for fitting, selection or calibration',domains=['nominal unseen grasp IDs','unseen larger cuboid geometry','unseen altered cuboid aspect ratios'],slip='Downward-motion proxy; true interfacial slip is not measured'),indent=2)+'\n');print('COMPLETE offline held-out evaluations',len(rows),flush=True)

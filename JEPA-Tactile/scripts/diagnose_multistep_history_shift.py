"""Held-out causal history-shift, persistence and action-intervention tests."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from jepa_tactile.reorientation.models import OutcomeModel,load
from jepa_tactile.reorientation.temporal import ActionTemporalPredictor
from jepa_tactile.reorientation.persistence import history_shift_persistence,shuffled_example_indices
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--seed',type=int,required=True);p.add_argument('--models',type=Path,default=ROOT/'runs/action-temporal-jepa-3000-v1/evaluation-v1/models');a=p.parse_args();torch.set_num_threads(2)
with np.load(ROOT/'data/reorientation-shared-v1/transitions.npz',allow_pickle=False)as f:data={k:f[k]for k in ('observations','next_observations','actions','split','episode_id','grasp_id')}
index=np.load(ROOT/'data/reorientation-temporal-v1/index.npz',allow_pickle=False);test=np.flatnonzero(data['split']=='test');global_rows=index['action_rows'][test];keep=global_rows[:,4]>=0;ix=test[keep];rr=global_rows[keep]
assert np.all(data['split'][rr]=='test')and np.all(data['episode_id'][rr]==data['episode_id'][ix,None])
assert np.array_equal(data['observations'][ix,1:],data['next_observations'][rr[:,0],:-1])
x=torch.as_tensor(data['observations'][ix],device=a.device);raw_targets={k:torch.as_tensor(data['next_observations'][rr[:,k-1]],device=a.device)for k in (1,3,5)};seq=torch.as_tensor(data['actions'][rr],device=a.device)
donors=shuffled_example_indices(len(ix));shuffled=seq[torch.as_tensor(donors,device=a.device)];grasp=data['grasp_id'][ix];rows=[];arrays={}

def per_example(pred,target):return (pred-target).square().mean(-1)
def stats(z):
 c=z-z.mean(0);ev=torch.linalg.eigvalsh((c.T@c/(len(z)-1)).double()).clamp_min(0);q=ev/ev.sum().clamp_min(1e-30)
 return dict(mean_variance=float(z.var(0).mean()),effective_rank=float(torch.exp(-(q*q.clamp_min(1e-30).log()).sum())))

def collect(arm,stage,k,correct,permuted,zero,persistence,shift,target):
 errors={name:per_example(pred,target).cpu().numpy()for name,pred in [('correct',correct),('shuffled',permuted),('zero',zero),('persistence',persistence),('history_shift',shift)]}
 mse={name:float(value.mean())for name,value in errors.items()};sensitivity=float((correct-permuted).square().mean().sqrt())
 def metrics(selection):
  v={name:float(value[selection].mean())for name,value in errors.items()}
  return dict(**{f'{name}_mse':value for name,value in v.items()},prediction_over_persistence=v['correct']/max(v['persistence'],1e-12),prediction_over_history_shift=v['correct']/max(v['history_shift'],1e-12),shuffled_over_correct=v['shuffled']/max(v['correct'],1e-12),shuffle_minus_correct_mse=v['shuffled']-v['correct'])
 row=dict(arm=arm,seed=a.seed,stage=stage,horizon=k,examples=len(ix),target_latent=stats(target),action_sensitivity_shuffle_rms=sensitivity,action_prefix_changed_fraction=float((seq[:,:k]!=shuffled[:,:k]).any(-1).any(-1).float().mean()),**metrics(np.ones(len(ix),dtype=bool)),per_grasp=[dict(grasp_id=int(g),examples=int((grasp==g).sum()),**metrics(grasp==g))for g in np.unique(grasp)])
 rows.append(row)
 for key,value in errors.items():arrays[f'{arm}__{stage}__k{k}__{key}']=value
 print(json.dumps({key:value for key,value in row.items()if key!='per_grasp'}),flush=True)

sources={'sum-3000':ROOT/f'runs/action-temporal-jepa-3000-v1/sum-continued/seed-{a.seed}/pretraining.pt','mean-3000':ROOT/f'runs/action-temporal-jepa-3000-v1/mean-fresh/seed-{a.seed}/pretraining.pt','action-k1':ROOT/f'runs/action-temporal-jepa-v1/pretraining/seed-{a.seed}/jepa_action_k1/pretraining.pt'}
with torch.no_grad():
 for arm,path in sources.items():
  checkpoint=torch.load(path,map_location=a.device,weights_only=False);m=OutcomeModel(checkpoint['kind']).to(a.device);m.load_state_dict(checkpoint['model']);m.eval();teacher=type(m.encoder)().to(a.device);teacher.load_state_dict(checkpoint['teacher']);teacher.eval();predictor=ActionTemporalPredictor().to(a.device);predictor.load_state_dict(checkpoint['predictor']);predictor.eval()
  px=m.preprocess(x);z=m.encoder(px);persistent=teacher(px)
  for k in checkpoint['metrics']['horizons']:
   target=teacher(m.preprocess(raw_targets[k]));shift=teacher(history_shift_persistence(px,k));correct=predictor(z,seq[:,:k],k);permuted=predictor(z,shuffled[:,:k],k);zero=predictor(z,torch.zeros_like(seq[:,:k]),k)
   collect(arm,'pretraining_predictor',k,correct,permuted,zero,persistent,shift,target)
  downstream,dc=load(a.models/f'seed-{a.seed}'/arm/'model.pt',a.device)
  assert dc['metrics']['seed']==a.seed and dc['metrics']['dynamics_updates']==2500
  assert all(torch.equal(value,downstream.encoder.state_dict()[key])for key,value in m.encoder.state_dict().items())
  z=downstream.encode(x);target=downstream.encode(raw_targets[1]);correct,contact=downstream.dynamics(z,seq[:,0]);permuted,_=downstream.dynamics(z,shuffled[:,0]);zero,_=downstream.dynamics(z,torch.zeros_like(seq[:,0]));shift=downstream.encode(history_shift_persistence(x,1))
  collect(arm,'downstream_dynamics',1,correct,permuted,zero,z,shift,target)
  truth=(raw_targets[1][:,-1].reshape(-1,4,4,3).sum(2).norm(dim=-1)>.05).sum(1)>=2
  rows[-1]['contact_retention_accuracy']=float(((contact>=0)==truth).float().mean())
a.output.mkdir(parents=True,exist_ok=False)
np.savez_compressed(a.output/'per-example-errors.npz',context_rows=ix,grasp_id=grasp,episode_id=data['episode_id'][ix],action_donor_rows=ix[donors],**arrays)
report=dict(split='test',seed=a.seed,examples=len(ix),test_grasps=np.unique(grasp).tolist(),context_rows_sha256=hashlib.sha256(ix.tobytes()).hexdigest(),action_donors_sha256=hashlib.sha256(donors.tobytes()).hexdigest(),history_shift_definition='Drop oldest k frames; append k repeats of last observed force; encode with the target encoder',ordinary_persistence_definition='Current unmasked target-encoder history embedding',action_shuffle_definition='Fixed example derangement of whole ordered action sequences; same donors across seeds, arms, horizons and stages',pretraining_target_encoder='EMA teacher; context uses unmasked online encoder; raw latent units',downstream_target_encoder='Frozen online encoder with training-set latent normalization; one-step dynamics',rows=rows)
(a.output/'results.json').write_text(json.dumps(report,indent=2)+'\n')

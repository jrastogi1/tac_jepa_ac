"""Pose-free prediction, action sensitivity and collapse checks on held-out data."""
import argparse,json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch.nn import functional as F
from jepa_tactile.reorientation.models import load
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--models',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(2)
with np.load(a.data,allow_pickle=False)as f:data={k:f[k]for k in ['observations','next_observations','actions','split','episode_id']}
ix=np.flatnonzero(data['split']=='test');x=torch.as_tensor(data['observations'][ix],device='cuda:0');y=torch.as_tensor(data['next_observations'][ix],device='cuda:0');actions=torch.as_tensor(data['actions'][ix],device='cuda:0');rows=[]
for path in sorted(a.models.rglob('model.pt')):
 model,ckpt=load(path,'cuda:0');metrics=ckpt['metrics']
 with torch.no_grad():
  z=model.encode(x);target=model.encode(y);pred,contact=model.dynamics(z,actions);zero,_=model.dynamics(z,torch.zeros_like(actions));shuffled,_=model.dynamics(z,actions.flip(0));mse=F.mse_loss(pred,target);persistence=F.mse_loss(z,target)
  raw=model.encoder(model.preprocess(x));center=raw-raw.mean(0);cov=center.T@center/(len(raw)-1);ev=torch.linalg.eigvalsh(cov).clamp_min(0);prob=ev/ev.sum().clamp_min(1e-12)
  truth=(y[:,-1].reshape(-1,4,4,3).sum(2).norm(dim=-1)>.05).sum(1)>=2
  row=dict(kind=metrics['kind'],seed=metrics['seed'],test_transitions=len(ix),normalized_latent_variance=float(z.var(0).mean()),raw_latent_mean_std=float(raw.std(0).mean()),raw_latent_min_std=float(raw.std(0).min()),effective_rank=float(torch.exp(-(prob*prob.clamp_min(1e-12).log()).sum())),next_latent_mse=float(mse),persistence_mse=float(persistence),mse_to_persistence_ratio=float(mse/persistence.clamp_min(1e-12)),mse_normalized_by_target_variance=float(mse/target.var(0).mean().clamp_min(1e-12)),zero_action_mse=float(F.mse_loss(zero,target)),shuffled_action_mse=float(F.mse_loss(shuffled,target)),action_sensitivity_zero_rms=float((pred-zero).square().mean().sqrt()),action_sensitivity_shuffle_rms=float((pred-shuffled).square().mean().sqrt()),retention_prediction_accuracy=float(((contact>=0)==truth).float().mean()),always_retained_accuracy=float(truth.float().mean()),final_parameters=sum(p.numel()for p in model.parameters()))
  rows.append(row);print(json.dumps(row),flush=True)
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(dict(split='test',inputs='Only force histories and actions; no object labels',rows=rows),indent=2)+'\n')

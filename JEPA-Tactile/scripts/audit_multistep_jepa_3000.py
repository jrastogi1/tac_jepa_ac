"""Audit completed matched runs and save their checkpoint provenance."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/action-temporal-jepa-3000-v1'
summary=[]
for seed in (1,2,3):
 arms={}
 for arm in ('sum-continued','mean-fresh'):
  p=RUN/arm/f'seed-{seed}';m=json.loads((p/'metrics.json').read_text());arms[arm]=m
  assert m['updates']==3000 and m['batch']==256 and m['seed']==seed
  assert m['reduction']==('sum'if arm=='sum-continued'else'mean')
  assert [r['updates']for r in m['history']]==[1,*range(100,3001,100)]
  assert [r['updates']for r in m['validation_history']]==[0,1,*range(100,3001,100)]
  for r in m['history']:
   assert abs(r['loss']-(r['predictor_loss']+r['variance_regularizer']+r['weighted_covariance_regularizer']))<1e-5
   assert set(r['horizon_mse'])=={'1','3','5'}
  for r in m['validation_history']:
   for h in r['horizons'].values():
    assert h['ema_target']['mean_variance']>0 and 1<=h['ema_target']['effective_rank']<=32
    assert np.isfinite(h['prediction_over_persistence'])
  ck=torch.load(p/'pretraining.pt',map_location='cpu',weights_only=False)
  assert all(int(v['step'])==3000 for v in ck['optimizer']['state'].values())
  if arm=='sum-continued':
   assert m['replay_verified_exact'] and m['optimizer_state_reconstructed'] and m['resumed_at_updates']==1500
   original=torch.load(m['resume_source'],map_location='cpu',weights_only=False)
   boundary=torch.load(p/'resume-boundary.pt',map_location='cpu',weights_only=False)
   for part in ('model','predictor','teacher'):
    assert all(torch.equal(v,boundary[part][k])for k,v in original[part].items())
   assert hashlib.sha256(Path(m['resume_source']).read_bytes()).hexdigest()==m['resume_source_sha256']
  summary.append(dict(arm=arm,seed=seed,updates=m['updates'],checkpoint=str((p/'pretraining.pt').relative_to(ROOT)),checkpoint_sha256=hashlib.sha256((p/'pretraining.pt').read_bytes()).hexdigest(),training_seconds=m['training_seconds'],diagnostic_seconds=m['diagnostic_seconds'],exact_legacy_resume=m['replay_verified_exact']))
 for field in ('initial_encoder_sha256','initial_predictor_sha256','initial_context_batch_sha256','initial_context_mask_sha256','diagnostic_rows_sha256','dataset_sha256','temporal_index_sha256'):
  assert arms['sum-continued'][field]==arms['mean-fresh'][field],field
assert len({json.loads((RUN/arm/f'seed-{s}'/'metrics.json').read_text())['diagnostic_rows_sha256']for arm in ('sum-continued','mean-fresh')for s in (1,2,3)})==1
result=dict(status='complete',slurm_training_array='8170199',seeds=[1,2,3],updates=3000,checks='Loss decomposition, finite per-horizon EMA/persistence diagnostics, matched initialization/masks/data/validation contexts, exact original boundary tensors and recovered AdamW, 3,000 optimizer steps for all six runs',runs=summary)
(RUN/'workflow.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS: all six checkpoints completed 3,000 updates; matched inputs and diagnostics; exact original continuation; original checkpoints preserved.')

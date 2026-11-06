"""Check horizon averaging, diagnostics, and exact legacy optimizer replay."""
import copy,json,subprocess,sys,tempfile
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from jepa_tactile.reorientation.models import Encoder
from jepa_tactile.reorientation.temporal import ActionTemporalPredictor,pretraining_loss,regularization_components

torch.set_num_threads(2);torch.manual_seed(23)
e=Encoder();t=copy.deepcopy(e);p=ActionTemporalPredictor()
x=torch.randn(16,10,16,3);targets={k:torch.randn_like(x)for k in (1,3,5)};actions=torch.randn(16,5,4);valid=torch.ones(16,5,dtype=torch.bool);valid[-2:,2:]=False;mask=torch.ones(16,10,16,1,dtype=torch.bool)
summed,details,z=pretraining_loss(e,t,p,x,targets,actions,valid,(1,3,5),mask)
mean,_,_=pretraining_loss(e,t,p,x,targets,actions,valid,(1,3,5),mask,reduction='mean')
v,c=regularization_components(z);reg=v+.01*c
assert torch.allclose(mean,reg+sum(d['loss']for d in details.values())/3)
assert torch.allclose(summed,reg+sum(d['loss']for d in details.values()))
sg=torch.autograd.grad(summed,list(p.parameters()),retain_graph=True);mg=torch.autograd.grad(mean,list(p.parameters()))
assert all(torch.allclose(a/3,b,atol=1e-7)for a,b in zip(sg,mg))
with tempfile.TemporaryDirectory()as directory:
 d=Path(directory);common=['--data','data/reorientation-shared-v1/transitions.npz','--index','data/reorientation-temporal-v1/index.npz','--variant','jepa_action_multi','--seed','1','--batch','8','--normalization-from','runs/reorientation-v3/size-20000/seed-1/jepa/model.pt']
 def run(script,out,extra):subprocess.run([sys.executable,script,*common,'--output',str(out),*extra],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
 run('scripts/pretrain_action_temporal_jepa.py',d/'legacy',['--updates','3'])
 run('scripts/train_multistep_jepa_3000.py',d/'continued',['--updates','5','--log-every','1','--resume',str(d/'legacy/pretraining.pt')])
 run('scripts/train_multistep_jepa_3000.py',d/'uninterrupted',['--updates','5','--log-every','1'])
 run('scripts/train_multistep_jepa_3000.py',d/'normalized',['--updates','3','--log-every','1','--reduction','mean'])
 cont=torch.load(d/'continued/pretraining.pt',weights_only=False);full=torch.load(d/'uninterrupted/pretraining.pt',weights_only=False)
 for label in ('model','predictor','teacher'):
  assert all(torch.equal(v,full[label][k])for k,v in cont[label].items())
 assert cont['metrics']['replay_verified_exact']
 for name in ('continued','normalized'):
  metrics=json.loads((d/name/'metrics.json').read_text())
  for record in metrics['validation_history']:
   for h in record['horizons'].values():
    assert np.isfinite(h['ema_target']['mean_variance'])and 1<=h['ema_target']['effective_rank']<=32.00001
    assert abs(h['prediction_over_persistence']-h['prediction_mse']/max(h['persistence_mse'],1e-12))<1e-4
  assert metrics['diagnostic_split']=='validation'
print('PASS: exact three-horizon averaging and predictor gradients; legacy replay reconstructs state exactly; continued and uninterrupted training match; finite EMA variance/rank and per-horizon persistence ratios; separate regularizers.')

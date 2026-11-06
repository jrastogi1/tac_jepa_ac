"""Explicitly supervised goal-cost ablation; never modifies primary models."""
import argparse,sys,json,copy,time,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch.nn import functional as F
from jepa_tactile.reorientation.models import load,GoalHead
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--models',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--updates',type=int,default=1500);a=p.parse_args()
torch.set_num_threads(2);z=np.load(a.data,allow_pickle=False)
for file in sorted(a.models.rglob('model.pt')):
 model,ckpt=load(file,'cuda:0');metrics=ckpt['metrics'];seed=metrics['seed'];torch.manual_seed(seed);rng=np.random.default_rng(seed);start=time.monotonic()
 if metrics['kind']=='jepa_shuffled':
  source=file.parent.parent/'jepa/goal-head.pt';shutil.copy2(source,file.parent/'goal-head.pt');continue
 for p in model.parameters():p.requires_grad_(False)
 from jepa_tactile.reorientation.data import training_indices
 train=training_indices(z,metrics);val=np.flatnonzero(z['split']=='validation')
 with torch.no_grad():
  tx=model.encode(torch.as_tensor(z['observations'][train],device='cuda:0'));vx=model.encode(torch.as_tensor(z['observations'][val],device='cuda:0'))
 tq=z['object_states'][train,3:7];vq=z['object_states'][val,3:7];groups=z['grasp_id'][train];vgroups=z['grasp_id'][val]
 pools={g:np.flatnonzero(groups==g)for g in np.unique(groups)};vpools={g:np.flatnonzero(vgroups==g)for g in np.unique(vgroups)}
 def pairs(g,pool,n):
  first=rng.integers(len(g),size=n);second=np.array([rng.choice(pool[g[i]])for i in first]);return first,second
 def target(q,i,j):return torch.as_tensor(np.rad2deg(2*np.arccos(np.clip(abs((q[i]*q[j]).sum(1)),0,1)))/15,device='cuda:0',dtype=torch.float32)
 vi,vj=pairs(vgroups,vpools,4096);vt=target(vq,vi,vj);head=GoalHead(model.dim).to('cuda:0');opt=torch.optim.AdamW(head.parameters(),lr=3e-4);best=float('inf');history=[];saved=None
 for step in range(a.updates):
  i,j=pairs(groups,pools,512);truth=target(tq,i,j);pred=head(tx[i],tx[j]);loss=F.smooth_l1_loss(pred,truth)
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5);opt.step()
  if step%100==0 or step==a.updates-1:
   with torch.no_grad():score=float((head(vx[vi],vx[vj])-vt).abs().mean()*15)
   history.append(dict(step=step,loss=float(loss),validation_angle_mae_degrees=score))
   if score<best:best=score;saved=copy.deepcopy(head.state_dict())
 report=dict(kind=metrics['kind'],seed=seed,training_transitions=metrics['training_transitions'],supervision='Simulator orientation labels train a separate angular goal-cost head on same-grasp pairs; encoder and dynamics stay frozen',validation_angle_mae_degrees=best,total_seconds=time.monotonic()-start,updates=a.updates,history=history)
 torch.save(dict(head=saved,metrics=report),file.parent/'goal-head.pt');(file.parent/'goal-head-metrics.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items()if k!='history'}),flush=True)

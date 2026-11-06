"""Matched regression/ranking progress heads; no encoder updates or pose inputs."""
import argparse,copy,json,hashlib,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
import numpy as np,torch
from torch.nn import functional as F
from scipy.stats import spearmanr
from jepa_tactile.reorientation.models import load
from jepa_tactile.reorientation.progress_models import ProgressPredictor
from jepa_tactile.reorientation.progress import signed_rotation
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,required=True);p.add_argument('--phase',choices=['features','memory','smoke'],default='features');p.add_argument('--updates',type=int,default=3000);p.add_argument('--device',default='cuda');a=p.parse_args();torch.set_num_threads(2);r=progress_run(ROOT);protocol=json.loads((r/'protocol.json').read_text())
files={'train':r/'data/train','validation':r/'data/validation'}if a.phase!='smoke'else{'train':r/'smoke-data','validation':r/'smoke-data'}
data={s:dict(np.load(p/'counterfactuals.npz'))for s,p in files.items()};noise={s:dict(np.load(p/'noise.npz'))for s,p in files.items()}
settings=[(k,'current')for k in ('raw','mae','jepa','action-k1','random','action-only')]if a.phase!='memory'else[('action-k1',f)for f in ('memory-force','memory-command','memory-full','proprio')]
if a.phase=='smoke':settings=[('action-k1',f)for f in ('current','memory-full','proprio')]
for kind,form in settings:
 source=protocol['models'][f'{a.seed}/{kind if kind!="action-only"else"action-k1"}'];encoder,ck=load(ROOT/source['path'],a.device);encoder.requires_grad_(False);features={};tensors={}
 with torch.no_grad():
  for split,d in data.items():
   sh=d['prefix_observations'].shape;z=encoder.encode(torch.as_tensor(d['prefix_observations'].reshape(-1,10,16,3),device=a.device)).reshape(sh[0],sh[1],-1)
   if kind=='action-only':z=torch.zeros_like(z)
   features[split]=z;tensors[split]=dict(lengths=torch.as_tensor(d['length'],device=a.device),previous=torch.as_tensor(d['prefix_actions'],device=a.device),proprio=torch.as_tensor(d['prefix_proprio']if form=='proprio'else np.zeros_like(d['prefix_proprio']),device=a.device),actions=torch.as_tensor(d['actions'],device=a.device),targets=torch.as_tensor(d['progress'].mean(1),device=a.device),tolerance=torch.as_tensor(noise[split]['ranking_tolerance'],device=a.device))
 for objective in ('regression','regression-ranking'):
  out=r/('smoke-models'if a.phase=='smoke'else'models')/f'seed-{a.seed}'/f'{kind}--{form}--{objective}';out.mkdir(parents=True,exist_ok=False);started=time.monotonic();rng=np.random.default_rng(8100+a.seed);model=ProgressPredictor(features['train'].shape[-1],form,a.seed).to(a.device)
  if form=='proprio':
   d=data['train'];valid=np.arange(d['prefix_proprio'].shape[1])[None]<d['length'][:,None];raw=torch.as_tensor(d['prefix_proprio'][valid],device=a.device);model.proprio_mean.copy_(raw.mean(0));model.proprio_std.copy_(raw.std(0).clamp_min(.1))
  initial_core=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes()for p in model.core.parameters())).hexdigest();opt=torch.optim.AdamW(model.parameters(),lr=3e-4);history=[];best=-float('inf');saved=None;pair=torch.triu_indices(16,16,1,device=a.device)
  def forward(split,ix,h,g):
   t=tensors[split];goal=torch.zeros(len(ix),3,device=a.device);goal[:,1]=torch.where(g==0,1.,-1.);pred=model(features[split][ix],t['lengths'][ix],t['previous'][ix],t['proprio'][ix],t['actions'][ix],goal,h);target=t['targets'][ix,:,h,g]
   return pred,target
  @torch.no_grad()
  def validation():
   n=len(features['validation']);ix=torch.arange(n,device=a.device);cors=[];losses=[]
   for h0 in range(3):
    for g0 in range(2):
     pred,target=forward('validation',ix,torch.full((n,),h0,device=a.device),torch.full((n,),g0,device=a.device));pp=pred.cpu().numpy();yy=target.cpu().numpy();losses.append(float(F.smooth_l1_loss(pred,target)))
     cors.extend([float(spearmanr(p,y).statistic)if np.ptp(p)>1e-7 and np.ptp(y)>1e-7 else 0. for p,y in zip(pp,yy)])
   return float(np.mean(cors)),float(np.mean(losses))
  for step in range(a.updates):
   n=len(features['train']);ix=torch.as_tensor(rng.integers(n,size=32),device=a.device);h=torch.as_tensor(rng.integers(3,size=32),device=a.device);g=torch.as_tensor(rng.integers(2,size=32),device=a.device);pred,target=forward('train',ix,h,g);reg=F.smooth_l1_loss(pred,target);delta=target[:,pair[0]]-target[:,pair[1]];tol=tensors['train']['tolerance'][ix,h,g];valid=delta.abs()>tol[:,None];pl=F.softplus(-delta.sign()*(pred[:,pair[0]]-pred[:,pair[1]]));ranking=(pl*valid).sum()/valid.sum().clamp_min(1);loss=reg+(ranking if objective=='regression-ranking'else 0)
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
   if step%100==0 or step==a.updates-1:
    correlation,val_loss=validation();history.append(dict(step=step,loss=float(loss),regression=float(reg),ranking=float(ranking),validation_spearman=correlation,validation_regression_loss=val_loss))
    if correlation>best:best=correlation;saved=copy.deepcopy(model.state_dict())
  model.load_state_dict(saved)
  # A separate ridge readout measures relative-angle observability; it never
  # supplies an angle estimate or privileged labels to the progress planner.
  with torch.no_grad():
   beliefs={s:model.belief(features[s],tensors[s]['lengths'],tensors[s]['previous'],tensors[s]['proprio']).cpu().numpy()for s in data}
  x=np.c_[beliefs['train'],np.ones(len(beliefs['train']))];v=np.c_[beliefs['validation'],np.ones(len(beliefs['validation']))];y=signed_rotation(data['train']['initial_quaternion'],data['train']['current_quaternion'])[:,1];vy=signed_rotation(data['validation']['initial_quaternion'],data['validation']['current_quaternion'])[:,1];best_angle=float('inf');readout=None
  for strength in (.1,1.,10.):
   w=np.linalg.solve(x.T@x+np.eye(x.shape[1])*strength,x.T@y);score=float(np.abs(v@w-vy).mean())
   if score<best_angle:best_angle=score;readout=w
  metrics=dict(seed=a.seed,kind=kind,form=form,objective=objective,tactile_only=form!='proprio',encoder_source=source,encoder_frozen=True,updates=a.updates,batch_states=32,actions_per_state=16,learning_rate=3e-4,train_states=len(features['train']),validation_states=len(features['validation']),initial_core_sha256=initial_core,candidate_actions_sha256=hashlib.sha256(data['train']['actions'].tobytes()).hexdigest(),model_parameters=sum(p.numel()for p in model.parameters()),validation_spearman=best,relative_angle_validation_mae_degrees=best_angle,total_seconds=time.monotonic()-started,history=history,feature_keys=['frozen tactile prefix','previous executed actions'if form.startswith('memory')else'current tactile','explicit goal','candidate action prefix','horizon']+(['robot joint positions/velocities: privileged diagnostic']if form=='proprio'else[]))
  torch.save(dict(model=model.state_dict(),metrics=metrics,relative_angle_readout=readout,dim=features['train'].shape[-1]),out/'model.pt');(out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps({k:v for k,v in metrics.items()if k!='history'}),flush=True)

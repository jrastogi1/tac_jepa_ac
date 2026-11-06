"""Train matched force-domain representation baselines on ONE shared dataset."""
import argparse,copy,json,time,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from jepa_tactile.reorientation.models import OutcomeModel,KINDS
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--kind',choices=KINDS,required=True);p.add_argument('--seed',type=int,default=1);p.add_argument('--size',type=int,default=20000)
p.add_argument('--pretrained-encoder',type=Path);p.add_argument('--encoder-from',type=Path);p.add_argument('--pretrain-updates',type=int,default=1500);p.add_argument('--dynamics-updates',type=int,default=2500);p.add_argument('--batch',type=int,default=256);p.add_argument('--device',default='cpu')
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);started=time.monotonic()
z=np.load(a.data,allow_pickle=False);split=z['split'];eligible=np.flatnonzero(split=='train');idx=eligible[:min(a.size,len(eligible))]
if len(idx)<a.size:raise ValueError('Not enough training transitions for requested subset')
# A data budget selects complete interaction episodes, not random overlapping
# histories drawn from the full dataset. The full-data path remains unchanged.
selected_episodes=np.unique(z['episode_id'][eligible])
if a.size<len(eligible):
 episode_order=np.random.default_rng(1200).permutation(selected_episodes)
 chosen=[];count=0
 for episode in episode_order:
  rows=eligible[z['episode_id'][eligible]==episode]
  if count+len(rows)>a.size:break
  chosen.extend(rows.tolist());count+=len(rows)
 if count!=a.size:raise ValueError('Budget must contain whole episodes')
 idx=np.asarray(chosen,dtype=np.int64);selected_episodes=np.unique(z['episode_id'][idx])

vi=np.flatnonzero(split=='validation');ti=np.flatnonzero(split=='test')
if min(len(vi),len(ti))==0:raise ValueError('Require independent validation and test grasps')
if set(z['grasp_id'][idx])&set(z['grasp_id'][vi]) or set(z['grasp_id'][idx])&set(z['grasp_id'][ti]):raise ValueError('Grasp split leakage')
x=torch.from_numpy(z['observations'][idx]).to(a.device);y=torch.from_numpy(z['next_observations'][idx]).to(a.device);act=torch.from_numpy(z['actions'][idx]).to(a.device)
vx=torch.from_numpy(z['observations'][vi]).to(a.device);vy=torch.from_numpy(z['next_observations'][vi]).to(a.device);va=torch.from_numpy(z['actions'][vi]).to(a.device)
model=OutcomeModel(a.kind).to(a.device);logged=torch.sign(x)*torch.log1p(x.abs());model.input_mean.copy_(logged.mean((0,1)));model.input_std.copy_(logged.std((0,1)).clamp_min(.1))
px=model.preprocess(x);py=model.preprocess(y);history=[]
# All encoders share the same initialization for a seed, independently of objective.
initial_hash=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.encoder.parameters())).hexdigest()
encoder_source=None;pretraining_info=None
if a.pretrained_encoder:
 encoder_source=a.pretrained_encoder;pretrained=torch.load(encoder_source,map_location=a.device,weights_only=False)
 pretraining_info=pretrained['metrics']
 if pretraining_info['seed']!=a.seed or pretraining_info['training_transitions']!=len(idx):raise ValueError('Pretrained encoder seed/data budget differs')
 if pretraining_info['dataset_sha256']!=hashlib.sha256(a.data.read_bytes()).hexdigest():raise ValueError('Pretraining dataset differs')
 for name,value in model.state_dict().items():
  if name.startswith('encoder.') or name in ('input_mean','input_std'):value.copy_(pretrained['model'][name])
 model.kind=pretrained['kind'];px=model.preprocess(x);py=model.preprocess(y)
if a.kind=='jepa_shuffled':
 encoder_source=a.encoder_from or a.output.parent/'jepa/model.pt'
 source=torch.load(encoder_source,map_location=a.device,weights_only=False)
 if source['metrics']['seed']!=a.seed or source['metrics']['training_transitions']!=a.size:raise ValueError('Ablation encoder must match seed and data subset')
 for name,value in model.state_dict().items():
  if name.startswith('encoder.') or name in ('input_mean','input_std','latent_mean','latent_std'):value.copy_(source['model'][name])
if a.kind not in ('raw','random','jepa_shuffled') and a.pretrained_encoder is None:
 decoder=nn.Sequential(nn.Linear(32,128),nn.GELU(),nn.Linear(128,480)).to(a.device)
 predictor=nn.Sequential(nn.Linear(32,128),nn.GELU(),nn.Linear(128,32)).to(a.device)
 teacher=copy.deepcopy(model.encoder).eval()
 for q in teacher.parameters():q.requires_grad_(False)
 params=list(model.encoder.parameters())+list((predictor if a.kind.startswith('jepa') else decoder).parameters());opt=torch.optim.AdamW(params,lr=3e-4)
 for step in range(a.pretrain_updates):
  ix=torch.as_tensor(rng.integers(len(x),size=a.batch),device=a.device);xx=px[ix];yy=py[ix]
  mask=torch.rand(xx.shape[:-1]+(1,),device=a.device)>.5
  inputs=xx if a.kind=='ae' else xx*mask
  latent=model.encoder(inputs)
  if a.kind.startswith('jepa'):
   with torch.no_grad():target=teacher(yy)
   predicted=predictor(latent);prediction=F.mse_loss(predicted,target)
   # Explicit anti-collapse regularization, identical across all JEPA runs.
   std=latent.std(0).clamp_min(1e-4);variance=F.relu(1-std).mean();center=latent-latent.mean(0);cov=center.T@center/(len(latent)-1);off=cov-torch.diag(torch.diag(cov))
   loss=prediction+variance+.01*off.square().sum()/32
  else:
   reconstructed=decoder(latent).reshape_as(xx);error=(reconstructed-xx).square();loss=error.mean() if a.kind=='ae' else (error*(~mask)).sum()/(3*(~mask).sum()).clamp_min(1)
  opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,5);opt.step()
  if a.kind.startswith('jepa'):
   with torch.no_grad():
    for t,s in zip(teacher.parameters(),model.encoder.parameters()):t.lerp_(s,.01)
  if step%100==0:history.append(dict(stage='pretrain',step=step,loss=float(loss)));print(json.dumps(history[-1]),flush=True)
pretrain_seconds=time.monotonic()-started
for q in model.encoder.parameters():q.requires_grad_(False)
with torch.no_grad():
 rawz=model.encoder(px) if a.kind!='raw' else px.flatten(-3)
 if a.kind!='jepa_shuffled':model.latent_mean.copy_(rawz.mean(0));model.latent_std.copy_(rawz.std(0).clamp_min(.1))
 tx=model.encode(x);ty=model.encode(y);vtx=model.encode(vx);vty=model.encode(vy)
 # Observable retention target from force contacts, not an orientation label.
 contact=(y[:,-1].reshape(-1,4,4,3).sum(2).norm(dim=-1)>.05).sum(1)>=2
 vcontact=(vy[:,-1].reshape(-1,4,4,3).sum(2).norm(dim=-1)>.05).sum(1)>=2
rng=np.random.default_rng(10000+a.seed)
opt=torch.optim.AdamW(model.dynamics.parameters(),lr=3e-4);best=float('inf');best_state=None
for step in range(a.dynamics_updates):
 ix=torch.as_tensor(rng.integers(len(x),size=a.batch),device=a.device);actions=act[ix]
 if a.kind=='jepa_shuffled':actions=actions[torch.randperm(len(actions),device=a.device)]
 pred,logit=model.dynamics(tx[ix],actions);loss=F.mse_loss(pred,ty[ix])+F.binary_cross_entropy_with_logits(logit,contact[ix].float())
 opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.dynamics.parameters(),5);opt.step()
 if step%100==0 or step==a.dynamics_updates-1:
  with torch.no_grad():
   pred,logit=model.dynamics(vtx,va);mse=F.mse_loss(pred,vty);bce=F.binary_cross_entropy_with_logits(logit,vcontact.float());score=float(mse+bce)
  history.append(dict(stage='dynamics',step=step,train_loss=float(loss),validation_latent_mse=float(mse),validation_contact_bce=float(bce)))
  print(json.dumps(history[-1]),flush=True)
  if score<best:best=score;best_state=copy.deepcopy(model.state_dict())
model.load_state_dict(best_state)
# Frozen linear orientation probe is a separate diagnostic. It never supplies
# object state or predictions to the primary tactile-goal controller.
q=z['object_states'][idx,3:7];vq=z['object_states'][vi,3:7];q=np.where(q[:,:1]<0,-q,q);vq=np.where(vq[:,:1]<0,-vq,vq)
features=tx.detach().cpu().numpy();vfeatures=vtx.detach().cpu().numpy();features=np.c_[features,np.ones(len(features))];vfeatures=np.c_[vfeatures,np.ones(len(vfeatures))]
w=np.linalg.solve(features.T@features+np.eye(features.shape[1])*.1,features.T@q);qp=vfeatures@w;qp/=np.maximum(np.linalg.norm(qp,axis=1,keepdims=True),1e-8)
probe=float(np.mean(np.rad2deg(2*np.arccos(np.clip(abs(np.sum(qp*vq,axis=1)),0,1)))))
metrics=dict(pretraining_details=pretraining_info,selection_protocol='Nested complete episodes; all training rows in original order at full budget',selected_training_episodes=len(selected_episodes),tactile_frames_including_warmup=a.size+10*len(selected_episodes),training_episode_ids=selected_episodes.tolist(),kind=model.kind,seed=a.seed,training_transitions=len(idx),validation_transitions=len(vi),test_transitions=len(ti),initial_encoder_sha256=initial_hash,
 pretrain_seconds=pretraining_info['total_seconds'] if pretraining_info else pretrain_seconds,total_seconds=time.monotonic()-started+(pretraining_info['total_seconds'] if pretraining_info else 0),pretrain_updates=pretraining_info['updates'] if pretraining_info else a.pretrain_updates if a.kind not in ('raw','random','jepa_shuffled')else 0,dynamics_updates=a.dynamics_updates,
 parameter_count=sum(p.numel()for p in model.parameters()),validation_selection_loss=best,orientation_probe_validation_error_degrees=probe,orientation_labels_used_only_by_separate_probe=True,
 encoder_source=str(encoder_source)if encoder_source else None,encoder_sha256=hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes()for p in model.encoder.parameters())).hexdigest(),device=a.device,gpu_name=torch.cuda.get_device_name()if a.device.startswith('cuda')else None,dataset_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),history=history)
torch.save(dict(kind=model.kind,model=model.state_dict(),metrics=metrics),a.output/'model.pt');(a.output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')

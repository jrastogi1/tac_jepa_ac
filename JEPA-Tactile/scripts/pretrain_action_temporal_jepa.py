"""Causal action-conditioned temporal JEPA on the existing shared force dataset."""
import argparse,copy,json,time,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from jepa_tactile.reorientation.models import OutcomeModel
from jepa_tactile.reorientation.temporal import VARIANTS,ActionTemporalPredictor,pretraining_loss,update_ema
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--index',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--variant',choices=VARIANTS,required=True)
p.add_argument('--normalization-from',type=Path);p.add_argument('--seed',type=int,default=1);p.add_argument('--updates',type=int,default=1500);p.add_argument('--batch',type=int,default=256);p.add_argument('--device',default='cpu');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(2);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);started=time.monotonic()
with np.load(a.data,allow_pickle=False)as f:data={k:f[k]for k in ['observations','next_observations','actions','split','episode_id']}
index=np.load(a.index,allow_pickle=False);audit=json.loads(a.index.with_name('audit.json').read_text());digest=hashlib.sha256(a.data.read_bytes()).hexdigest();assert digest==audit['dataset_sha256']
train=np.flatnonzero(data['split']=='train');val=np.flatnonzero(data['split']=='validation');assert len(train)==20000
model=OutcomeModel(a.variant).to(a.device);x=torch.as_tensor(data['observations'][train],device=a.device);logged=torch.sign(x)*torch.log1p(x.abs());model.input_mean.copy_(logged.mean((0,1)));model.input_std.copy_(logged.std((0,1)).clamp_min(.1))
if a.normalization_from:
 reference=torch.load(a.normalization_from,map_location=a.device,weights_only=False)
 if reference['metrics']['seed']!=a.seed or reference['metrics']['training_transitions']!=len(train)or reference['metrics']['dataset_sha256']!=digest:raise ValueError('Normalization reference differs in seed/data')
 model.input_mean.copy_(reference['model']['input_mean']);model.input_std.copy_(reference['model']['input_std'])
# Preserve the baseline's module initialization order. Dedicated generators
# then keep context masks and minibatches identical across B/C/D.
decoder=nn.Sequential(nn.Linear(32,128),nn.GELU(),nn.Linear(128,480)).to(a.device)
legacy_predictor=nn.Sequential(nn.Linear(32,128),nn.GELU(),nn.Linear(128,32)).to(a.device)
mask_generator=torch.Generator(device=a.device)
mask_generator.set_state(torch.cuda.get_rng_state(a.device) if a.device.startswith('cuda') else torch.get_rng_state())
shuffle_generator=torch.Generator(device=a.device).manual_seed(20000+a.seed)
predictor=ActionTemporalPredictor().to(a.device);teacher=copy.deepcopy(model.encoder).eval()
for q in teacher.parameters():q.requires_grad_(False)
initial_hash=hashlib.sha256(b''.join(q.detach().cpu().numpy().tobytes()for q in model.encoder.parameters())).hexdigest();predictor_hash=hashlib.sha256(b''.join(q.detach().cpu().numpy().tobytes()for q in predictor.parameters())).hexdigest()
lookup=np.full(len(data['actions']),-1,dtype=np.int64);lookup[train]=np.arange(len(train));raw=index['action_rows'][train];local=np.where(raw>=0,lookup[np.maximum(raw,0)],-1);assert ((raw<0)|(local>=0)).all()
rows=torch.as_tensor(local,device=a.device);valid=rows>=0;actions=torch.as_tensor(data['actions'][train],device=a.device);px=model.preprocess(x);py=model.preprocess(torch.as_tensor(data['next_observations'][train],device=a.device))
params=list(model.encoder.parameters())+list(predictor.parameters());optimizer=torch.optim.AdamW(params,lr=3e-4);horizons=VARIANTS[a.variant];history=[];first_batch=None;first_mask=None;counts={k:0 for k in horizons}
for step in range(a.updates):
 ix=torch.as_tensor(rng.integers(len(train),size=a.batch),device=a.device);r=rows[ix];vv=valid[ix];seq=actions[r.clamp_min(0)];targets={k:py[r[:,k-1].clamp_min(0)]for k in horizons}
 mask=torch.rand(px[ix].shape[:-1]+(1,),device=a.device,generator=mask_generator)>.5
 if step==0:first_batch=hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest();first_mask=hashlib.sha256(mask.cpu().numpy().tobytes()).hexdigest()
 loss,details,latent=pretraining_loss(model.encoder,teacher,predictor,px[ix],targets,seq,vv,horizons,mask,shuffle=a.variant in ('jepa_pretrain_shuffled','jepa_k1_pretrain_shuffled'),shuffle_generator=shuffle_generator)
 optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,5.);optimizer.step();update_ema(teacher,model.encoder)
 for k,d in details.items():counts[k]+=d['count']
 if step%100==0 or step==a.updates-1:
  history.append(dict(step=step,loss=float(loss),horizon_mse={str(k):float(d['loss'])for k,d in details.items()}));print(json.dumps(history[-1]),flush=True)
pretrain_time=time.monotonic()-started
# Independent, pose-free held-out diagnostics. These are not model selection
# criteria and are not a substitute for physical outcome comparisons.
model.eval();predictor.eval();teacher.eval();diagnostics={}
with torch.no_grad():
 train_latent=model.encoder(px);vx=model.preprocess(torch.as_tensor(data['observations'][val],device=a.device));vy=model.preprocess(torch.as_tensor(data['next_observations'][val],device=a.device));vact=torch.as_tensor(data['actions'][val],device=a.device)
 vmapping=np.full(len(data['actions']),-1,dtype=np.int64);vmapping[val]=np.arange(len(val));r=index['action_rows'][val];vr=np.where(r>=0,vmapping[np.maximum(r,0)],-1);assert ((r<0)|(vr>=0)).all()
 rawz=model.encoder(vx);cov=(rawz-rawz.mean(0)).T@(rawz-rawz.mean(0))/(len(rawz)-1);eigen=torch.linalg.eigvalsh(cov).clamp_min(0);probs=eigen/eigen.sum().clamp_min(1e-9)
 diagnostics['latent']=dict(train_mean_std=float(train_latent.std(0).mean()),validation_mean_std=float(rawz.std(0).mean()),validation_min_std=float(rawz.std(0).min()),validation_effective_rank=float(torch.exp(-(probs*probs.clamp_min(1e-12).log()).sum())))
 for k in horizons:
  good=np.flatnonzero(vr[:,k-1]>=0);ii=np.random.default_rng(40000+a.seed).choice(good,min(2048,len(good)),replace=False);rr=torch.as_tensor(vr[ii,:k],device=a.device);seq=vact[rr]
  context=model.encoder(vx[ii]);target=teacher(vy[rr[:,-1]]);pred=predictor(context,seq,k);zero=predictor(context,torch.zeros_like(seq),k);permuted=predictor(context,seq.flip(0),k);target_variance=target.var(0).mean().clamp_min(1e-8)
  diagnostics[str(k)]=dict(mse=float(F.mse_loss(pred,target)),mse_normalized_by_target_variance=float(F.mse_loss(pred,target)/target_variance),zero_action_mse=float(F.mse_loss(zero,target)),shuffled_action_mse=float(F.mse_loss(permuted,target)),persistence_mse=float(F.mse_loss(context,target)),zero_action_prediction_rms=float((pred-zero).square().mean().sqrt()),shuffled_action_prediction_rms=float((pred-permuted).square().mean().sqrt()),contexts=len(ii))
metrics=dict(kind=a.variant,seed=a.seed,training_transitions=len(train),updates=a.updates,batch=a.batch,horizons=list(horizons),learning_rate=3e-4,ema_rate=.01,prediction_loss='sum of per-horizon latent MSE; terminal-unavailable targets masked',pretraining_action_shuffled=a.variant in ('jepa_pretrain_shuffled','jepa_k1_pretrain_shuffled'),dynamics_action_shuffled=False,
 total_seconds=pretrain_time,diagnostic_seconds=time.monotonic()-started-pretrain_time,initial_context_batch_sha256=first_batch,initial_context_mask_sha256=first_mask,initial_encoder_sha256=initial_hash,initial_predictor_sha256=predictor_hash,encoder_sha256=hashlib.sha256(b''.join(q.detach().cpu().numpy().tobytes()for q in model.encoder.parameters())).hexdigest(),
 normalization_source=str(a.normalization_from)if a.normalization_from else None,input_normalization_sha256=hashlib.sha256(model.input_mean.cpu().numpy().tobytes()+model.input_std.cpu().numpy().tobytes()).hexdigest(),encoder_parameters=sum(q.numel()for q in model.encoder.parameters()),predictor_parameters=sum(q.numel()for q in predictor.parameters()),teacher_parameters=sum(q.numel()for q in teacher.parameters()),trainable_pretraining_parameters=sum(q.numel()for q in params),
 gpu_name=torch.cuda.get_device_name()if a.device.startswith('cuda')else None,dataset_sha256=digest,temporal_index_sha256=hashlib.sha256(a.index.read_bytes()).hexdigest(),target_examples_seen={str(k):v for k,v in counts.items()},diagnostics=diagnostics,history=history,
 pretraining_inputs=['masked current force history','action prefix','prediction horizon'],teacher_inputs='future force history only, stop-gradient; no privileged labels')
torch.save(dict(kind=a.variant,model=model.state_dict(),predictor=predictor.state_dict(),teacher=teacher.state_dict(),metrics=metrics),a.output/'pretraining.pt');(a.output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')

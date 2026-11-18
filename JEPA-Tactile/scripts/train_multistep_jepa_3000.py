"""Causal action-conditioned temporal JEPA on the existing shared force dataset."""
import argparse,copy,json,time,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from jepa_tactile.reorientation.models import OutcomeModel
from jepa_tactile.reorientation.temporal import VARIANTS,ActionTemporalPredictor,pretraining_loss,update_ema,regularization_components
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--index',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--variant',choices=VARIANTS,required=True)
p.add_argument('--normalization-from',type=Path);p.add_argument('--seed',type=int,default=1);p.add_argument('--updates',type=int,default=1500);p.add_argument('--batch',type=int,default=256);p.add_argument('--device',default='cpu');p.add_argument('--reduction',choices=['sum','mean'],default='sum');p.add_argument('--resume',type=Path);p.add_argument('--log-every',type=int,default=100);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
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

# Diagnostics have fixed held-out examples, no training RNG draws or gradients.
# Persistence uses E_EMA(H_t), so numerator/denominator share a coordinate system.
vmapping=np.full(len(data['actions']),-1,dtype=np.int64);vmapping[val]=np.arange(len(val))
vr0=index['action_rows'][val];vr=np.where(vr0>=0,vmapping[np.maximum(vr0,0)],-1)
assert ((vr0<0)|(vr>=0)).all()
good=np.flatnonzero(vr[:,max(horizons)-1]>=0)
diag_ix=np.random.default_rng(40123).choice(good,min(2048,len(good)),replace=False)
vx=model.preprocess(torch.as_tensor(data['observations'][val[diag_ix]],device=a.device))
diag_actions=torch.as_tensor(data['actions'][val],device=a.device)
diag_rows=torch.as_tensor(vr[diag_ix],device=a.device)
diag_targets={k:model.preprocess(torch.as_tensor(data['next_observations'][val[vr[diag_ix,k-1]]],device=a.device)) for k in horizons}

@torch.no_grad()
def latent_statistics(z):
    centered=z-z.mean(0)
    covariance=centered.T@centered/(len(z)-1)
    eig=torch.linalg.eigvalsh(covariance.double()).clamp_min(0)
    probs=eig/eig.sum().clamp_min(1e-30)
    rank=torch.exp(-(probs*probs.clamp_min(1e-30).log()).sum()) if eig.sum()>0 else eig.sum()
    return dict(mean_variance=float(z.var(0).mean()),effective_rank=float(rank),min_variance=float(z.var(0).min()))

@torch.no_grad()
def diagnostics():
    context=model.encoder(vx);persistent=teacher(vx)
    result={'ema_context':latent_statistics(persistent),'horizons':{}}
    for k in horizons:
        target=teacher(diag_targets[k]);prediction=predictor(context,diag_actions[diag_rows[:,:k]],k)
        prediction_mse=F.mse_loss(prediction,target);persistence_mse=F.mse_loss(persistent,target)
        result['horizons'][str(k)]=dict(ema_target=latent_statistics(target),prediction_mse=float(prediction_mse),persistence_mse=float(persistence_mse),prediction_over_persistence=float(prediction_mse/persistence_mse.clamp_min(1e-12)))
    return result

resume=None;boundary=0;replay_verified=False
if a.resume:
    resume=torch.load(a.resume,map_location=a.device,weights_only=False)
    prior=resume['metrics'];boundary=prior['updates']
    assert a.updates>boundary and a.reduction=='sum'
    assert prior['kind']==a.variant and prior['seed']==a.seed and prior['batch']==a.batch
    assert prior['dataset_sha256']==digest
    assert prior['temporal_index_sha256']==hashlib.sha256(a.index.read_bytes()).hexdigest()
    # Legacy checkpoints omitted optimizer/RNG. Replay is permitted only when
    # all saved tensors match exactly; otherwise abort rather than reset AdamW.
    assert 'optimizer' not in resume, 'Use a full-state resume implementation for new checkpoints'

validation_history=[dict(updates=0,phase='reconstructed' if resume else 'fresh',**diagnostics())]
training_seconds=0.;diagnostic_seconds=0.;continuation_seconds=0.
checkpoint_hash=lambda state:hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in state.values())).hexdigest()

def save_checkpoint(name,completed):
    metrics=dict(kind=a.variant,seed=a.seed,updates=completed,batch=a.batch,horizons=list(horizons),reduction=a.reduction,learning_rate=3e-4,ema_rate=.01,training_transitions=len(train),
        prediction_loss='(L1+L3+L5)/3' if a.reduction=='mean' else 'L1+L3+L5',variance_coefficient=1.,covariance_coefficient=.01,
        dataset_sha256=digest,temporal_index_sha256=hashlib.sha256(a.index.read_bytes()).hexdigest(),normalization_source=str(a.normalization_from),
        initial_encoder_sha256=initial_hash,initial_predictor_sha256=predictor_hash,initial_context_batch_sha256=first_batch,initial_context_mask_sha256=first_mask,
        encoder_sha256=checkpoint_hash(model.encoder.state_dict()),teacher_sha256=checkpoint_hash(teacher.state_dict()),predictor_sha256=checkpoint_hash(predictor.state_dict()),
        resume_source=str(a.resume)if a.resume else None,resume_source_sha256=hashlib.sha256(a.resume.read_bytes()).hexdigest()if a.resume else None,
        resumed_at_updates=boundary,replay_verified_exact=replay_verified,optimizer_state_reconstructed=bool(resume and replay_verified),
        training_seconds=training_seconds,continuation_training_seconds=continuation_seconds,diagnostic_seconds=diagnostic_seconds,total_seconds=time.monotonic()-started,
        target_examples_seen={str(k):v for k,v in counts.items()},history=history,validation_history=validation_history,
        diagnostic_split='validation',diagnostic_contexts=len(diag_ix),diagnostic_rows_sha256=hashlib.sha256(val[diag_ix].tobytes()).hexdigest(),
        persistence_definition='MSE(E_EMA(H_t), E_EMA(H_t+k)); predictor input is unmasked E(H_t) for validation',
        diagnostic_timing='after completed optimizer and EMA updates; initial diagnostics at zero updates',
        encoder_parameters=sum(q.numel()for q in model.encoder.parameters()),predictor_parameters=sum(q.numel()for q in predictor.parameters()),gpu_name=torch.cuda.get_device_name()if a.device.startswith('cuda')else None)
    torch.save(dict(kind=a.variant,model=model.state_dict(),predictor=predictor.state_dict(),teacher=teacher.state_dict(),optimizer=optimizer.state_dict(),numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()if a.device.startswith('cuda')else None,mask_rng=mask_generator.get_state(),shuffle_rng=shuffle_generator.get_state(),metrics=metrics),a.output/name)
    (a.output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')

for step in range(a.updates):
    tick=time.monotonic()
    ix=torch.as_tensor(rng.integers(len(train),size=a.batch),device=a.device);r=rows[ix];vv=valid[ix];seq=actions[r.clamp_min(0)];targets={k:py[r[:,k-1].clamp_min(0)]for k in horizons}
    mask=torch.rand(px[ix].shape[:-1]+(1,),device=a.device,generator=mask_generator)>.5
    if step==0:first_batch=hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest();first_mask=hashlib.sha256(mask.cpu().numpy().tobytes()).hexdigest()
    loss,details,latent=pretraining_loss(model.encoder,teacher,predictor,px[ix],targets,seq,vv,horizons,mask,shuffle=a.variant=='jepa_pretrain_shuffled',shuffle_generator=shuffle_generator,reduction=a.reduction)
    optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(params,5.);optimizer.step();update_ema(teacher,model.encoder)
    for k,d in details.items():counts[k]+=d['count']
    completed=step+1
    if a.device.startswith('cuda'):torch.cuda.synchronize()
    elapsed=time.monotonic()-tick;training_seconds+=elapsed
    if completed>boundary:continuation_seconds+=elapsed
    if completed%a.log_every==0 or completed in (1,boundary,a.updates):
        with torch.no_grad():variance,covariance=regularization_components(latent.detach())
        hm={str(k):float(d['loss'])for k,d in details.items()};summed=sum(hm.values());predictor_loss=summed/(len(horizons)if a.reduction=='mean'else 1)
        record=dict(step=step,updates=completed,phase='reconstructed' if resume and completed<=boundary else 'continued' if resume else 'fresh',loss=float(loss),predictor_loss=predictor_loss,horizon_mse=hm,variance_regularizer=float(variance),covariance_regularizer=float(covariance),weighted_covariance_regularizer=.01*float(covariance))
        assert abs(record['loss']-(predictor_loss+record['variance_regularizer']+record['weighted_covariance_regularizer']))<1e-5
        history.append(record)
        tick=time.monotonic();validation_history.append(dict(updates=completed,phase=record['phase'],**diagnostics()));diagnostic_seconds+=time.monotonic()-tick
        print(json.dumps(dict(training=record,validation=validation_history[-1])),flush=True)
    if resume and completed==boundary:
        comparisons={}
        for label,state in [('model',model.state_dict()),('predictor',predictor.state_dict()),('teacher',teacher.state_dict())]:
            comparisons[label]=all(torch.equal(value,resume[label][key])for key,value in state.items())
        (a.output/'resume-verification.json').write_text(json.dumps(dict(completed=completed,exact_tensor_matches=comparisons,source=str(a.resume)),indent=2)+'\n')
        if not all(comparisons.values()):raise RuntimeError('Legacy replay differs from saved checkpoint; refusing inexact optimizer reconstruction')
        replay_verified=True
        # Explicitly continue the original saved tensors with recovered AdamW/RNG.
        model.load_state_dict(resume['model']);predictor.load_state_dict(resume['predictor']);teacher.load_state_dict(resume['teacher'])
        save_checkpoint('resume-boundary.pt',completed)
        print('EXACT legacy checkpoint replay verified; continuing original saved tensors with recovered AdamW and RNG.',flush=True)
    elif completed==1500:
        save_checkpoint('update-1500.pt',completed)
save_checkpoint('pretraining.pt',a.updates)
print('COMPLETE',a.output,flush=True)

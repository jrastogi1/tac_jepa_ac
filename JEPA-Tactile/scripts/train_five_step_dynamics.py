"""Matched free-running five-step predictors on frozen existing encoders."""
import argparse,copy,json,time,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch.nn import functional as F
from jepa_tactile.reorientation.models import OutcomeModel
from jepa_tactile.reorientation.multistep import rollout
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--updates',type=int,default=2500);p.add_argument('--batch',type=int,default=256);p.add_argument('--device',default='cuda');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(2);torch.manual_seed(a.seed);started=time.monotonic();rng=np.random.default_rng(10000+a.seed)
source=torch.load(a.source,map_location=a.device,weights_only=False);assert source['metrics']['seed']==a.seed
m=OutcomeModel(source['kind']).to(a.device)
for key,value in m.state_dict().items():
 if not key.startswith('dynamics.'):value.copy_(source['model'][key])
for q in m.encoder.parameters():q.requires_grad_(False)
hash_params=lambda module:hashlib.sha256(b''.join(q.detach().cpu().numpy().tobytes()for q in module.parameters())).hexdigest()
initial_encoder=hash_params(m.encoder);initial_dynamics=hash_params(m.dynamics)
data_path=ROOT/'data/reorientation-shared-v1/transitions.npz';index_path=ROOT/'data/reorientation-temporal-v1/index.npz'
with np.load(data_path,allow_pickle=False)as f:data={k:f[k]for k in ('observations','next_observations','actions','split','episode_id')}
r=np.load(index_path,allow_pickle=False)['action_rows'];train=np.flatnonzero(data['split']=='train');val=np.flatnonzero(data['split']=='validation');assert len(train)==20000
for split,ix in [('train',train),('validation',val)]:
 assert ((r[ix]<0)|(data['split'][r[ix].clip(0)]==split)).all()
 assert ((r[ix]<0)|(data['episode_id'][r[ix].clip(0)]==data['episode_id'][ix,None])).all()
with torch.no_grad():
 x=m.encode(torch.as_tensor(data['observations'],device=a.device));y=m.encode(torch.as_tensor(data['next_observations'],device=a.device))
actions=torch.as_tensor(data['actions'],device=a.device);rows=torch.as_tensor(r,device=a.device);history=[];opt=torch.optim.AdamW(m.dynamics.parameters(),lr=3e-4)
raw_next=torch.as_tensor(data['next_observations'][:,-1],device=a.device)
contact=(raw_next.reshape(-1,4,4,3).sum(2).norm(dim=-1)>.05).sum(1)>=2

def objective(ix):
    rr=rows[ix];valid=rr>=0;rr=rr.clamp_min(0)
    prediction,logits=rollout(m.dynamics,x[ix],actions[rr])
    target=y[rr];mse=[];bce=[]
    for j in range(5):
        mask=valid[:,j]
        if mask.any():mse.append(F.mse_loss(prediction[mask,j],target[mask,j]));bce.append(F.binary_cross_entropy_with_logits(logits[mask,j],contact[rr[mask,j]].float()))
    return sum(mse)/5+sum(bce)/5,[float(v.detach())for v in mse],[float(v.detach())for v in bce]
best=float('inf');best_state=None
for step in range(a.updates):
 ix=torch.as_tensor(rng.choice(train,size=a.batch,replace=True),device=a.device);loss,_,_=objective(ix)
 opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.dynamics.parameters(),5);opt.step()
 if step%100==0 or step==a.updates-1:
  with torch.no_grad():score,vmse,vbce=objective(torch.as_tensor(val,device=a.device))
  row=dict(step=step,train_loss=float(loss),validation_loss=float(score),validation_horizon_mse=vmse,validation_horizon_contact_bce=vbce);history.append(row);print(json.dumps(row),flush=True)
  if float(score)<best:best=float(score);best_state=copy.deepcopy(m.state_dict())
m.load_state_dict(best_state);assert hash_params(m.encoder)==initial_encoder
metrics=dict(kind=m.kind,seed=a.seed,training_transitions=20000,dynamics_updates=a.updates,pretrain_updates=source['metrics']['pretrain_updates'],dataset_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),source=str(a.source),source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),initial_encoder_sha256=initial_encoder,encoder_sha256=hash_params(m.encoder),initial_dynamics_sha256=initial_dynamics,dynamics_parameters=sum(q.numel()for q in m.dynamics.parameters()),batch=a.batch,learning_rate=3e-4,horizon=5,training_mode='Free-running autoregressive dynamics, shared weights; mean per-horizon latent MSE plus contact BCE, terminal targets masked',selection='Minimum five-horizon validation MSE+BCE',validation_loss=best,history=history,total_seconds=time.monotonic()-started)
torch.save(dict(kind=m.kind,model=m.state_dict(),metrics=metrics),a.output/'model.pt');(a.output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')

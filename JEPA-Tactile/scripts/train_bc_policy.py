"""Warm-start the tactile/proprio actor from expert demonstrations; critic stays untrained."""
import argparse,json,sys,time,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--dataset',type=Path,default=ROOT/'data/pregrasp-can-bc-v1')
p.add_argument('--output',type=Path,required=True)
p.add_argument('--epochs',type=int,default=2000)
p.add_argument('--batch-size',type=int,default=128)
p.add_argument('--device',default='cpu')
p.add_argument('--seed',type=int,default=42)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
import numpy as np
import torch
from jepa_tactile.learning.bc_policy import ResidualJointPolicy,imitation_loss

torch.set_num_threads(4);torch.manual_seed(a.seed)
train=np.load(a.dataset/'train.npz');validation=np.load(a.dataset/'validation.npz')
x=torch.as_tensor(train['observations'],device=a.device);y=torch.as_tensor(train['actions'],device=a.device)
vx=torch.as_tensor(validation['observations'],device=a.device);vy=torch.as_tensor(validation['actions'],device=a.device)
policy=ResidualJointPolicy(np.load(a.dataset/'joint_bounds.npy')).to(a.device)
optimizer=torch.optim.Adam(policy.actor.parameters(),lr=3e-4)
config=dict(dataset=str(a.dataset.resolve()),epochs=a.epochs,batch_size=a.batch_size,seed=a.seed,policy_class='ResidualJointPolicy',critic='privileged; random initialization during BC',actor_inputs='1173 current force/proprioception values only',validation_used_for_gradients=False,checkpoint_selection='lowest validation imitation loss; simulator validation is not an independent test set',dataset_sha256={name:hashlib.sha256((a.dataset/name).read_bytes()).hexdigest()for name in ('train.npz','validation.npz')})
(a.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
environment=json.loads((a.dataset/'collection-config.json').read_text())['environment']
best=float('inf');records=[];start=time.monotonic();best_epoch=0
@torch.no_grad()
def metrics(features,targets):
 prediction=policy.raw_mean(features).tanh();difference=prediction-targets
 radians=difference*(policy.joint_bounds[:,1]-policy.joint_bounds[:,0])/2
 return dict(loss=float(imitation_loss(policy,features,targets)),action_rmse=float(difference.square().mean().sqrt()),arm_mae_rad=float(radians[:,:6].abs().mean()),hand_mae_rad=float(radians[:,6:].abs().mean()))
def save(name,epoch):
 tmp=a.output/(name+'.tmp')
 torch.save(dict(policy=policy.state_dict(),policy_class='ResidualJointPolicy',task='grasp',critic='privileged',environment=environment,config=config,steps=0,bc_epoch=epoch),tmp);tmp.replace(a.output/name)
initial=dict(train=metrics(x,y),validation=metrics(vx,vy));print(json.dumps(dict(initial=initial)),flush=True)
for epoch in range(1,a.epochs+1):
 policy.train()
 for ids in torch.randperm(len(x),device=a.device).split(a.batch_size):
  loss=imitation_loss(policy,x[ids],y[ids])
  if not torch.isfinite(loss):raise RuntimeError('Nonfinite imitation loss')
  optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(policy.actor.parameters(),1.);optimizer.step()
 policy.eval()
 if epoch==1 or epoch%10==0:
  tr=metrics(x,y);val=metrics(vx,vy);record=dict(epoch=epoch,train=tr,validation=val,elapsed_seconds=time.monotonic()-start);records.append(record)
  if val['loss']<best:best=val['loss'];best_epoch=epoch;save('bc.pt',epoch)
  if epoch%100==0 or epoch==1:print(json.dumps(record),flush=True)
  if epoch>=500 and epoch-best_epoch>=400:break
save('last.pt',epoch)
report=dict(initial=initial,best_epoch=best_epoch,best_validation_loss=best,completed_epochs=epoch,training_transitions=len(x),validation_transitions=len(vx),history=records,elapsed_seconds=time.monotonic()-start)
(a.output/'bc-results.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items()if k!='history'},indent=2),flush=True)

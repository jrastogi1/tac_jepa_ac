"""Train frozen-feature orientation probes, angular costs, or contact-event heads."""
import argparse,copy,json,time,hashlib,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch.nn import functional as F
from jepa_tactile.reorientation.models import load
from jepa_tactile.reorientation.supervised_diagnostics import OrientationProbe,AngularCost,EventHead,quaternion_six,six_quaternion,angle,orientation_metrics,event_labels,binary_metrics
p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['probe','cost','event']);p.add_argument('--contact-data',action='store_true');p.add_argument('--seed',type=int,required=True);p.add_argument('--updates',type=int,default=3000);p.add_argument('--device',default='cuda');a=p.parse_args();torch.set_num_threads(2)
r=ROOT/'runs/jepa-supervised-diagnostics-v1';device=a.device
with np.load(ROOT/('data/contact-slip-measured-v1/transitions.npz'if a.contact_data else'data/reorientation-shared-v1/transitions.npz'),allow_pickle=False)as f:data={k:f[k]for k in f.files}
train=np.flatnonzero(data['split']=='train');val=np.flatnonzero(data['split']=='validation');test=np.flatnonzero(data['split']=='test');assert not set(data['grasp_id'][train])&set(data['grasp_id'][test])
SOURCES={'jepa':ROOT/f'runs/reorientation-v3/size-20000/seed-{a.seed}/jepa/model.pt','action-k1':ROOT/f'runs/action-temporal-jepa-v1/models/seed-{a.seed}/jepa_action_k1/model.pt','mae':ROOT/f'runs/reorientation-v3/size-20000/seed-{a.seed}/mae/model.pt','raw':ROOT/f'runs/reorientation-v3/size-20000/seed-{a.seed}/raw/model.pt'}
for kind in (list(SOURCES)if a.mode=='probe'else['action-k1']):
 out=r/('event-contact'if a.contact_data else a.mode)/f'seed-{a.seed}'/kind;out.mkdir(parents=True,exist_ok=False);started=time.monotonic();torch.manual_seed(a.seed);rng=np.random.default_rng(10000+a.seed)
 source=SOURCES[kind];model,ck=load(source,device);model.requires_grad_(False)
 with torch.no_grad():features=model.encode(torch.as_tensor(data['observations'],device=device))
 x=features;dim=x.shape[1];q=data['object_states'][:,3:7];history=[];best=float('inf');saved=None;extra={}
 if a.mode=='probe':
  target=torch.as_tensor(quaternion_six(q),device=device);head=OrientationProbe(dim).to(device);opt=torch.optim.AdamW(head.parameters(),lr=3e-4)
  for step in range(a.updates):
   ix=rng.choice(train,256);pred=head(x[ix]);loss=F.mse_loss(pred,target[ix]);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5);opt.step()
   if step%100==0 or step==a.updates-1:
    with torch.no_grad():score=orientation_metrics(six_quaternion(head(x[val]).cpu().numpy()),q[val])['mean_error_degrees']
    history.append(dict(step=step,loss=float(loss),validation_error_degrees=score))
    if score<best:best=score;saved=copy.deepcopy(head.state_dict())
  # Ridge probe and train-only constant-orientation baseline detect prior effects.
  design=torch.cat((x,torch.ones(len(x),1,device=device)),1);tx=design[train];yy=target[train];ridge_score=float('inf');ridge=None;alpha=None
  for strength in (.1,1.,10.):
   w=torch.linalg.solve(tx.T@tx+torch.eye(dim+1,device=device)*strength,tx.T@yy)
   score=orientation_metrics(six_quaternion((design[val]@w).cpu().numpy()),q[val])['mean_error_degrees']
   if score<ridge_score:ridge_score=score;ridge=w.cpu();alpha=strength
  extra=dict(ridge_weights=ridge,ridge_alpha=alpha,constant_quaternion=six_quaternion(target[train].mean(0,keepdim=True).cpu().numpy())[0],ridge_validation_error_degrees=ridge_score)
 elif a.mode=='cost':
  head=AngularCost(dim).to(device);opt=torch.optim.AdamW(head.parameters(),lr=3e-4)
  def pairs(indices,count,random):
   i=random.choice(indices,count);j=random.choice(indices,count);same=random.random(count)<.5
   for g in np.unique(data['grasp_id'][i[same]]):
    take=same&(data['grasp_id'][i]==g);j[take]=random.choice(indices[data['grasp_id'][indices]==g],int(take.sum()))
   selfpair=random.random(count)<.1;j[selfpair]=i[selfpair]
   return i,j
  vi,vj=pairs(val,4096,np.random.default_rng(5001));truth=torch.as_tensor(angle(q[vi],q[vj]),device=device,dtype=torch.float32)
  for step in range(a.updates):
   i,j=pairs(train,512,rng);y=torch.as_tensor(angle(q[i],q[j]),device=device,dtype=torch.float32);pred=head(x[i],x[j]);loss=F.smooth_l1_loss(pred/15,y/15)
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5);opt.step()
   if step%100==0 or step==a.updates-1:
    with torch.no_grad():score=float((head(x[vi],x[vj])-truth).abs().mean())
    history.append(dict(step=step,loss=float(loss),validation_angle_mae_degrees=score))
    if score<best:best=score;saved=copy.deepcopy(head.state_dict())
  i,j=pairs(train,10000,np.random.default_rng(5012));distance=(x[i]-x[j]).square().mean(-1).cpu().numpy();labels=angle(q[i],q[j]);calibration=np.linalg.lstsq(np.c_[distance,np.ones(len(distance))],labels,rcond=None)[0]
  extra=dict(constant_angle_degrees=float(labels.mean()),latent_distance_angular_calibration=calibration)
 else:
  labels,at_risk=event_labels(data);target=torch.as_tensor(labels,device=device);actions=torch.as_tensor(data['actions'],device=device);head=EventHead(dim).to(device);opt=torch.optim.AdamW(head.parameters(),lr=3e-4)
  weights=np.ones_like(labels);weights[:,0]=np.where(at_risk,5.,1.);freq=(labels[train]*weights[train]).sum(0)/weights[train].sum(0);positive_weight=torch.as_tensor(np.minimum((1-freq)/np.maximum(freq,1e-6),30),device=device,dtype=torch.float32);example_weight=torch.as_tensor(weights,device=device)
  for step in range(a.updates):
   ix=rng.choice(train,256);logit=head(x[ix],actions[ix]);loss=(F.binary_cross_entropy_with_logits(logit,target[ix],pos_weight=positive_weight,reduction='none')*example_weight[ix]).mean()
   opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5);opt.step()
   if step%100==0 or step==a.updates-1:
    with torch.no_grad():prob=head(x[val],actions[val]).sigmoid().cpu().numpy()
    aps=[binary_metrics(prob[at_risk[val],0],labels[val][at_risk[val],0])['average_precision'],binary_metrics(prob[:,1],labels[val,1])['average_precision'],binary_metrics(prob[:,2],labels[val,2])['average_precision']];score=-float(np.mean([v for v in aps if v is not None]));history.append(dict(step=step,loss=float(loss),validation_event_average_precisions=aps))
    if score<best:best=score;saved=copy.deepcopy(head.state_dict())
  head.load_state_dict(saved)
  with torch.no_grad():vl=head(x[val],actions[val]).detach()
  # Validation-only Platt scaling; the deployed head still uses tactile/action inputs.
  scale=torch.ones(3,device=device,requires_grad=True);bias=torch.zeros(3,device=device,requires_grad=True);calopt=torch.optim.Adam([scale,bias],lr=.03)
  for _ in range(500):
   loss=F.binary_cross_entropy_with_logits(vl*scale+ bias,target[val]);calopt.zero_grad();loss.backward();calopt.step()
  with torch.no_grad():vp=(vl*scale+bias).sigmoid().cpu().numpy()
  thresholds=[]
  for k in range(3):
   use=at_risk[val]if k==0 else np.ones(len(val),bool);scores=[]
   for threshold in np.linspace(.01,.99,99):
    m=binary_metrics(vp[use,k],labels[val][use,k],threshold);pr=m['precision'];rec=m['recall'];scores.append(5*pr*rec/max(4*pr+rec,1e-12))
   thresholds.append(float(np.linspace(.01,.99,99)[np.argmax(scores)]))
  extra=dict(platt_scale=scale.detach().cpu(),platt_bias=bias.detach().cpu(),thresholds=thresholds,positive_weights=positive_weight.cpu(),label_definitions=['Next history has fewer than two fingers above 0.05 N; primary onset evaluation restricts current state to at least two contacting fingers','Measured slip: object/hand relative tangential velocity >0.02 m/s at a loaded contact point'if a.contact_data else'Slip PROXY: downward center displacement >1 mm and downward velocity >0.03 m/s while currently supported by at least two fingers','Next object retention loss OR translational speed >0.10 m/s with fewer than two next contacts'],training_event_prevalences=labels[train].mean(0).tolist())
 head.load_state_dict(saved);metrics=dict(measured_slip_labels=a.contact_data,mode=a.mode,kind=kind,seed=a.seed,updates=a.updates,batch=512 if a.mode=='cost'else 256,learning_rate=3e-4,source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),training_transitions=len(train),validation_selection_score=best,total_seconds=time.monotonic()-started,head_parameters=sum(p.numel()for p in head.parameters()),features=dim,encoder_frozen=True,dynamics_frozen=True,history=history)
 torch.save(dict(head=head.state_dict(),metrics=metrics,extra=extra),out/'head.pt');(out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n');print(json.dumps({k:v for k,v in metrics.items()if k!='history'}),flush=True)

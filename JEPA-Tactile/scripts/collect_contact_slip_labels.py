"""Physics gates and shared interaction data for controlled reorientation."""
import argparse,json,sys,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['bootstrap','collect'])
p.add_argument('--output',type=Path,required=True);p.add_argument('--num-envs',type=int,default=256)
p.add_argument('--config',type=Path);p.add_argument('--snapshots',type=Path);p.add_argument('--transitions',type=int,default=20000);p.add_argument('--seed',type=int,default=1100)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from scipy.spatial.transform import Rotation
 import jepa_tactile.reorientation.env as measured_env
 from jepa_tactile.reorientation.contact_slip_labels import slip_labels
 original_contact_cfg=measured_env.ContactSensorCfg
 def measured_contact_cfg(*args,**kwargs):
  kwargs['track_contact_points']=True
  return original_contact_cfg(*args,**kwargs)
 measured_env.ContactSensorCfg=measured_contact_cfg
 ReorientationEnv=measured_env.ReorientationEnv
 torch.set_num_threads(2);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
 env=ReorientationEnv(a.num_envs,config=json.loads(a.config.read_text()) if a.config else None);start=time.monotonic()
 def save(name,data):torch.save({k:v.cpu()for k,v in data.items()},a.output/name)
 def angle(q,goal):return np.rad2deg(2*np.arccos(np.clip(abs(np.sum(q*goal,axis=-1)),0,1)))
 if a.mode=='bootstrap':
  env.reset_open();base=env.base.clone()
  # Independent, training-only hand-pose search. No object attachment or writes
  # after reset; the ordinary joint drives close and stabilize each grasp.
  params=np.column_stack([rng.uniform(.15,.8,a.num_envs),rng.uniform(.15,.9,a.num_envs),rng.uniform(.1,.8,a.num_envs),rng.uniform(.5,1.3,a.num_envs),rng.uniform(.1,.8,a.num_envs),rng.uniform(.2,1.1,a.num_envs),rng.uniform(.1,1.,a.num_envs)])
  for f in range(3):base[:,4*f+1:4*f+4]=torch.as_tensor(params[:,:3],device=env.device,dtype=torch.float32)
  base[:,12:]=torch.as_tensor(params[:,3:],device=env.device,dtype=torch.float32)
  base=torch.maximum(torch.minimum(base,env.bounds[:,1]),env.bounds[:,0]);q0=env.targets.clone()
  for t in range(90):
   obs=env.command(q0+(base-q0)*min(1,(t+1)/30))
   if t%20==0:
    s=env.score_state();print(json.dumps(dict(stage='settle',step=t,retained=int(s['retained'].sum()),mean_contacts=float(s['contacts'].float().mean()))),flush=True)
  env.base=base.clone();s=env.score_state();valid=(s['contacts']>=2)&s['retained']&(s['state'][:,7:10].norm(dim=-1)<.03)&(s['state'][:,10:13].norm(dim=-1)<.5)
  ids=valid.nonzero().flatten();snap=env.snapshot();save('all-grasps.pt',snap)
  report=dict(stable_grasps=int(len(ids)),num_candidates=a.num_envs,seed=a.seed,config=env.cfg)
  if not len(ids):
   report['feasible_rotation']=False;report['reason']='No repeatable stable grasp yet'
  else:
   bank={k:v[ids].clone()for k,v in snap.items()};save('stable-grasps.pt',bank)
   # Restore matched starting states for multiple actions. Object labels are
   # used only for this scripted feasibility gate and later scoring.
   source=torch.arange(a.num_envs,device=env.device)%len(ids);env.restore(bank,source)
   initial=env.score_state()['state'].cpu().numpy();actions=torch.as_tensor(rng.uniform(-1,1,(a.num_envs,4)),device=env.device,dtype=torch.float32)
   for t in range(15):env.step(actions)
   final=env.score_state();states=final['state'].cpu().numpy();retained=final['retained'].cpu().numpy()
   r0=Rotation.from_quat(initial[:,[4,5,6,3]]);r1=Rotation.from_quat(states[:,[4,5,6,3]])
   candidates=[]
   for axis in range(3):
    delta=np.eye(3)[axis]*np.deg2rad(15);goal=(Rotation.from_rotvec(delta)*r0).as_quat();errors=angle(states[:,3:7],goal[:,[3,0,1,2]])
    cost=errors+180*(~retained);best=int(np.argmin(cost));candidates.append(dict(axis=axis,index=best,error_degrees=float(errors[best]),retained=bool(retained[best]),action=actions[best].cpu().tolist(),source_grasp=int(source[best])))
   best=min(candidates,key=lambda x:x['error_degrees']+180*(not x['retained']));report.update(feasible_rotation=bool(best['retained'] and best['error_degrees']<=5),rotation_candidates=candidates,selected=best)
   save('rotation-final-states.pt',env.snapshot());np.savez_compressed(a.output/'rotation-calibration.npz',actions=actions.cpu().numpy(),initial_states=initial,final_states=states,retained=retained,source_grasp=source.cpu().numpy())
   # Matched restoration reproducibility check; no claim of bitwise caches.
   env.restore(bank,source)
   for t in range(15):env.step(actions)
   repeat=env.score_state()['state'].cpu().numpy();diff=angle(states[:,3:7],repeat[:,3:7]);mask=retained
   report['selected']['repeat_error_degrees']=float(angle(repeat[best['index'],3:7], (Rotation.from_rotvec(np.eye(3)[best['axis']]*np.deg2rad(15))*r0[best['index']]).as_quat()[[3,0,1,2]]));report['feasible_rotation'] &= report['selected']['repeat_error_degrees']<=5
   report['restoration_repeatability']=dict(p95_angle_difference_degrees=float(np.percentile(diff[mask],95))if mask.any()else None,median_angle_difference_degrees=float(np.median(diff[mask])) if mask.any()else None,max_angle_difference_degrees=float(np.max(diff[mask]))if mask.any()else None)
  report['elapsed_seconds']=time.monotonic()-start;(a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
 else:
  if a.snapshots is None:raise ValueError('Supply the validated stable-grasp bank')
  bank=torch.load(a.snapshots,map_location=env.device,weights_only=False);ng=len(bank['base'])
  if ng<12:raise ValueError('Need at least 12 independent grasp configurations for group splits')
  order=rng.permutation(ng);nt=max(1,int(ng*.7));nv=max(1,int(ng*.15));groups={'train':order[:nt],'validation':order[nt:nt+nv],'test':order[nt+nv:]}
  if not len(groups['test']):raise ValueError('No held-out test grasps')
  horizon=50;budgets={'train':a.transitions,'validation':max(2000,a.transitions//5),'test':max(2000,a.transitions//5)}
  episodes=[split for split,count in budgets.items() for _ in range(int(np.ceil(count/horizon)))];rng.shuffle(episodes)
  records={k:[]for k in ('observations','next_observations','actions','object_states','next_object_states','retained','next_retained','grasp_id','episode_id','split','phase','slip_speed','next_slip_speed','slip_event','next_slip_event','loaded_contact_points','next_loaded_contact_points')}
  for batch in range(int(np.ceil(len(episodes)/a.num_envs))):
   labels=episodes[batch*a.num_envs:(batch+1)*a.num_envs];validn=len(labels);labels+=['train']*(a.num_envs-validn)
   source=np.array([rng.choice(groups[label])for label in labels]);env.restore(bank,source)
   styles=rng.choice(5,a.num_envs,p=[.1,.35,.25,.15,.15]);action=rng.uniform(-1,1,(a.num_envs,4)).astype(np.float32)
   for t in range(horizon):
    if t%5==0:
     mask=styles==1;action[mask]=rng.uniform(-1,1,(int(mask.sum()),4))
    action[styles==0]=0
    trouble=(styles==3)|((styles==4)&(t<25));action[trouble,0]=-1.;action[trouble,2]=1.
    recovery=(styles==4)&(t>=25);action[recovery]=0;action[recovery,0]=.6
    before=env.observe().cpu().numpy();state=env.score_state();before_slip=slip_labels(env);after=env.step(action).cpu().numpy();next_state=env.score_state();after_slip=slip_labels(env)
    values=dict(observations=before,next_observations=after,actions=action.copy(),object_states=state['state'].cpu().numpy(),
      next_object_states=next_state['state'].cpu().numpy(),retained=state['retained'].cpu().numpy(),next_retained=next_state['retained'].cpu().numpy(),
      grasp_id=source,episode_id=np.arange(a.num_envs)+batch*a.num_envs,split=np.array(labels),phase=styles)
    for k,v in before_slip.items():values[k]=v.cpu().numpy()
    for k,v in after_slip.items():values['next_'+k]=v.cpu().numpy()
    for k,v in values.items():records[k].append(v[:validn].copy())
   print(json.dumps(dict(stage='collect',batch=batch,episodes=min(len(episodes),(batch+1)*a.num_envs),total_episodes=len(episodes))),flush=True)
  arrays={k:np.concatenate(v)for k,v in records.items()};selected=[]
  for split,count in budgets.items():
   ix=np.flatnonzero(arrays['split']==split);rng.shuffle(ix);selected.extend(ix[:count].tolist())
  arrays={k:v[selected]for k,v in arrays.items()};np.savez_compressed(a.output/'transitions.npz',**arrays)
  counts={label:int((arrays['split']==label).sum())for label in budgets}
  contact=(np.linalg.norm(arrays['observations'][:,-1],axis=-1)>.05).any(1)
  report=dict(transitions=len(selected),splits=counts,grasp_groups={k:v.tolist()for k,v in groups.items()},contact_rich_fraction=float(contact.mean()),
    retained_fraction=float(arrays['next_retained'].mean()),config=env.cfg,source_bank=str(a.snapshots),seed=a.seed,elapsed_seconds=time.monotonic()-start,
    training_inputs='Only original force histories and 4D actions; contact-point kinematics and object state are offline event labels only',styles=['stable','random persistent','constant micro-rotation','contact-loss attempt','recovery'])
  (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
 env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

"""Paired physical action ranking or tactile-only CEM reorientation scoring."""
import argparse,json,sys,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['rank','control']);p.add_argument('--models',type=Path,nargs='+',required=True)
p.add_argument('--references',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--config',type=Path);p.add_argument('--episodes',type=int,default=50);p.add_argument('--seed',type=int,default=3300)
p.add_argument('--supervised-goal-cost',action='store_true');p.add_argument('--eligibility-reference',type=Path);p.add_argument('--noise',type=float,default=0.);p.add_argument('--missing',type=float,default=0.);p.add_argument('--condition',default='heldout-grasps')
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from scipy.stats import spearmanr
 from jepa_tactile.reorientation.env import ReorientationEnv
 from jepa_tactile.reorientation.models import load
 from jepa_tactile.reorientation.planner import cem
 torch.set_num_threads(2);torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed);started=time.monotonic()
 refs=np.load(a.references/'references.npz');bank=torch.load(a.references/'initial-states.pt',map_location='cuda:0',weights_only=False)
 dataset=np.load(a.dataset,allow_pickle=False);test_ids=np.unique(dataset['grasp_id'][dataset['split']=='test']);valid=np.intersect1d(test_ids,np.flatnonzero(refs['valid']))
 if a.eligibility_reference:valid=np.intersect1d(valid,np.flatnonzero(np.load(a.eligibility_reference/'references.npz')['valid']))
 if not len(valid):raise ValueError('No valid tactile goal on independently held-out test grasps')
 models=[]
 for path in a.models:
  candidates=sorted(path.rglob('model.pt')) if path.is_dir() else [path]
  for file in candidates:
   m,c=load(file,'cuda:0')
   mode=file.parent.name
   if mode=='learned_orientation_cost':
    from jepa_tactile.reorientation.supervised_diagnostics import AngularCost
    from types import MethodType
    head=torch.load(ROOT/f"runs/jepa-supervised-diagnostics-v1/cost/seed-{c['metrics']['seed']}/action-k1/head.pt",map_location='cuda:0',weights_only=False)
    m.angular_cost=AngularCost().to('cuda:0');m.angular_cost.load_state_dict(head['head']);m.angular_cost.eval().requires_grad_(False)
    def angular_energy(self,z,goal,contact_logit):return self.angular_cost(z,goal)/15+2*torch.sigmoid(-contact_logit)
    m.energy=MethodType(angular_energy,m)
   c['metrics']=dict(c['metrics'],kind=mode)

   # Normalize goal distances by training-set feature variation so identical
   # contact penalties have comparable strength across raw and 32D latents.
   from jepa_tactile.reorientation.data import training_indices
   train=training_indices(dataset,c['metrics'])
   with torch.no_grad():m.energy_scale=float((2*m.encode(torch.as_tensor(dataset['observations'][train],device='cuda:0')).var(0).mean()).clamp_min(1e-6))
   if a.supervised_goal_cost:
    from jepa_tactile.reorientation.models import GoalHead
    head=torch.load(file.parent/'goal-head.pt',map_location='cuda:0',weights_only=False);m.goal_head=GoalHead(m.dim).to('cuda:0');m.goal_head.load_state_dict(head['head']);m.goal_head.eval()
   models.append((file,m,c['metrics']))
 if not models:raise ValueError('No trained models')
 def errors(state,goal):return np.rad2deg(2*np.arccos(np.clip(abs((state[:,3:7]*goal).sum(1)),0,1)))
 def corrupt(x,step):
  # Identical sensor corruption across models for each matched episode/step.
  arr=x.cpu().numpy().copy()
  if a.noise:
   for frame in range(arr.shape[1]):arr[:,frame]+=np.random.default_rng(a.seed+step+frame).normal(0,a.noise,arr[:,frame].shape).astype(np.float32)
  if a.missing:arr*=np.random.default_rng(a.seed).random((len(arr),1,16,1))>=a.missing
  return torch.as_tensor(arr,device='cuda:0')
 rows=[]
 if a.mode=='rank':
  source=np.repeat(valid,32);n=len(source);env=ReorientationEnv(n,config=json.loads(a.config.read_text())if a.config else None)
  actions=rng.uniform(-1,1,(len(valid),32,4)).astype(np.float32);actions[:,0]=0;flat=actions.reshape(n,4);goal=refs['goal_quaternion'][source]
  physical=[];states0=[];predictions={str(path):{}for path,_,_ in models}
  for repeat in range(3):
   env.restore(bank,source);obs=env.observe();initial=env.score_state()['state'].cpu().numpy();states0.append(initial)
   if repeat==0:
    for path,model,metrics in models:
     with torch.no_grad():
      z=model.encode(obs);target=model.encode(torch.as_tensor(refs['goal_history'][source],device='cuda:0'));pred,logit=model.dynamics(z,torch.as_tensor(flat,device='cuda:0'))
      predictions[str(path)]=dict(energy=model.energy(pred,target,logit).cpu().numpy(),contact=(logit.sigmoid()>=.5).cpu().numpy())
   env.step(flat);score=env.score_state();state=score['state'].cpu().numpy();retained=score['retained'].cpu().numpy();error=errors(state,goal);physical.append(dict(cost=error+45*(~retained),retained=retained,contact_retained=score['contact_retained'].cpu().numpy(),error=error))
  truth=physical[0]['cost'].reshape(-1,32);retained=physical[0]['retained'].reshape(-1,32);contact_retained=physical[0]['contact_retained'].reshape(-1,32)
  for path,model,metrics in models:
   predicted=predictions[str(path)]['energy'].reshape(-1,32);contact=predictions[str(path)]['contact'].reshape(-1,32);correlations=[];regret=[]
   for cost,energy in zip(truth,predicted):
    correlations.append(float(spearmanr(cost,energy).statistic)if np.std(cost)>1e-7 and np.std(energy)>1e-7 else 0.);regret.append(float(cost[np.argmin(energy)]-cost.min()))
   row=dict(model=str(path),kind=metrics['kind'],seed=metrics['seed'],training_transitions=metrics['training_transitions'],action_ranking_spearman=float(np.mean(correlations)),best_action_regret_degrees=float(np.mean(regret)),contact_retention_accuracy=float((contact==contact_retained).mean()),per_grasp_correlation=correlations,per_grasp_regret=regret)
   rows.append(row);print(json.dumps(row),flush=True)
  repeat_cost=np.stack([x['cost']for x in physical]);repeat_angle=np.stack([errors(s,states0[0][:,3:7])for s in states0])
  np.savez_compressed(a.output/'counterfactuals.npz',actions=flat,grasp_id=source,actual_costs=repeat_cost,actual_errors=np.stack([x['error']for x in physical]),actual_retained=np.stack([x['retained']for x in physical]),initial_state_repeat_angle=repeat_angle,**{f'predicted_energy_{i}':predictions[str(path)]['energy']for i,(path,_,_)in enumerate(models)})
  diagnostics=dict(zero_action_regret_degrees=float((truth[:,0]-truth.min(1)).mean()),random_action_regret_degrees=float((truth.mean(1)-truth.min(1)).mean()),contact_retained_fraction=float(contact_retained.mean()),physical_cost='Target angular error in degrees + 45-degree penalty for loss of retention',candidates_per_grasp=32,grasps=len(valid),repeats=3,mean_replay_cost_std_degrees=float(repeat_cost.std(0).mean()),initial_state_replay_p95_degrees=float(np.percentile(repeat_angle,95)),retained_fraction=float(retained.mean()))
 else:
  source=np.resize(valid,a.episodes);rng.shuffle(source);env=ReorientationEnv(a.episodes,config=json.loads(a.config.read_text())if a.config else None)
  goal=refs['goal_quaternion'][source];reference=torch.as_tensor(refs['goal_history'][source],device='cuda:0');initials=[]
  for path,model,metrics in models:
   env.restore(bank,source);initial=env.score_state()['state'].cpu().numpy();initials.append(initial);initial_error=errors(initial,goal);lost=np.zeros(a.episodes,dtype=int);dropped=np.zeros(a.episodes,dtype=bool);trace=[]
   for step in range(50):
    history=corrupt(env.observe(),step);actions=cem(model,history,reference,seed=a.seed+step)
    env.step(actions);score=env.score_state();retained=score['retained'].cpu().numpy();lost=np.where(retained,0,lost+1);dropped|=~retained
    if step%10==0:trace.append(dict(step=step,mean_error_degrees=float(errors(score['state'].cpu().numpy(),goal).mean()),retained_fraction=float(retained.mean())))
   state=score['state'].cpu().numpy();error=errors(state,goal);success=(error<=5)&retained&~dropped
   episodes=[dict(episode=i,grasp_id=int(source[i]),success=bool(success[i]),final_error_degrees=float(error[i]),dropped=bool(dropped[i]),retained=bool(retained[i]))for i in range(a.episodes)]
   row=dict(model=str(path),kind=metrics['kind'],seed=metrics['seed'],training_transitions=metrics['training_transitions'],episodes=episodes,initial_error_degrees=float(initial_error.mean()),success_rate=float(success.mean()),final_orientation_error_degrees=float(error.mean()),drop_rate=float(dropped.mean()),trace=trace)
   rows.append(row);print(json.dumps({k:v for k,v in row.items()if k not in ['episodes','trace']}),flush=True)
   (a.output/'partial-results.json').write_text(json.dumps(rows,indent=2)+'\n')
  repeat=np.stack([errors(s,initials[0][:,3:7])for s in initials]);diagnostics=dict(episodes_per_model=a.episodes,independent_test_grasps=len(valid),matched_grasp_ids=source.tolist(),max_steps=50,planner=dict(type='one-step CEM',population=64,iterations=3,elites=8),initial_state_between_model_p95_degrees=float(np.percentile(repeat,95)),noise_std_newtons=a.noise,missing_link_probability=a.missing,physical_retention='Object center remains within 0.10 m of its initial in-hand position throughout control; finger-contact changes are scored separately')
 report=dict(supervised_goal_cost_ablation=a.supervised_goal_cost,mode=a.mode,condition=a.condition,rows=rows,diagnostics=diagnostics,elapsed_seconds=time.monotonic()-started,policy_inputs='Only tactile force history and a recorded tactile goal; no object orientation or proprioception')
 (a.output/'results.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(diagnostics),flush=True);env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

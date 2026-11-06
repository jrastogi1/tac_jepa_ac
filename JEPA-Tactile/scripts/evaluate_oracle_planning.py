"""Simulator-only diagnostic: angular, actual-tactile and predicted-tactile selection.

Oracle controls branch 32 simulator candidates per grasp, select a measured
first-step state, and repeat. This is a privileged diagnostic, not a deployable
policy. Warmup=0 preserves the selected history when branching current states.
"""
import argparse,json,sys,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--models',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from scipy.stats import spearmanr
 from jepa_tactile.reorientation.env import ReorientationEnv
 from jepa_tactile.reorientation.models import load
 torch.set_num_threads(2);torch.manual_seed(3300);started=time.monotonic()
 refs=np.load(ROOT/'data/reorientation-goals-v1/references.npz');bank=torch.load(ROOT/'data/reorientation-goals-v1/initial-states.pt',map_location='cuda:0',weights_only=False)
 with np.load(ROOT/'data/reorientation-shared-v1/transitions.npz',allow_pickle=False)as f:
  valid=np.intersect1d(np.unique(f['grasp_id'][f['split']=='test']),np.flatnonzero(refs['valid']));training=f['observations'][f['split']=='train']
 models=[]
 for path in sorted(a.models.rglob('model.pt')):
  model,ck=load(path,'cuda:0');model.energy_scale=float((2*model.encode(torch.as_tensor(training,device='cuda:0')).var(0).mean()).clamp_min(1e-6));models.append((path.parent.name,ck['metrics']['seed'],model))
 assert len(models)==9 and len(valid)==6
 candidates=32;groups=len(valid);source=np.repeat(valid,candidates);n=len(source);env=ReorientationEnv(n);goal=refs['goal_quaternion'][source];goal_history=torch.as_tensor(refs['goal_history'][source],device='cuda:0')
 def errors(state,quaternion):return np.rad2deg(2*np.arccos(np.clip(np.abs((state[:,3:7]*quaternion).sum(1)),0,1)))
 def pick(snapshot,indices):return {k:v[indices].clone()for k,v in snapshot.items()}
 def latent_cost(model,z,g,logits):return model.energy(z,g,logits).cpu().numpy()
 def summary(cost,truth):
  cost=cost.reshape(groups,candidates);truth=truth.reshape(groups,candidates);corr=[];regret=[];choice=cost.argmin(1)
  for c,t in zip(cost,truth):corr.append(float(spearmanr(c,t).statistic)if c.std()>1e-7 and t.std()>1e-7 else 0.)
  regret=truth[np.arange(groups),choice]-truth.min(1)
  return dict(action_ranking_spearman=float(np.mean(corr)),best_action_regret_degrees=float(regret.mean()),per_grasp_correlation=corr,per_grasp_regret=regret.tolist(),selected_candidate=choice.tolist())
 # Shared physical one-step candidate bank, with the same seed as old ranking.
 actions=np.random.default_rng(3300).uniform(-1,1,(groups,candidates,4)).astype(np.float32);actions[:,0]=0;flat=actions.reshape(n,4)
 env.restore(bank,source);before=env.observe();initial=env.score_state()['state'].cpu().numpy();predicted={}
 with torch.no_grad():
  for arm,seed,model in models:
   z=model.encode(before);g=model.encode(goal_history);pred,logit=model.dynamics(z,torch.as_tensor(flat,device='cuda:0'));predicted[seed,arm]=(pred,logit,g)
 after=env.step(flat);score=env.score_state();state=score['state'].cpu().numpy();truth=errors(state,goal)+45*(~score['retained'].cpu().numpy());hard=torch.where(score['contact_retained'],20.,-20.);rank=[];raw={}
 for arm,seed,model in models:
  with torch.no_grad():
   pred,logit,g=predicted[seed,arm];actual=latent_cost(model,model.encode(after),g,hard);prediction=latent_cost(model,pred,g,logit);isolated=latent_cost(model,pred,g,hard)
  for mode,cost in [('angular_oracle',truth),('actual_next_tactile',actual),('predicted_next_tactile',prediction),('predicted_tactile_actual_contact',isolated)]:
   rank.append(dict(arm=arm,seed=seed,selector=mode,**summary(cost,truth)))
   raw[f'{arm}__seed{seed}__{mode}']=cost
 np.savez_compressed(a.output/'rank-counterfactuals.npz',actions=flat,grasp_id=source,physical_cost=truth,physical_error=errors(state,goal),**raw)
 (a.output/'ranking.json').write_text(json.dumps(dict(rows=rank,grasps=valid.tolist(),candidates=32,physical_cost='Next angular error +45 degrees for retention loss',actual_tactile_contact='Measured hard contact-retention penalty',predicted_tactile_contact='Predicted soft contact penalty',isolation='Additional predicted-tactile/actual-contact selector isolates latent-dynamics error from contact-head error'),indent=2)+'\n')
 # Match all selectors on first-step candidate sets at every decision.
 # Five-step angular lookahead is an extra oracle planning-horizon diagnostic.
 control=[];oracle_done=set();restore_angle=[]
 for arm,seed,model in models:
  modes=['actual_next_tactile','predicted_next_tactile']
  if seed not in oracle_done:modes=['angular_oracle','angular_oracle_five_step']+modes;oracle_done.add(seed)
  for mode in modes:
   env.restore(bank,source);initials=env.score_state()['state'].cpu().numpy();base_ids=torch.arange(groups,device='cuda:0')*candidates;current=pick(env.snapshot(),base_ids)
   origin=current['object_state'][:,:3].cpu().numpy().copy();initial_error=errors(current['object_state'].cpu().numpy(),refs['goal_quaternion'][valid]);dropped=np.zeros(groups,dtype=bool);trace=[]
   for step in range(50):
    branch_ids=torch.arange(groups,device='cuda:0').repeat_interleave(candidates);env.restore(current,branch_ids,warmup=0);obs=env.observe()
    sequences=np.random.default_rng(3300+step).uniform(-1,1,(groups,candidates,5,4)).astype(np.float32);sequences[:,0]=0;sequences=sequences.reshape(n,5,4)
    if mode=='predicted_next_tactile':
     with torch.no_grad():
      zz=model.encode(obs);gg=model.encode(goal_history);pp,ll=model.dynamics(zz,torch.as_tensor(sequences[:,0],device='cuda:0'));cost=latent_cost(model,pp,gg,ll)
    hypothetical_drop=np.zeros(n,dtype=bool);first=None;first_retained=None
    for h in range(5 if mode=='angular_oracle_five_step'else 1):
     observed=env.step(sequences[:,h]);sc=env.score_state();st=sc['state'].cpu().numpy();retained=np.linalg.norm(st[:,:3]-np.repeat(origin,candidates,axis=0),axis=1)<env.cfg['drop_distance'];hypothetical_drop|=~retained
     if h==0:first=env.snapshot();first_retained=retained.copy();first_error=errors(st,goal)
    if mode.startswith('angular_oracle'):cost=errors(st,goal)+45*hypothetical_drop
    elif mode=='actual_next_tactile':
     with torch.no_grad():
      gg=model.encode(goal_history);hard=torch.where(torch.as_tensor(retained,device='cuda:0')&(sc['contacts']>=2),20.,-20.);cost=latent_cost(model,model.encode(observed),gg,hard)
    chosen=cost.reshape(groups,candidates).argmin(1);indices=torch.as_tensor(np.arange(groups)*candidates+chosen,device='cuda:0');current=pick(first,indices);dropped|=~first_retained[indices.cpu().numpy()]
    if step%10==0:trace.append(dict(step=step,mean_error_degrees=float(first_error[indices.cpu().numpy()].mean()),drop_rate=float(dropped.mean())))
   final=current['object_state'].cpu().numpy();err=errors(final,refs['goal_quaternion'][valid]);retained=np.linalg.norm(final[:,:3]-origin,axis=1)<env.cfg['drop_distance'];success=(err<=5)&retained&~dropped
   episodes=[dict(episode=i,grasp_id=int(g),success=bool(success[i]),final_error_degrees=float(err[i]),dropped=bool(dropped[i]),retained=bool(retained[i]))for i,g in enumerate(valid)]
   row=dict(arm='angular-oracle'if mode.startswith('angular_oracle')else arm,seed=seed,selector=mode,episodes=episodes,success_rate=float(success.mean()),final_orientation_error_degrees=float(err.mean()),drop_rate=float(dropped.mean()),initial_error_degrees=float(initial_error.mean()),trace=trace)
   control.append(row);(a.output/'partial-control.json').write_text(json.dumps(control,indent=2)+'\n');print(json.dumps({k:v for k,v in row.items()if k not in ('episodes','trace')}),flush=True)
 report=dict(rows=control,ranking_rows=rank,grasps=valid.tolist(),candidates=32,max_steps=50,episodes_per_model_selector=groups,total_control_episodes=sum(len(r['episodes'])for r in control),elapsed_seconds=time.monotonic()-started,privileged_diagnostic=True,goal_objective='Angular oracle uses privileged object orientation; actual/predicted tactile use unchanged unsupervised tactile-goal energy',branching='Restore the current selected state and force history with warmup=0 into 32 candidates; retain the measured first-step state of the selected candidate. PhysX caches are not restored bitwise.',five_step_oracle='Evaluate five future actions; execute only the selected first action/state; replan each step. First-action candidate bank matches one-step selectors.',limits='Oracle branch-and-select controls are compared within this diagnostic, not treated as ordinary deployable policy rollouts. Low angular-oracle success alone cannot distinguish limited candidate search from insufficient horizon or control authority.')
 (a.output/'results.json').write_text(json.dumps(report,indent=2)+'\n');env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

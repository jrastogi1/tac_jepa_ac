"""Matched continuous control: explicit progress objective, unchanged hand/physics."""
import argparse,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--horizon',type=int,choices=[1,3,5],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--extra-backbones',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--episodes',type=int,default=50);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from jepa_tactile.reorientation.env import ReorientationEnv
 from jepa_tactile.reorientation.models import load
 from jepa_tactile.reorientation.planner import cem
 from jepa_tactile.reorientation.progress_control import ProgressActor
 from jepa_tactile.reorientation.progress import relative_goal,angular_error
 torch.set_num_threads(2);torch.manual_seed(3300);r=progress_run(ROOT);features=json.loads((r/'ranking-features.json').read_text());memory=json.loads((r/'ranking-memory.json').read_text());assert features['control_gate']['passed']or memory['control_gate']['passed'];choices={**features['selection'],**memory['selection']};refs=np.load(ROOT/'data/reorientation-goals-v1/references.npz');test=features['independent_test_grasps'];groups=json.loads((r/'protocol.json').read_text())['grasp_groups']['test'];valid=np.intersect1d(groups,np.flatnonzero(refs['valid']));source=np.resize(valid,a.episodes);np.random.default_rng(3300).shuffle(source);bank=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location='cuda:0',weights_only=False);env=ReorientationEnv(a.episodes);rows=[];traces={};started=time.monotonic()
 for seed in ((1,)if a.smoke else(1,2,3)):
  risk,_=load(ROOT/f'runs/action-temporal-jepa-v1/models/seed-{seed}/jepa_action_k1/model.pt','cuda:0');risk.requires_grad_(False)
  with torch.no_grad():
   data=np.load(ROOT/'data/reorientation-shared-v1/transitions.npz');train=data['observations'][data['split']=='train'];risk.energy_scale=float((2*risk.encode(torch.as_tensor(train,device='cuda:0')).var(0).mean()).clamp_min(1e-6))
  settings=[('baseline',None,0.)]if a.horizon==1 else[]
  for key in ('action-k1--current','mae--current','raw--current','action-k1--memory-full','action-only--current'):
   for weight in ((0.,)if key=='action-only--current'else(0.,5.)):settings.append((key,choices[key],weight))
  if a.extra_backbones:settings=[(key,choices[key],weight)for key in ('jepa--current','random--current')for weight in (0.,5.)]
  if a.smoke:settings=[('action-k1--current',choices['action-k1--current'],0.)]
  for name,choice,weight in settings:
   env.restore(bank,source);initial=env.score_state()['state'].cpu().numpy();goalq=relative_goal(initial[:,3:7],15);origin=initial[:,:3].copy();dropped=np.zeros(a.episodes,bool);actions_count=0;decisions=0;trace=[];states_trace=[];actions_trace=[]
   if choice:
    actor=ProgressActor(ROOT/choice['paths'][str(seed)],ROOT);goal=torch.zeros(a.episodes,3,device='cuda:0');goal[:,1]=1;actor.reset(env.observe(),goal)
   else:reference=torch.as_tensor(refs['goal_history'][source],device='cuda:0')
   while actions_count<(5 if a.smoke else 50):
    k=a.horizon if (5 if a.smoke else 50)-actions_count>=a.horizon else 1;history=env.observe()
    action=actor.cem(history,risk,k,weight,3300+actions_count)if choice else cem(risk,history,reference,seed=3300+actions_count);decisions+=1
    for macro in range(k):
     observed=env.step(action);score=env.score_state();state=score['state'].cpu().numpy();retained=np.linalg.norm(state[:,:3]-origin,axis=1)<env.cfg['drop_distance'];dropped|=~retained;actions_count+=1
     if choice:actor.update(observed,action)
     states_trace.append(state.copy());actions_trace.append(action.cpu().numpy().copy())
     trace.append(dict(step=actions_count,mean_error_degrees=float(angular_error(state[:,3:7],goalq).mean()),drop_rate=float(dropped.mean()),mean_action=action.mean(0).cpu().tolist(),mean_action_absolute=float(action.abs().mean())))
   error=angular_error(state[:,3:7],goalq);success=(error<=5)&retained&~dropped;initial_error=angular_error(initial[:,3:7],goalq);trajectory_key=f'{seed}__{name}__risk{weight}';traces[trajectory_key+'__states']=np.asarray(states_trace);traces[trajectory_key+'__actions']=np.asarray(actions_trace);traces[trajectory_key+'__initial']=initial;traces[trajectory_key+'__goal']=goalq;episodes=[dict(episode=i,grasp_id=int(source[i]),success=bool(success[i]),final_error_degrees=float(error[i]),goal_progress_degrees=float(initial_error[i]-error[i]),dropped=bool(dropped[i]),retained=bool(retained[i]),physical_actions=actions_count,planning_decisions=decisions)for i in range(a.episodes)];row=dict(seed=seed,method=name,risk_weight=weight,horizon=a.horizon,success_rate=float(success.mean()),final_orientation_error_degrees=float(error.mean()),actual_goal_progress_degrees=float((initial_error-error).mean()),drop_rate=float(dropped.mean()),episodes=episodes,trace=trace,tactile_only=True);rows.append(row);(a.output/'partial-results.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps({k:v for k,v in row.items()if k not in ('episodes','trace')}),flush=True)
 np.savez_compressed(a.output/'trajectories.npz',**traces)
 (a.output/'results.json').write_text(json.dumps(dict(rows=rows,physical_grasps=valid.tolist(),episodes_per_model=a.episodes,total_physical_actions_per_episode=50,planner=dict(population=64,iterations=3,elites=8,horizon=a.horizon),risk='Existing frozen action-k1 contact model; zero versus fixed five-degree risk weight; no new contact predictor',goal='Explicit +15-degree world-Y reset-relative command; actual orientation used only by scorer',elapsed_seconds=time.monotonic()-started),indent=2)+'\n');env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

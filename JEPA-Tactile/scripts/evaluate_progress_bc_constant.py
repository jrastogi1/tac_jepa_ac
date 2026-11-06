"""BC success versus demonstration count on the matched continuous-rollout task."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run;p=argparse.ArgumentParser(description=__doc__);p.add_argument('--subset-replicates',action='store_true');p.add_argument('--corrected',action='store_true');p.add_argument('--output',type=Path,required=True);p.add_argument('--episodes',type=int,default=50);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from jepa_tactile.reorientation.env import ReorientationEnv
 from jepa_tactile.reorientation.models import load
 from jepa_tactile.reorientation.progress_bc import BCPolicy
 from jepa_tactile.reorientation.progress import angular_error,relative_goal
 torch.set_num_threads(2);torch.manual_seed(3300);r=progress_run(ROOT);protocol=json.loads((r/'protocol.json').read_text());refs=np.load(ROOT/'data/reorientation-goals-v1/references.npz');valid=np.intersect1d(protocol['grasp_groups']['test'],np.flatnonzero(refs['valid']));source=np.resize(valid,a.episodes);np.random.default_rng(3300).shuffle(source);bank=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location='cuda:0',weights_only=False);env=ReorientationEnv(a.episodes);rows=[];trajectories={}
 demos=np.load(r/'bc-data/demonstrations.npz');maximum=len(demos['grasp_id'])
 paths=[p for p in (r/'bc-subset-models').rglob('model.pt')if p.parent.parent.name=='action-k1']+[p for p in (r/'bc-models').rglob('model.pt')if p.parent.parent.name=='action-k1'and p.parent.name==f'demos-{maximum}']
 assert len(paths)==9
 for path in sorted(paths):
  ck=torch.load(path,map_location='cuda:0',weights_only=False);m=dict(ck['metrics']);constant=torch.as_tensor(demos['actions'][m['demonstration_indices']].mean((0,1)),device='cuda:0');m['kind']='constant-action';encoder,_=load(ROOT/m['encoder_source']['path'],'cuda:0');encoder.requires_grad_(False);policy=BCPolicy(ck['dim'],m['seed']).to('cuda:0');policy.load_state_dict(ck['policy']);policy.eval().requires_grad_(False);env.restore(bank,source);initial=env.score_state()['state'].cpu().numpy();origin=initial[:,:3];goalq=relative_goal(initial[:,3:7],15);goal=torch.zeros(a.episodes,3,device='cuda:0');goal[:,1]=1;dropped=np.zeros(a.episodes,bool);trace=[];state_trace=[];action_trace=[]
  for step in range(50):
   with torch.no_grad():action=constant[None].expand(a.episodes,-1)
   env.step(action);score=env.score_state();state=score['state'].cpu().numpy();retained=np.linalg.norm(state[:,:3]-origin,axis=1)<env.cfg['drop_distance'];dropped|=~retained
   state_trace.append(state.copy());action_trace.append(action.cpu().numpy().copy())
   if step%5==0:trace.append(dict(step=step+1,mean_error_degrees=float(angular_error(state[:,3:7],goalq).mean()),drop_rate=float(dropped.mean())))
  key=f'{m["seed"]}__{m["kind"]}__demos{m["demonstrations"]}';trajectories[key+'__states']=np.asarray(state_trace);trajectories[key+'__actions']=np.asarray(action_trace);trajectories[key+'__initial']=initial;trajectories[key+'__goal']=goalq
  error=angular_error(state[:,3:7],goalq);success=(error<=5)&retained&~dropped;episodes=[dict(episode=i,grasp_id=int(source[i]),success=bool(success[i]),final_error_degrees=float(error[i]),goal_progress_degrees=float(15-error[i]),dropped=bool(dropped[i]),retained=bool(retained[i]),physical_actions=50)for i in range(a.episodes)];row=dict(seed=m['seed'],kind=m['kind'],demonstrations=m['demonstrations'],corrective_states=m.get('corrective_states',0),success_rate=float(success.mean()),final_orientation_error_degrees=float(error.mean()),drop_rate=float(dropped.mean()),actual_goal_progress_degrees=float((15-error).mean()),episodes=episodes,trace=trace);rows.append(row);(a.output/'partial-results.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps({k:v for k,v in row.items()if k not in ('episodes','trace')}),flush=True)
 np.savez_compressed(a.output/'trajectories.npz',**trajectories)
 (a.output/'results.json').write_text(json.dumps(dict(rows=rows,physical_grasps=valid.tolist(),episodes_per_model=a.episodes,physical_budget=50,student_inputs='No tactile or privileged state; fixed training-demo mean synergy command for the positive goal. Small-budget means use the same seed-specific training subsets as learned BC.',limitations='Demonstrations cover only training grasps with validated positive-goal references; corrected run adds separately recorded train-only student-visited states'if a.corrected else'Demonstrations cover only training grasps with validated positive-goal references; no corrective on-policy data used'),indent=2)+'\n');env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

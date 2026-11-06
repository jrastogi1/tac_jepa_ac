"""Record valid tactile goal references; privileged pose is used offline only."""
import argparse,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bank',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--config',type=Path);p.add_argument('--candidates',type=int,default=32);p.add_argument('--rounds',type=int,default=4);p.add_argument('--seed',type=int,default=2200)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from scipy.spatial.transform import Rotation
 from jepa_tactile.reorientation.env import ReorientationEnv
 torch.set_num_threads(2);rng=np.random.default_rng(a.seed);bank=torch.load(a.bank,map_location='cuda:0',weights_only=False);ng=len(bank['base']);n=ng*a.candidates
 env=ReorientationEnv(n,config=json.loads(a.config.read_text()) if a.config else None);source=np.repeat(np.arange(ng),a.candidates);mean=np.zeros((ng,4));std=np.ones((ng,4))*.6
 best=np.full(ng,np.inf);best_actions=np.zeros((ng,4));rows=[]
 for step in range(a.rounds):
  env.restore(bank,source);initial=env.score_state()['state'].cpu().numpy();initial_snapshot=env.snapshot()
  actions=np.clip(mean[:,None]+std[:,None]*rng.normal(size=(ng,a.candidates,4)),-1,1);actions[:,0]=best_actions;actions[:,1]=0
  for _ in range(25):history=env.step(actions.reshape(n,4))
  final=env.score_state();state=final['state'].cpu().numpy();retained=final['contact_retained'].cpu().numpy()
  r0=Rotation.from_quat(initial[:,[4,5,6,3]]);goal=(Rotation.from_rotvec(np.array([0.,np.deg2rad(15),0.]))*r0).as_quat()[:,[3,0,1,2]]
  error=np.rad2deg(2*np.arccos(np.clip(abs((state[:,3:7]*goal).sum(1)),0,1)));cost=(error+180*(~retained)).reshape(ng,a.candidates)
  for g in range(ng):
   order=np.argsort(cost[g]);elite=actions[g,order[:max(4,a.candidates//4)]];mean[g]=elite.mean(0);std[g]=np.maximum(elite.std(0),.07)
   if cost[g,order[0]]<best[g]:best[g]=cost[g,order[0]];best_actions[g]=actions[g,order[0]]
  print(json.dumps(dict(round=step,valid_goals=int((best<=3).sum()),grasps=ng,best_error=float(best.min()))),flush=True)
 # Verify the chosen action twice and retain the worse error as a reference gate.
 goals=None;valid=np.ones(ng,dtype=bool);errors=[]
 # All repeated environments for an anchor now execute its selected action.
 for repeat in range(2):
  env.restore(bank,source);initial=env.score_state()['state'].cpu().numpy();initial_snapshot=env.snapshot()
  before=env.observe().cpu().numpy();r0=Rotation.from_quat(initial[:,[4,5,6,3]]);nominal=(Rotation.from_rotvec(np.array([0.,np.deg2rad(15),0.]))*r0).as_quat()[:,[3,0,1,2]]
  repeated=np.repeat(best_actions,a.candidates,axis=0)
  for _ in range(25):history=env.step(repeated)
  score=env.score_state();state=score['state'].cpu().numpy();retained=score['contact_retained'].cpu().numpy();error=np.rad2deg(2*np.arccos(np.clip(abs((state[:,3:7]*nominal).sum(1)),0,1)))
  errors.append(error.reshape(ng,a.candidates));valid &= (np.median(errors[-1],axis=1)<=3)&(errors[-1][:,0]<=3)&(retained.reshape(ng,a.candidates).mean(1)>=.9)&retained.reshape(ng,a.candidates)[:,0]
  if repeat==0:
   select=np.arange(ng)*a.candidates
   goals=history.cpu().numpy()[select];initials=before[select];goalquat=nominal[select];actualgoal=state[select,3:7]
   initbank={k:v[select].cpu()for k,v in initial_snapshot.items()}
 torch.save(initbank,a.output/'initial-states.pt')
 np.savez_compressed(a.output/'references.npz',goal_history=goals,initial_history=initials,goal_quaternion=goalquat,actual_goal_quaternion=actualgoal,valid=valid,action=best_actions,grasp_id=np.arange(ng),repeat_errors=np.asarray(errors))
 report=dict(grasps=ng,valid_tactile_references=int(valid.sum()),valid_grasp_ids=np.flatnonzero(valid).tolist(),axis='world Y',target_degrees=15,
  reference_gate='Median target error <=3 degrees on two replays and >=90% retention across replicas; single trajectory reference per grasp',
  source_bank=str(a.bank),config=env.cfg,seed=a.seed,privileged_labels='Offline goal-reference generation and scoring only; goal actions are never provided to controllers')
 (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True);env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

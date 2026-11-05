"""Replay only validated TRAIN-grasp reference actions into causal BC demonstrations."""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run;p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from jepa_tactile.reorientation.env import ReorientationEnv
 from jepa_tactile.reorientation.progress import relative_goal,angular_error
 torch.set_num_threads(2);torch.manual_seed(8200);r=progress_run(ROOT);protocol=json.loads((r/'protocol.json').read_text());refs=np.load(ROOT/'data/reorientation-goals-v1/references.npz');ids=np.intersect1d(protocol['grasp_groups']['train'],np.flatnonzero(refs['valid']));assert not set(ids)&set(protocol['grasp_groups']['test']);bank=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location='cuda:0',weights_only=False);env=ReorientationEnv(len(ids));teacher=torch.as_tensor(refs['action'][ids],device='cuda:0',dtype=torch.float32);accepted={};attempts=[]
 for repeat in range(3):
  env.restore(bank,ids);initial=env.score_state()['state'].cpu().numpy();goal=relative_goal(initial[:,3:7],15);origin=initial[:,:3];lost=np.zeros(len(ids),bool);observations=[];poses=[initial.copy()]
  for step in range(25):
   observations.append(env.observe().cpu().numpy());env.step(teacher);score=env.score_state();state=score['state'].cpu().numpy();poses.append(state.copy());lost|=np.linalg.norm(state[:,:3]-origin,axis=1)>=env.cfg['drop_distance']
  err=angular_error(state[:,3:7],goal);good=(err<=5)&~lost
  for i,g in enumerate(ids):
   attempts.append(dict(grasp_id=int(g),repeat=repeat,success=bool(good[i]),final_error_degrees=float(err[i]),dropped=bool(lost[i])))
   if good[i]and int(g)not in accepted:accepted[int(g)]=dict(observations=np.asarray(observations)[:,i],actions=teacher[i].cpu().numpy()[None].repeat(25,0),poses=np.asarray(poses)[:,i],goal=np.array([0.,1.,0.],np.float32),source_repeat=repeat)
 ids=np.array(sorted(accepted));arrays={key:np.stack([accepted[int(g)][key]for g in ids])for key in ('observations','actions','poses','goal')};arrays['grasp_id']=ids;arrays['source_repeat']=np.array([accepted[int(g)]['source_repeat']for g in ids]);np.savez_compressed(a.output/'demonstrations.npz',**arrays)
 (a.output/'metadata.json').write_text(json.dumps(dict(training_grasps=ids.tolist(),successful_unique_grasp_demonstrations=len(ids),steps_per_demonstration=25,attempts=attempts,teacher='Existing validated constant reference synergy commands; only original training-grasp indices accessed',student_inputs='Tactile history and explicit +15-degree command only; no grasp ID, pose, timestep or privileged state',scope='Restricted to successful initial-grasp reference trajectories, not a validated corrective teacher on student-visited states'),indent=2)+'\n');print('Accepted training reference demonstrations',len(ids),flush=True);env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

"""Capture measured JEPA/MAE rollouts or replay of a recorded training episode."""
import argparse,json,os,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['policies','data']);a=p.parse_args()
OUT=ROOT/'runs/reorientation-videos';OUT.mkdir(exist_ok=True)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from pxr import Usd,UsdPhysics
 from jepa_tactile.reorientation.env import ReorientationEnv
 from jepa_tactile.reorientation.models import load
 from jepa_tactile.reorientation.planner import cem
 from jepa_tactile.reorientation.data import training_indices
 from jepa_tactile.usd_scene import render_only
 torch.set_num_threads(2);torch.manual_seed(3300)
 def export_scene(env,chosen):
  stage=Usd.Stage.Open(env.sim.stage.Flatten());root=stage.GetPrimAtPath('/World/envs');keep=f'env_{chosen}'
  for child in list(root.GetChildren()):
   if child.GetName()!=keep:stage.RemovePrim(child.GetPath())
  render_only(stage)
  # Body names from the articulation are unambiguous even after physics APIs
  # have been removed for rendering.
  paths=[f'/World/envs/{keep}/Robot/'+name for name in env.hand.body_names]+[f'/World/envs/{keep}/Object']
  assert all(stage.GetPrimAtPath(path).IsValid()for path in paths),paths
  return stage,paths
 def frame(env,chosen):
  values=torch.cat([env.hand.data.body_state_w[chosen,:,:7],env.object.data.root_state_w[chosen,None,:7]],0).cpu().numpy().copy()
  # Keep original world coordinates so any static geometry matches the scene.
  return values
 def error(q,g):return float(np.rad2deg(2*np.arccos(np.clip(abs(np.dot(q,g)),0,1))))
 def save(name,env,chosen,frames,errors,retained,metadata):
  stage,paths=export_scene(env,chosen);stage.Export(str(OUT/(name+'-scene.usda')))
  states=np.array(frames);np.savez_compressed(OUT/(name+'-poses.npz'),poses=states,paths=np.array(paths),errors=np.array(errors),retained=np.array(retained),time=np.arange(len(frames))*env.cfg['physics_dt']*env.cfg['decimation'])
  metadata.update(frames=len(frames),control_dt=env.cfg['physics_dt']*env.cfg['decimation'],playback_speed=.25,physics_poses=True)
  (OUT/(name+'.json')).write_text(json.dumps(metadata,indent=2)+'\n');print(json.dumps(dict(name=name,**metadata)),flush=True)
 if a.mode=='policies':
  refs=np.load(ROOT/'data/reorientation-goals-v1/references.npz');data=np.load(ROOT/'data/reorientation-shared-v1/transitions.npz');valid=np.intersect1d(np.unique(data['grasp_id'][data['split']=='test']),np.flatnonzero(refs['valid']));source=np.resize(valid,50);np.random.default_rng(3300).shuffle(source)
  bank=torch.load(ROOT/'data/reorientation-goals-v1/initial-states.pt',map_location='cuda:0',weights_only=False);env=ReorientationEnv(50);chosen=0;goal=torch.as_tensor(refs['goal_history'][source],device='cuda:0')
  for kind in ['jepa','mae']:
   path=ROOT/f'runs/reorientation-v3/size-20000/seed-1/{kind}/model.pt';model,ckpt=load(path,'cuda:0');ix=training_indices(data,ckpt['metrics'])
   with torch.no_grad():model.energy_scale=float((2*model.encode(torch.as_tensor(data['observations'][ix],device='cuda:0')).var(0).mean()).clamp_min(1e-6))
   env.restore(bank,source);frames=[frame(env,chosen)];errors=[error(frames[-1][-1,3:7],refs['goal_quaternion'][source[chosen]])];retained=[True]
   for step in range(50):
    action=cem(model,env.observe(),goal,seed=3300+step);env.step(action);s=env.score_state();frames.append(frame(env,chosen));errors.append(error(frames[-1][-1,3:7],refs['goal_quaternion'][source[chosen]]));retained.append(bool(s['retained'][chosen]))
   success=bool(errors[-1]<=5 and all(retained));save(kind,env,chosen,frames,errors,retained,dict(title=kind.upper()+' + CEM',checkpoint=str(path),checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),seed=1,training_transitions=20000,evaluation_episode=0,grasp_id=int(source[chosen]),selection='First matched held-out episode; not selected for success',success=success,final_error_degrees=errors[-1],goal_degrees=15))
 else:
  plan=np.load(OUT/'demo-replay-plan.npz');source=plan['source'];chosen=int(plan['chosen']);env=ReorientationEnv(len(source));bank=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location='cuda:0',weights_only=False);env.restore(bank,source)
  initial=env.score_state()['state'][chosen,3:7].cpu().numpy().copy();frames=[frame(env,chosen)];errors=[0.];retained=[True];actual=[env.score_state()['state'][chosen].cpu().numpy().copy()]
  for action in plan['actions']:
   env.step(action);s=env.score_state();frames.append(frame(env,chosen));actual.append(s['state'][chosen].cpu().numpy().copy());errors.append(error(actual[-1][3:7],initial));retained.append(bool(s['retained'][chosen]))
  actual=np.array(actual);recorded=plan['recorded_states'];position_error=np.linalg.norm(actual[:,:3]-recorded[:,:3],axis=1);angle_error=np.array([error(x[3:7],y[3:7])for x,y in zip(actual,recorded)])
  save('training-data',env,chosen,frames,errors,retained,dict(title='Training data replay',source='data/reorientation-shared-v1/transitions.npz',episode_id=int(plan['episode_id']),grasp_id=int(source[chosen]),split='train',phase='constant micro-rotation',selection='First complete constant-action training episode by episode ID',replay_mean_position_error_m=float(position_error.mean()),replay_mean_angle_error_degrees=float(angle_error.mean()),replay_max_angle_error_degrees=float(angle_error.max()),scope='Physical replay of recorded actions; contact solver caches are not restored bitwise',success=None))
 env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

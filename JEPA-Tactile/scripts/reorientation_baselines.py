"""Physical feasibility diagnostics: hold still and replay offline goal actions.

The reference-action diagnostic is privileged by grasp identity and is NOT a
learned tactile-only policy or a fair encoder baseline.
"""
import argparse,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from jepa_tactile.reorientation.env import ReorientationEnv
 torch.set_num_threads(2);refs=np.load('data/reorientation-goals-v1/references.npz');data=np.load('data/reorientation-shared-v1/transitions.npz');ids=np.intersect1d(np.unique(data['grasp_id'][data['split']=='test']),np.flatnonzero(refs['valid']));source=np.resize(ids,50);np.random.default_rng(3300).shuffle(source)
 bank=torch.load('data/reorientation-goals-v1/initial-states.pt',map_location='cuda:0',weights_only=False);env=ReorientationEnv(50);rows=[]
 for kind in ['zero','offline-reference-action']:
  env.restore(bank,source);dropped=np.zeros(50,dtype=bool);action=np.zeros((50,4),dtype=np.float32)if kind=='zero'else refs['action'][source]
  trace=[]
  for step in range(50):
   env.step(action);s=env.score_state();state=s['state'].cpu().numpy();retained=s['retained'].cpu().numpy();dropped|=~retained;error=np.rad2deg(2*np.arccos(np.clip(abs((state[:,3:7]*refs['goal_quaternion'][source]).sum(1)),0,1)))
   if step%5==0:trace.append(dict(step=step,mean_error_degrees=float(error.mean()),retained_fraction=float(retained.mean())))
  row=dict(kind=kind,success_rate=float(((error<=5)&~dropped).mean()),mean_final_error_degrees=float(error.mean()),drop_rate=float(dropped.mean()),trace=trace,per_episode_error_degrees=error.tolist(),grasp_ids=source.tolist());rows.append(row);print(json.dumps(row),flush=True)
 (a.output/'results.json').write_text(json.dumps(dict(diagnostic_only=True,reference_action_uses_grasp_identity=True,rows=rows),indent=2)+'\n');env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

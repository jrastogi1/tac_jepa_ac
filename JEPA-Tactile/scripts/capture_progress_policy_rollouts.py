"""Record the two leading progress JEPA policies under the original evaluation protocol."""
import argparse, hashlib, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, default=ROOT/'runs/jepa-best-evaluation-rollouts')
p.add_argument('--goal-degrees', type=float, default=15.)
p.add_argument('--steps', type=int, default=50)
p.add_argument('--standard-only', action='store_true')
p.add_argument('--render-episodes', type=int, nargs='+', default=[0,1])
a = p.parse_args()
if a.steps < 1 or any(i < 0 or i >= 50 for i in a.render_episodes):
 p.error('steps must be positive and episode indices must be between 0 and 49')
a.output.mkdir(parents=True, exist_ok=False)
from isaacsim import SimulationApp
app = SimulationApp({'headless': True, 'fast_shutdown': True, 'limit_cpu_threads': 4}, experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np
 import torch
 from pxr import Usd
 from jepa_tactile.reorientation.env import ReorientationEnv
 from jepa_tactile.reorientation.models import load
 from jepa_tactile.reorientation.progress_control import ProgressActor
 from jepa_tactile.reorientation.progress import relative_goal, angular_error
 from jepa_tactile.usd_scene import render_only
 torch.set_num_threads(2)
 torch.manual_seed(3300)
 r = ROOT/'runs/reorientation-progress-v1'
 features = json.loads((r/'ranking-features.json').read_text())
 refs = np.load(ROOT/'data/reorientation-goals-v1/references.npz')
 groups = json.loads((r/'protocol.json').read_text())['grasp_groups']['test']
 valid = np.intersect1d(groups, np.flatnonzero(refs['valid']))
 source = np.resize(valid, 50)
 np.random.default_rng(3300).shuffle(source)
 bank = torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt', map_location='cuda:0', weights_only=False)
 env = ReorientationEnv(50)
 risk_path = ROOT/'runs/action-temporal-jepa-v1/models/seed-1/jepa_action_k1/model.pt'
 risk, _ = load(risk_path, 'cuda:0')
 risk.requires_grad_(False)
 with torch.no_grad():
  data = np.load(ROOT/'data/reorientation-shared-v1/transitions.npz')
  risk.energy_scale = float((2*risk.encode(torch.as_tensor(data['observations'][data['split']=='train'],device='cuda:0')).var(0).mean()).clamp_min(1e-6))
 records = []
 def poses():
  return torch.cat((env.hand.data.body_state_w[:,:,:7],env.object.data.root_state_w[:,None,:7]),1).cpu().numpy().copy()
 for key, name, title, rate in [('jepa--current','original-jepa','Original JEPA + progress CEM',55.3), ('action-k1--current','action-jepa','Action-conditioned JEPA + progress CEM',51.3)]:
  if a.standard_only and key!='jepa--current': continue
  checkpoint = ROOT/features['selection'][key]['paths']['1']
  actor = ProgressActor(checkpoint, ROOT)
  env.restore(bank, source)
  initial = env.score_state()['state'].cpu().numpy().copy()
  goalq = relative_goal(initial[:,3:7],a.goal_degrees)
  origin = initial[:,:3].copy()
  # Training used only +/-1 for +/-15 degrees. Other magnitudes are an
  # explicitly labelled extrapolation of this command convention.
  goal = torch.zeros(50,3,device='cuda:0'); goal[:,1] = a.goal_degrees/15.
  actor.reset(env.observe(),goal)
  all_poses = [poses()]
  errors = [angular_error(initial[:,3:7],goalq)]
  retained = [np.ones(50,bool)]
  actions = []
  states = [initial]
  decisions = 0
  for step in range(0,a.steps,5):
   k = min(5,a.steps-step)
   if k not in (1,3,5): raise ValueError('Use a step budget divisible by five')
   action = actor.cem(env.observe(),risk,k,5.,3300+step)
   decisions += 1
   for _ in range(k):
    observed = env.step(action)
    state = env.score_state()['state'].cpu().numpy().copy()
    actor.update(observed,action)
    all_poses.append(poses()); states.append(state)
    errors.append(angular_error(state[:,3:7],goalq))
    retained.append(np.linalg.norm(state[:,:3]-origin,axis=1)<env.cfg['drop_distance'])
    actions.append(action.cpu().numpy().copy())
  all_poses,errors,retained = map(np.asarray,(all_poses,errors,retained))
  success = (errors[-1]<=5)&retained.all(0)
  np.savez_compressed(a.output/(name+'-evaluation.npz'),poses=all_poses,errors=errors,retained=retained,actions=actions,states=states,source=source,goal=goalq)
  print(json.dumps(dict(method=key,success_rate=float(success.mean()),mean_error=float(errors[-1].mean()))),flush=True)
  for chosen in a.render_episodes:
   clip = f'{name}-episode-{chosen}'
   # Expand instances on a separate composed stage and preserve world body poses.
   stage = Usd.Stage.Open(env.sim.stage.Flatten())
   for child in list(stage.GetPrimAtPath('/World/envs').GetChildren()):
    if child.GetName()!=f'env_{chosen}': stage.RemovePrim(child.GetPath())
   render_only(stage)
   paths = [f'/World/envs/env_{chosen}/Robot/'+body for body in env.hand.body_names]+[f'/World/envs/env_{chosen}/Object']
   assert all(stage.GetPrimAtPath(path).IsValid() for path in paths)
   stage.Export(str(a.output/(clip+'-display.usdc')))
   dt = env.cfg['physics_dt']*env.cfg['decimation']
   np.savez_compressed(a.output/(clip+'-poses.npz'),poses=all_poses[:,chosen],paths=np.array(paths),errors=errors[:,chosen],retained=retained[:,chosen],time=np.arange(a.steps+1)*dt)
   meta = dict(title=title,checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),risk_checkpoint=str(risk_path.relative_to(ROOT)),seed=1,grasp_id=int(source[chosen]),evaluation_episode=chosen,selection='First two held-out episodes in the original matched order; includes failures and successes',success=bool(success[chosen]),final_error_degrees=float(errors[-1,chosen]),benchmark_success_percent=rate,benchmark_episodes=150,recorded_batch_success_percent=float(success.mean()*100),horizon=5,risk_weight=5,physical_actions=50,planning_decisions=10,control_dt=dt,playback_speed=.25,physics_poses=True,goal='Reset-relative +15 degrees about world Y',caption=f'Matched held-out episode {chosen}, grasp {source[chosen]} | target: +15 deg about Y')
   meta.update(physical_actions=a.steps,planning_decisions=decisions,goal=f'Reset-relative {a.goal_degrees:+g} degrees about world Y',goal_degrees=a.goal_degrees,caption=f'Held-out episode {chosen}, grasp {source[chosen]} | target: {a.goal_degrees:+g} deg about Y',selection='Episode indices fixed before this run',command_vector=goal[chosen].cpu().tolist(),larger_goal_extrapolation=abs(a.goal_degrees)!=15.,benchmark_scope='Historical +/-15-degree task, 50 actions; not the larger-goal success rate')
   (a.output/(clip+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
   records.append(dict(name=clip,**meta))
 (a.output/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
 env.close()
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

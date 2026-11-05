"""Closed-loop evaluation of a BC/PPO policy from independent saved pregrasps."""
import argparse,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--dataset',type=Path,default=ROOT/'data/pregrasp-can-bc-v1');p.add_argument('--split',choices=['train','validation'],required=True);p.add_argument('--episodes',type=int,default=8);p.add_argument('--steps',type=int,default=60);p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from jepa_tactile.learning.experiment import create_env
 from jepa_tactile.learning.ppo import actor_observation
 from jepa_tactile.learning.bc_policy import load_policy
 from jepa_tactile.pregrasp_reset import restore_pregrasp
 from jepa_tactile.pregrasp import opposing_contact
 torch.set_num_threads(2);torch.manual_seed(123)
 checkpoint=torch.load(a.checkpoint,map_location='cuda:0',weights_only=False);policy=load_policy(checkpoint,'cuda:0').eval()
 env=create_env('grasp',ROOT/'configs/grasp-ppo-staged.json')
 env.object_contacts.cfg.track_friction_forces=False
 entries=json.loads((a.dataset/f'{a.split}-manifest.json').read_text())
 selected=np.linspace(0,len(entries)-1,min(a.episodes,len(entries)),dtype=int)
 results=[]
 for index in selected:
  sample=Path(entries[int(index)]['path'])
  if not sample.exists():sample=a.dataset/'demonstrations'/sample.name
  obs,meta=restore_pregrasp(env,sample);initial=env.object.data.root_pos_w[0].cpu().numpy().copy();palm=env.robot.data.body_pos_w[0,env.palm_index].cpu().numpy();relative=initial-palm
  trace=[];consecutive=0;lift_success=False;task_success=False;episode_return=0.
  for step in range(a.steps):
   with torch.no_grad():action,_,_=policy.act(torch.as_tensor(actor_observation(obs),device='cuda:0').unsqueeze(0),True)
   obs,reward,term,trunc,info=env.step(action[0].cpu().numpy());episode_return+=reward
   pos=env.object.data.root_pos_w[0].cpu().numpy();palm=env.robot.data.body_pos_w[0,env.palm_index].cpu().numpy()
   opp,count,cos,_=opposing_contact(env.object_contacts.data.force_matrix_w[0,0].cpu().numpy())
   height=float(pos[2]-initial[2]);drift=float(np.linalg.norm((pos-palm)-relative))
   valid=height>=.04 and opp and drift<.035
   consecutive=consecutive+1 if valid else 0;lift_success|=consecutive>=5;task_success|=bool(info['success'])
   trace.append(dict(step=step+1,lift_m=height,opposing=opp,contact_fingers=count,relative_drift_m=drift,reward=float(reward),action_mean_abs=float(action.abs().mean())))
   if term or trunc:break
  result=dict(sample=str(sample),family=entries[int(index)]['group'],steps=len(trace),lift_success=lift_success,task_success=task_success,episode_return=episode_return,peak_lift_m=max(x['lift_m']for x in trace),final_lift_m=trace[-1]['lift_m'],trace=trace)
  results.append(result);print(json.dumps({k:v for k,v in result.items()if k!='trace'}),flush=True)
  report=dict(checkpoint=str(a.checkpoint),policy_class=checkpoint['policy_class'],split=a.split,episodes=results,lift_success_rate=float(np.mean([x['lift_success']for x in results])),task_success_rate=float(np.mean([x['task_success']for x in results])),actor_inputs='tactile/proprioception only',evaluation_only=True,unused_friction_diagnostic_enabled=False,scope='One anchor family per split; validation was used for BC checkpoint selection and is not an independent test set')
  (a.output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
 env.close()
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

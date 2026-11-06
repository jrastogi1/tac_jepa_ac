"""Reproduce a saved pregrasp reset and rerun its physical expert actions."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('sample',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--reset-mode',choices=['snapshot','canonical'],default='snapshot');a=p.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from jepa_tactile.learning.experiment import create_env
 from jepa_tactile.pregrasp import opposing_contact,accepted
 torch.set_num_threads(2)
 with np.load(a.sample,allow_pickle=False)as z:data={k:z[k].copy()for k in z.files}
 meta=json.loads(str(data['metadata']))
 from jepa_tactile.pregrasp_reset import restore_pregrasp
 env=create_env('grasp',ROOT/'configs/grasp-ppo-staged.json')
 obs,meta=restore_pregrasp(env,a.sample,mode=a.reset_mode)
 initial_position_error=float(np.linalg.norm(env.object.data.root_pos_w[0].cpu().numpy()-data['object_states'][0,:3]))
 initial_joint_error=float(np.abs(env.robot.data.joint_pos[0,env.q_indices].cpu().numpy()-data['joint_positions'][0]).max())
 initial=env.object.data.root_pos_w[0].cpu().numpy().copy()
 relative=initial-env.robot.data.body_pos_w[0,env.palm_index].cpu().numpy()
 h=[];op=[];drift=[];pose_errors=[]
 for i,action in enumerate(data['actions']):
  obs,_,term,trunc,info=env.step(action)
  xyz=env.object.data.root_pos_w[0].cpu().numpy();palm=env.robot.data.body_pos_w[0,env.palm_index].cpu().numpy()
  h.append(float(xyz[2]-initial[2]));op.append(opposing_contact(env.object_contacts.data.force_matrix_w[0,0].cpu().numpy())[0]);drift.append(float(np.linalg.norm((xyz-palm)-relative)))
  pose_errors.append(float(np.linalg.norm(xyz-data['object_states'][i+1,:3])))
  if term or trunc:break
 result=dict(sample=str(a.sample),reset_mode=a.reset_mode,initial_object_position_error=initial_position_error,initial_joint_error=initial_joint_error,success=accepted(h,op,drift),steps=len(h),final_lift=h[-1],mean_object_position_error=float(np.mean(pose_errors)),max_object_position_error=max(pose_errors),scope='Measured snapshot or canonical warmup recipe; PhysX solver/contact caches are not bitwise restored')
 a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);env.close()
except BaseException:
 import traceback,os
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
import os
sys.stdout.flush();sys.stderr.flush();os._exit(0)

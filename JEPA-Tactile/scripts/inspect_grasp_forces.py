"""Privileged snapshot restoration for physics diagnostics only; emits no BC data."""
import argparse,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--episode',type=Path,required=True)
p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=80)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from scipy.spatial.transform import Rotation
 from jepa_tactile.grasp_transport_env import GraspTransportEnv
 from jepa_tactile.manipulation import GraspTransportConfig,ArmKinematics
 from jepa_tactile.pregrasp import solve_bounded,opposing_contact
 torch.set_num_threads(2)
 z=np.load(a.episode,allow_pickle=False);index=int(np.flatnonzero(z['phases']=='grasp')[-1])
 config=json.loads((a.episode.parent.parent/'config.json').read_text())['environment']
 cfg=GraspTransportConfig(**config);env=GraspTransportEnv(cfg);env.object_contacts.cfg.track_friction_forces=False
 env.reset(seed=41000)
 x=z['observations'][index];p0=x[1104:1173];bounds=z['bounds'];qtarget=bounds[:,0]+(z['executed_actions'][index]+1)*.5*(bounds[:,1]-bounds[:,0])
 q=env.robot.data.joint_pos.clone();qd=q.clone()*0
 q[0,env.q_indices]=torch.tensor(p0[:22],device=env.device);qd[0,env.q_indices]=torch.tensor(p0[22:44],device=env.device)
 env.robot.write_joint_state_to_sim(q,qd);env.targets=q.clone();env.robot.set_joint_position_target(q);env.robot.reset()
 state=torch.tensor(z['object_states'][index-1:index],device=env.device)
 env.object.write_root_state_to_sim(state);env.object.reset();env.robot.write_data_to_sim();env.object.write_data_to_sim()
 env.sim.forward();env.robot.update(0.);env.object.update(0.)
 kin=ArmKinematics();pose0=kin.palm(p0[:6],cfg.robot_base_height);nominal=qtarget[:6].copy();bias=np.zeros(6);reports=[]
 for step in range(a.steps):
  actual=env.robot.data.joint_pos[0,env.q_indices].cpu().numpy().copy()
  if step>=20:
   pose=pose0.copy();pose[2,3]+=.13*min(1.,(step-19)/40)
   qarm=solve_bounded(kin,pose,nominal,bounds[:6],cfg.robot_base_height)
   bias=np.clip(bias+.35*(nominal-actual[:6]),-.18,.18);nominal=qarm.copy();qtarget[:6]=np.clip(qarm+bias,bounds[:6,0],bounds[:6,1])
  action=np.clip(2*(qtarget-bounds[:,0])/(bounds[:,1]-bounds[:,0])-1,-1,1).astype(np.float32)
  obs,_,term,trunc,info=env.step(action)
  opp,count,cos,forces=opposing_contact(env.object_contacts.data.force_matrix_w[0,0].cpu().numpy())
  row=dict(step=step,opposing=opp,finger_forces=forces.tolist(),norms=np.linalg.norm(forces,axis=1).tolist(),
           object_position=env.object.data.root_pos_w[0].cpu().numpy().tolist(),
           target_hand=qtarget[6:].tolist(),actual_hand=obs['proprioception'][6:22].tolist())
  reports.append(row)
  if step%5==0:print(json.dumps(row),flush=True)
  if term or trunc:break
 (a.output/'report.json').write_text(json.dumps(dict(diagnostic_only=True,restored_privileged_state=True,source=str(a.episode),rows=reports),indent=2))
 env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

"""Privileged grasp-isolation diagnostic. Never writes demonstration/BC files."""
import argparse,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
p.add_argument('--thumb-preload',type=float,default=0.);p.add_argument('--candidate',type=Path);p.add_argument('--preload',type=float,default=0.);p.add_argument('--side',action='store_true');p.add_argument('--seed',type=int,default=41000);p.add_argument('--steps',type=int,default=350)
p.add_argument('--grasp-offset',type=float,nargs=3,default=[-.025,-.035,.085]);a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from jepa_tactile.grasp_transport_env import GraspTransportEnv
 from jepa_tactile.manipulation import GraspTransportConfig
 from jepa_tactile.learning.full_teacher import FullTeacher
 from jepa_tactile.learning.tactile_grasp import fit_oriented_pinch,fit_side_pinch
 from scipy.spatial.transform import Rotation
 from jepa_tactile.pregrasp import solve_bounded,opposing_contact
 class Env(GraspTransportEnv):
  def _task_transition(self):
   reward,done,info=super()._task_transition();return reward,bool(info['fallen'] or not info['finite']),info
 torch.set_num_threads(2)
 cfg=GraspTransportConfig.load(ROOT/'configs/full-demonstrations-mounted-pilot.json');cfg.episode_seconds=a.steps*.1
 env=Env(cfg);env.object_contacts.cfg.track_friction_forces=False
 obs,_=env.reset(seed=a.seed);bounds=env.robot.data.soft_joint_pos_limits[0,env.q_indices].cpu().numpy().copy()
 teacher=FullTeacher(bounds,cfg,env.object_metadata['half_extents_m'],a.grasp_offset)
 if a.side:
  teacher.rotation=Rotation.from_euler('y',3*np.pi/4).as_matrix();teacher.command_rotation=teacher.rotation.copy();teacher.grasp_rotation=teacher.rotation.copy()
  teacher.open=np.array([0.,-.18,0.,0.]*3+[.3,0.,0.,0.]);teacher.grasp_open=teacher.open.copy();teacher.release_open=teacher.open.copy();teacher.lift_delta=np.array([-.03,0.,.12]);teacher.carry_height_delta=.10;teacher.withdraw_delta=np.array([0.,0.,.025])
 if a.candidate:
  candidate=json.loads(a.candidate.read_text());a.grasp_offset=(-np.array(candidate['center'])).tolist()
  teacher.rotation=Rotation.from_euler('y',candidate['rotation'],degrees=True).as_matrix();teacher.command_rotation=teacher.rotation.copy();teacher.grasp_rotation=teacher.rotation.copy()
  teacher.open=np.array(candidate['open']);teacher.grasp_open=teacher.open.copy();teacher.release_open=teacher.open.copy()
  teacher.lift_delta=np.array([0.,0.,.13]);teacher.carry_height_delta=.13;teacher.withdraw_delta=np.array([0.,0.,.025])
 # Oracle initialization is intentionally isolated from the collector and labels.
 center=env.object.data.root_pos_w[0].cpu().numpy().copy();center[2]-=.005
 palm=center+np.array(a.grasp_offset);pose=np.eye(4);pose[:3,:3]=teacher.rotation;pose[:3,3]=palm
 arm=solve_bounded(teacher.kin,pose,teacher.ik_seed,bounds[:6],cfg.robot_base_height)
 q=env.robot.data.joint_pos.clone();q[0,env.q_indices]=torch.as_tensor(np.r_[arm,teacher.open],device=env.device,dtype=torch.float32)
 env.robot.write_joint_state_to_sim(q,torch.zeros_like(q));env.targets=q.clone();env.robot.set_joint_position_target(q)
 env.robot.reset();env.robot.write_data_to_sim();env.sim.forward();env.robot.update(0.);env._update_target_data(0.)
 obs=env._observation();teacher.transition('grasp');teacher.grasp_palm=palm.copy();teacher.estimate=center.copy()
 teacher.closed=fit_oriented_pinch(teacher.layout,teacher.closed,teacher.rotation.T@(center-palm),
      teacher.rotation.T@np.array([0.,0.,1.]),teacher.rotation.T@np.array([1.,0.,0.]),teacher.radius,bounds[6:],penetration=.010)
 if a.side:teacher.closed=fit_side_pinch(teacher.layout,teacher.rotation,center-palm,teacher.radius,bounds[6:])
 if a.candidate:
  teacher.closed=np.array(candidate['closed']);teacher.closed[[1,5]]+=a.preload;teacher.closed[[2,6]]+=.3*a.preload;teacher.closed[14]+=.6*a.preload;teacher.closed[15]+=a.thumb_preload
  teacher.closed=np.clip(teacher.closed,bounds[6:,0],bounds[6:,1])
 teacher.ik_seed=arm.copy();teacher.nominal=arm.copy()
 rows=[];max_z=center[2];success=False;stable=0;ever=False;release_palm=None
 for step in range(a.steps):
  action=teacher.act(obs,env.goal);obs,_,term,trunc,info=env.step(action)
  state=env.object.data.root_state_w[0].cpu().numpy().copy();max_z=max(max_z,float(state[2]));ever|=bool(info['success'])
  opp,count,cos,forces=opposing_contact(env.object_contacts.data.force_matrix_w[0,0].cpu().numpy())
  near=np.linalg.norm(state[:3]-env.goal)<cfg.goal_tolerance;released=ever and not info['hand_contact']
  stable=stable+1 if released and near and np.linalg.norm(state[7:10])<.03 else 0
  palm_now=obs['proprioception'][44:47]
  if released and release_palm is None:release_palm=palm_now.copy()
  success=stable>=5 and release_palm is not None and palm_now[2]-release_palm[2]>=.08
  if step%5==0:
   row=dict(step=step,phase=teacher.phase,object_position=state[:3].tolist(),
       palm=obs['proprioception'][44:51].tolist(),hand=obs['proprioception'][6:22].tolist(),forces=forces.tolist(),norms=np.linalg.norm(forces,axis=1).tolist(),opposing=opp,task_success=success)
   rows.append(row);print(json.dumps(row),flush=True)
  if success or term or trunc or teacher.recoveries:break
 (a.output/'report.json').write_text(json.dumps(dict(diagnostic_only=True,uses_oracle_initialization=True,
   success=success,transport_success=ever,max_lift=max_z-center[2],steps=step+1,rows=rows),indent=2))
 env.close()
except BaseException:
 import traceback;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

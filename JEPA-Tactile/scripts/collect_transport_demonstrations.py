"""Privileged scripted full-transport attempts from training-family pregrasps only."""
import argparse,json,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,default=ROOT/'data/pregrasp-can-bc-v1');p.add_argument('--output',type=Path,required=True);p.add_argument('--attempts',type=int,default=4);p.add_argument('--carry-drop',type=float,default=0.);p.add_argument('--follow-azimuth',action='store_true');p.add_argument('--publish-successes',type=Path);p.add_argument('--joint-transfer',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);(a.output/'accepted').mkdir()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from scipy.spatial.transform import Rotation
 import shutil
 from dataclasses import asdict
 from jepa_tactile.learning.experiment import create_env
 from jepa_tactile.learning.ppo import actor_observation
 from jepa_tactile.pregrasp_reset import restore_pregrasp
 from jepa_tactile.pregrasp import solve_bounded,opposing_contact
 from jepa_tactile.manipulation import ArmKinematics
 torch.set_num_threads(2)
 env=create_env('grasp',ROOT/'configs/grasp-ppo-staged.json');env.object_contacts.cfg.track_friction_forces=False;kin=ArmKinematics(env.robot_metadata)
 bounds=env.robot.data.soft_joint_pos_limits[0,env.q_indices].cpu().numpy().copy()
 entries=sorted(json.loads((a.dataset/'train-manifest.json').read_text()),key=lambda x:x['metadata']['final_lift'],reverse=True)
 (a.output/'config.json').write_text(json.dumps(dict(environment=asdict(env.cfg),source_split='train',privileged_teacher=True,acceptance='Unchanged environment full grasp-and-transport success',attempts=a.attempts,carry_drop=a.carry_drop),indent=2)+'\n')
 results=[]
 class Success(Exception):pass
 for trial,entry in enumerate(entries[:a.attempts]):
  sample=Path(entry['path'])
  if not sample.exists():sample=a.dataset/'demonstrations'/sample.name
  with np.load(sample,allow_pickle=False)as z:data={k:z[k].copy()for k in z.files}
  obs,source_meta=restore_pregrasp(env,sample)
  nominal=data['lift_arm_path'][0].copy();bias=data['pregrasp_joint_targets'][env.q_indices[:6]]-nominal
  center=data['palm_target'][:3,3].copy();rotation=data['palm_target'][:3,:3].copy();position=center.copy()
  closed=data['joint_targets'][-1,6:].copy();phase='close';records=[];objects=[env.object.data.root_state_w[0].cpu().numpy().copy()];forces=[obs['tactile_force'].copy()];proprio=[obs['proprioception'].copy()];phases=[];reward_total=0.;last_info={};reason=None;success=False
  def command(q):
   global nominal,bias,obs,last_info,reward_total
   actual=env.robot.data.joint_pos[0,env.q_indices[:6]].cpu().numpy()
   bias=np.clip(bias+.35*(nominal-actual),-.18,.18);nominal=q[:6].copy()
   target=q.copy();target[:6]=np.clip(target[:6]+bias,bounds[:6,0],bounds[:6,1])
   if np.any(target<bounds[:,0]-1e-6)or np.any(target>bounds[:,1]+1e-6):raise ValueError('Joint target out of bounds')
   action=(2*(target-bounds[:,0])/(bounds[:,1]-bounds[:,0])-1).astype(np.float32);before=actor_observation(obs)
   obs,reward,term,trunc,info=env.step(action);last_info=info;reward_total+=reward
   records.append((before,action));objects.append(env.object.data.root_state_w[0].cpu().numpy().copy());forces.append(obs['tactile_force'].copy());proprio.append(obs['proprioception'].copy());phases.append(phase)
   if len(records)%20==0:print(json.dumps(dict(attempt=trial,step=len(records),phase=phase,object_position=objects[-1][:3].tolist())),flush=True)
   if info['success']:raise Success()
   if term or trunc:raise RuntimeError('Environment terminated without full task success')
  def move(target,n):
   global position
   start=position.copy()
   for i in range(1,n+1):
    u=i/n;u=10*u**3-15*u**4+6*u**5;xyz=start+(target-start)*u
    pose=np.eye(4);pose[:3,:3]=(Rotation.from_euler('z',np.arctan2(xyz[1],xyz[0])-np.arctan2(center[1],center[0])).as_matrix()@rotation)if a.follow_azimuth else rotation;pose[:3,3]=xyz
    q_arm=solve_bounded(kin,pose,nominal,bounds[:6],env.cfg.robot_base_height)
    if np.max(abs(q_arm-nominal))>.3:raise ValueError('Transport path changes IK branch')
    command(np.r_[q_arm,closed]);position=xyz
  try:
   for k in range(16):command(np.r_[data['lift_arm_path'][0],data['joint_targets'][k,6:]])
   phase='lift';move(center+[0,0,.14],32 if a.joint_transfer else 40)
   phase='hold'
   for _ in range(5):command(np.r_[nominal,closed])
   if not last_info['ever_lifted']:raise ValueError('Did not reach task lift threshold')
   if not opposing_contact(env.object_contacts.data.force_matrix_w[0,0].cpu().numpy())[0]:raise ValueError('Opposing contact lost after lift')
   if a.carry_drop:
    phase='lower_for_carry';move(position-np.array([0,0,a.carry_drop]),12 if a.joint_transfer else 20)
   object_position=env.object.data.root_pos_w[0].cpu().numpy().copy();palm=env.robot.data.body_pos_w[0,env.palm_index].cpu().numpy().copy();offset=palm-object_position
   if a.joint_transfer:
    phase='joint_space_carry'
    target_position=np.array([env.goal[0]+offset[0],env.goal[1]+offset[1],position[2]])
    target_pose=np.eye(4);target_pose[:3,:3]=rotation;target_pose[:3,3]=target_position
    start_q=nominal.copy();end_q=solve_bounded(kin,target_pose,start_q,bounds[:6],env.cfg.robot_base_height)
    n=max(30,int(np.ceil(1.875*np.max(abs(end_q-start_q))/.1)))
    if n>70:raise ValueError('Continuous joint transfer exceeds time budget')
    for i in range(1,n+1):
     u=i/n;u=10*u**3-15*u**4+6*u**5;command(np.r_[start_q+(end_q-start_q)*u,closed])
    position=target_position
   else:
    phase='clear_shelf';move(np.array([.30+offset[0],position[1],position[2]]),30 if a.carry_drop else 35)
    phase='above_goal';move(np.array([env.goal[0]+offset[0],env.goal[1]+offset[1],position[2]]),20 if a.carry_drop else 25)
   phase='lower_goal';move(env.goal+offset,40 if a.joint_transfer else 50 if a.carry_drop else 60)
   phase='goal_correction'
   for _ in range(9 if a.joint_transfer else 12):
    error=env.goal-env.object.data.root_pos_w[0].cpu().numpy();error*=min(.5,.02/max(np.linalg.norm(error),1e-8))
    move(position+error,1)
   reason='Goal success condition not reached'
  except Success:success=True
  except (ValueError,RuntimeError)as error:reason=str(error)
  result=dict(attempt=trial,sample=str(sample),seed=source_meta['seed'],family=entry['group'],valid=success,task_success=success,steps=len(records),episode_return=reward_total,rejection=reason,phases=phases,teacher_uses_privileged_geometry=True,collection_output=str(a.output),route=dict(carry_drop=a.carry_drop,follow_azimuth=a.follow_azimuth,joint_transfer=a.joint_transfer))
  results.append(result);print(json.dumps(result),flush=True)
  if success:
   arrays={k:v for k,v in data.items()if k.startswith(('reset_','pregrasp_'))}
   arrays.update(observations=np.stack([r[0]for r in records]),actions=np.stack([r[1]for r in records]),object_states=np.asarray(objects),forces=np.asarray(forces),proprio=np.asarray(proprio),bounds=bounds,metadata=np.array(json.dumps(result)))
   out=a.output/'accepted'/f'transport-{trial:03d}.npz';tmp=out.with_suffix('.tmp')
   with tmp.open('wb')as f:np.savez_compressed(f,**arrays)
   tmp.replace(out);out.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
   if a.publish_successes:
    a.publish_successes.mkdir(parents=True,exist_ok=True)
    published=a.publish_successes/(a.output.name+'-'+out.name);temporary=published.with_suffix('.tmp')
    shutil.copy2(out,temporary);temporary.replace(published)
    shutil.copy2(out.with_suffix('.json'),published.with_suffix('.json'))
  (a.output/'results.json').write_text(json.dumps(dict(attempts=results,successful_demonstrations=sum(r['task_success']for r in results)),indent=2)+'\n')
 env.close()
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

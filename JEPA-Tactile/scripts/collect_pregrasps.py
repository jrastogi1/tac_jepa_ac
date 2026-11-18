"""Search simulator IK pregrasps; save only verified opposing-contact lift demos."""
import argparse,json,sys,time,hashlib,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--attempts',type=int,default=200)
p.add_argument('--target',type=int,default=64)
p.add_argument('--seed',type=int,default=0)
p.add_argument('--worker',type=int,default=0)
p.add_argument('--position-sigma',type=float,default=.003)
p.add_argument('--angle-sigma',type=float,default=3.)
p.add_argument('--lift',type=float,default=.06)
p.add_argument('--warmup-steps',type=int,default=12)
p.add_argument('--min-lift',type=float,default=.04)
p.add_argument('--hold-steps',type=int,default=5)
p.add_argument('--hand-ik',action='store_true')
p.add_argument('--pad-preload',type=float,default=.01)
p.add_argument('--candidate-offset',type=int,default=0)
p.add_argument('--anchors-from',type=Path,nargs='*',default=[])
p.add_argument('--local-probability',type=float,default=.8)
p.add_argument('--fixed-reset-seed',type=int)
p.add_argument('--low-grasp',action='store_true')
p.add_argument('--closure-sigma',type=float,default=.03)
p.add_argument('--reset-flush-steps',type=int,default=0)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);(a.output/'accepted').mkdir(exist_ok=True)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
 import numpy as np,torch
 from scipy.spatial.transform import Rotation
 from pxr import UsdGeom
 from dataclasses import asdict
 from jepa_tactile.learning.experiment import create_env
 from jepa_tactile.learning.ppo import actor_observation
 from jepa_tactile.manipulation import ArmKinematics,JOINT_NAMES
 from jepa_tactile.pregrasp import candidate,pose,solve_bounded,opposing_contact,accepted,plan_lift,fit_hand_to_cylinder
 torch.set_num_threads(2);rng=np.random.default_rng(a.seed)
 env=create_env('grasp',ROOT/'configs/grasp-ppo-staged.json');kin=ArmKinematics(env.robot_metadata)
 limits=env.robot.data.soft_joint_pos_limits[0,env.q_indices].cpu().numpy().copy()
 # The generated object's collision mesh is in the object's local frame.
 mesh=UsdGeom.Mesh(env.stage.GetPrimAtPath('/World/Object/geometry'))
 points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
 if points.ndim!=2 or points.shape[1]!=3:raise ValueError('Missing cylinder collision mesh')
 half=(points.max(0)-points.min(0))/2
 radius=float(max(half[:2]));geometry=dict(radius=radius,half_height=float(half[2]),source='/World/Object/geometry',method='collision-mesh XY half extent; cylindrical approximation')
 (a.output/'collection-config.json').write_text(json.dumps(dict(environment=asdict(env.cfg),arguments={k:str(v)if isinstance(v,Path)else [str(t)for t in v]if isinstance(v,list)else v for k,v in vars(a).items()},geometry=geometry,joint_names=JOINT_NAMES,privileged_teacher=True,success_definition='>=4cm lift for final hold window with opposing thumb/finger contacts; not full transport success',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2)+'\n')
 anchors=[]
 for source in a.anchors_from:
  for f in sorted((source/'accepted').glob('*.json')):
   saved=json.loads(f.read_text())
   if saved['valid']:
    anchor=saved['candidate'];anchor['reset_seed']=saved['seed'];anchor['root_group']=anchor.get('root_group')or str(source.resolve())+':'+anchor.get('root',anchor['id']);anchors.append(anchor)
 successes=0;transitions=0;start_time=time.time()
 for trial in range(a.attempts):
  identifier=f'w{a.worker:02d}-t{trial:05d}';seed=a.seed+trial
  parent=rng.choice(anchors) if anchors and rng.random()<a.local_probability else None
  c=candidate(rng,trial+a.worker*8+a.candidate_offset,radius,parent,a.position_sigma,a.angle_sigma,closure_sigma=a.closure_sigma);c['id']=identifier;c['root']=c.get('root') or identifier;c['root_group']=c.get('root_group')or str(a.output.resolve())+':'+identifier
  if parent is not None:seed=int(parent['reset_seed'])
  if a.fixed_reset_seed is not None:seed=a.fixed_reset_seed
  c['reset_seed']=seed
  if a.low_grasp and parent is None:
   c['offset']=np.array([[-.025,-.015,-.005][trial%3],-.045,radius+.015+.01*((trial//3)%3)])
  obs,_=env.reset(seed=seed)
  initial=env.object.data.root_state_w[0].cpu().numpy().copy()
  center=initial[:3]+c['offset'];target=pose(center,c['angles'])
  records=[];forces=[];proprios=[];object_states=[];joint_states=[];joint_targets=[];phases=[];heights=[];oppositions=[];drifts=[];contact_trace=[]
  rejected=None;canonical=None;pregrasp=None;last_info={};phase='warmup';diagnostics={};servo_bias=np.zeros(6);last_nominal=None;warmup_actions=[]
  def state():
   return dict(robot_joint_pos=env.robot.data.joint_pos[0].cpu().numpy().copy(),robot_joint_vel=env.robot.data.joint_vel[0].cpu().numpy().copy(),robot_root_state=env.robot.data.root_state_w[0].cpu().numpy().copy(),object_root_state=env.object.data.root_state_w[0].cpu().numpy().copy(),joint_targets=env.targets[0].cpu().numpy().copy(),table_root_state=env.table.data.root_state_w[0].cpu().numpy().copy())
  def observe(o):
   forces.append(o['tactile_force'].copy());proprios.append(o['proprioception'].copy());object_states.append(env.object.data.root_state_w[0].cpu().numpy().copy());joint_states.append(env.robot.data.joint_pos[0,env.q_indices].cpu().numpy().copy())
  def command(q,record=True):
   global obs,last_info,servo_bias,last_nominal
   if np.any(q<limits[:,0]-1e-6)or np.any(q>limits[:,1]+1e-6):raise ValueError('Command outside joint bounds')
   actual=env.robot.data.joint_pos[0,env.q_indices[:6]].cpu().numpy()
   if last_nominal is not None:servo_bias=np.clip(servo_bias+.35*(last_nominal-actual),-.18,.18)
   last_nominal=q[:6].copy()
   applied=q.copy();applied[:6]=np.clip(applied[:6]+servo_bias,limits[:6,0],limits[:6,1])
   action=(2*(applied-limits[:,0])/(limits[:,1]-limits[:,0])-1).astype(np.float32)
   before=actor_observation(obs)
   obs,reward,term,trunc,info=env.step(action);last_info=info
   if record:
    records.append((before,action));joint_targets.append(applied.copy());phases.append(phase);observe(obs)
   if not record:warmup_actions.append(action.copy())
   opp,n,cos,f=opposing_contact(env.object_contacts.data.force_matrix_w[0,0].cpu().numpy())
   contact_trace.append(dict(phase=phase,opposing=opp,count=n,cosine=cos,finger_forces=f.tolist(),friction_forces=env.object_contacts.data.friction_forces_w[0,0].cpu().numpy().tolist()))
   if term or trunc:raise RuntimeError('Environment terminated before lift validation')
   return opp
  try:
   for _ in range(a.reset_flush_steps):
    obs,_,term,trunc,_=env.step(env.hold_action())
    if term or trunc:raise RuntimeError('Reset flush terminated')
   q=env.robot.data.joint_pos[0,env.q_indices].cpu().numpy().copy()
   lift_path=plan_lift(kin,target,q[:6],limits[:6],env.cfg.robot_base_height,a.lift)
   q[:6]=lift_path[0]
   opened=np.array([0,.25,.25,.25]*3+[.3,0,0,0],dtype=np.float32)
   q[6:]=opened
   # Joint writes are restricted to reset initialization. During the trial,
   # all motion is produced by the ordinary normalized position actions.
   full=env.robot.data.joint_pos.clone();full[0,env.q_indices]=torch.as_tensor(q,device=env.device)
   env.robot.write_joint_state_to_sim(full,torch.zeros_like(full));env.targets=full.clone();env.robot.set_joint_position_target(full)
   env.robot.reset();env.robot.write_data_to_sim();env.sim.forward();env.robot.update(0.);env._update_target_data(0.)
   obs=env._observation();canonical=state()
   diagnostics['initial_palm']=env.robot.data.body_pos_w[0,env.palm_index].cpu().numpy().tolist();diagnostics['target_palm']=center.tolist()
   for _ in range(a.warmup_steps):command(q,False)
   stable=env.object.data.root_pos_w[0].cpu().numpy().copy()
   if np.linalg.norm(stable[:2]-initial[:2])>.015 or abs(stable[2]-initial[2])>.015:raise ValueError('Open pregrasp displaced the object')
   palm=env.robot.data.body_state_w[0,env.palm_index].cpu().numpy().copy()
   diagnostics['settled_palm']=palm[:3].tolist();diagnostics['joint_error']=(env.robot.data.joint_pos[0,env.q_indices].cpu().numpy()-q).tolist();diagnostics['palm_error']=float(np.linalg.norm(palm[:3]-center))
   if np.linalg.norm(palm[:3]-center)>.025:raise ValueError('Pregrasp servo position error')
   pregrasp=state();initial_height=float(stable[2]);relative_start=stable-palm[:3]
   observe(obs)
   closed=np.array([0,.7,.9,.8]*3+list(c['thumb']),dtype=float)
   closed[6:12]*=c['closure'];closed[:6]*=c['closure']
   closed=np.clip(closed,limits[6:,0],limits[6:,1])
   if a.hand_ik:
    rotation=target[:3,:3]
    closed=fit_hand_to_cylinder(env.layout,closed,rotation.T@(stable-center),rotation.T@np.array([0.,0.,1.]),radius,limits[6:],penetration=a.pad_preload)
    diagnostics['closed_hand_target']=closed.tolist()
   phase='close'
   for k in range(1,17):
    u=k/16;hand=opened+(closed-opened)*(3*u*u-2*u*u*u);q[6:]=hand;command(q)
   phase='lift';previous=q[:6].copy()
   for k in range(1,21):
    previous=lift_path[k].copy()
    q[:6]=previous;q[6:]=closed;opp=command(q)
    pos=env.object.data.root_pos_w[0].cpu().numpy();palmpos=env.robot.data.body_pos_w[0,env.palm_index].cpu().numpy()
    heights.append(float(pos[2]-initial_height));oppositions.append(opp);drifts.append(float(np.linalg.norm((pos-palmpos)-relative_start)))
   phase='hold'
   for _ in range(a.hold_steps):
    opp=command(q);pos=env.object.data.root_pos_w[0].cpu().numpy();palmpos=env.robot.data.body_pos_w[0,env.palm_index].cpu().numpy()
    heights.append(float(pos[2]-initial_height));oppositions.append(opp);drifts.append(float(np.linalg.norm((pos-palmpos)-relative_start)))
   if not accepted(heights,oppositions,drifts,a.min_lift,a.hold_steps):rejected='lift_or_opposing_contact_test_failed'
  except (ValueError,RuntimeError)as error:rejected=str(error)
  valid=rejected is None
  if not valid and records:
   debug=a.output/'diagnostics';debug.mkdir(exist_ok=True)
   np.savez_compressed(debug/f'{identifier}.npz',object_states=np.asarray(object_states),joint_positions=np.asarray(joint_states),joint_targets=np.asarray(joint_targets),phases=np.asarray(phases),lift_heights=np.asarray(heights),opposing=np.asarray(oppositions),relative_drift=np.asarray(drifts),contact_trace=np.array(json.dumps(contact_trace)))
  report=dict(reset_flush_steps=a.reset_flush_steps,acceptance=dict(min_lift=a.min_lift,hold_steps=a.hold_steps,max_relative_drift=.035),diagnostics=diagnostics,id=identifier,seed=seed,valid=valid,rejection=rejected,candidate={k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in c.items()},final_contact=contact_trace[-1]if contact_trace else None,max_lift=max(heights,default=0),final_lift=heights[-1]if heights else 0,opposing_steps=sum(oppositions),max_contact_fingers=max([x['count']for x in contact_trace],default=0),max_opposing_cosine=min([x['cosine']for x in contact_trace],default=1),control_steps=len(records))
  if valid:
   arrays=dict(observations=np.stack([r[0]for r in records]),actions=np.stack([r[1]for r in records]),forces=np.asarray(forces),proprio=np.asarray(proprios),object_states=np.asarray(object_states),joint_positions=np.asarray(joint_states),joint_targets=np.asarray(joint_targets),phases=np.asarray(phases),bounds=limits,palm_target=target,lift_arm_path=lift_path,arm_configuration=pregrasp['robot_joint_pos'][env.q_indices[:6]],hand_configuration=pregrasp['robot_joint_pos'][env.q_indices[6:]],initial_object_pose=pregrasp['object_root_state'][:7],warmup_actions=np.asarray(warmup_actions),lift_heights=np.asarray(heights),opposing=np.asarray(oppositions),relative_drift=np.asarray(drifts),metadata=np.array(json.dumps(report)))
   arrays.update({'reset_'+k:v for k,v in canonical.items()});arrays.update({'pregrasp_'+k:v for k,v in pregrasp.items()})
   destination=a.output/'accepted'/f'{identifier}.npz'
   temporary=destination.with_suffix('.tmp')
   with temporary.open('wb')as f:np.savez_compressed(f,**arrays)
   temporary.replace(destination)
   metadata_path=a.output/'accepted'/f'{identifier}.json'
   temporary=metadata_path.with_suffix('.tmp');temporary.write_text(json.dumps(dict(**report,contact_trace=contact_trace),indent=2)+'\n');temporary.replace(metadata_path)
   anchors.append(report['candidate']);successes+=1;transitions+=len(records)
  with(a.output/'attempts.jsonl').open('a')as f:f.write(json.dumps(report)+'\n')
  summary=dict(attempts=trial+1,accepted=successes,expert_transitions=transitions,elapsed_seconds=time.time()-start_time,target=a.target,completed=False)
  (a.output/'status.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(dict(**summary,last_attempt=report)),flush=True)
  if successes>=a.target:break
 summary['completed']=True;(a.output/'status.json').write_text(json.dumps(summary,indent=2)+'\n');env.close()
except BaseException:
 import traceback
 traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
sys.stdout.flush();sys.stderr.flush();os._exit(0)

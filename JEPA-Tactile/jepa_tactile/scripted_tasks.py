"""Local object-aware diagnostic teachers; independent of the learned controller.

Only robot joint targets are commanded. Object/hinge poses and velocities are
never written, and no external torques, attachments or physics changes are used.
"""
import hashlib,json,uuid
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation,Slerp
from pxr import Usd,UsdPhysics
from .manipulation import ArmKinematics,ROOT,JOINT_NAMES
from .learning.replay import actor_packet,make_episode,save_episode


class TaskSuccess(Exception):pass


class ScriptedSession:
    def __init__(self,env,task,seed,name):
        self.env=env;self.task=task;self.seed=seed;self.name=name;self.phase='warmup'
        self.kin=ArmKinematics(env.robot_metadata)
        self.limits=env.robot.data.soft_joint_pos_limits[0,env.q_indices].cpu().numpy().copy()
        self.frames=[];self.frame_time=[];self.frame_phase=[];self.angles=[]
        self.packets=[];self.actions=[];self.terminal=[];self.truncated=[];self.last_info={}
        self.success=False;self.contact_peak=0.;self.tactile_peak=0.;self.steps=0;self.ticks=0
        self.ik_jumps=[]
        self.articulation=env.door if task=='door'else env.valve
        self.root_path='/World/Door'if task=='door'else'/World/Valve'
        bodies={p.GetName():str(p.GetPath())for p in Usd.PrimRange(env.stage.GetPrimAtPath('/World/Robot'))if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        self.paths=[bodies[n]for n in env.robot.body_names]+[self.root_path+'/'+n for n in self.articulation.body_names]
        original=env._physics_step
        def tick():
            original();self.ticks+=1
            self.contact_peak=max(self.contact_peak,float(env.object_contacts.data.force_matrix_w.abs().max()))
            self.tactile_peak=max(self.tactile_peak,float(env.force.abs().max()))
            if self.ticks%6==0:
                robot=env.robot.data.body_state_w[0,:,:7];target=self.articulation.data.body_state_w[0,:,:7]
                self.frames.append(torch.cat([robot,target]).cpu().numpy().copy())
                self.frame_time.append(self.ticks*env.cfg.physics_dt);self.frame_phase.append(self.phase)
                self.angles.append(self.diagnostic_angles())
        env._physics_step=tick
        obs,_=env.reset(seed=seed)
        while not obs['history_ready'][0]:obs,_,term,trunc,_=env.step(env.hold_action())
        self.packets=[actor_packet(obs)]

    def diagnostic_angles(self):
        if self.task=='door':return list(self.env.angles())
        return [self.env.angle(),self.env.evaluator.clockwise]

    def palm_pose(self):
        body=self.env.robot.data.body_state_w[0,self.env.palm_index].cpu().numpy()
        t=np.eye(4);t[:3,:3]=Rotation.from_quat(body[[4,5,6,3]]).as_matrix();t[:3,3]=body[:3]
        return t

    def fingertip_local(self,index):
        palm=self.palm_pose();tip=self.env._tips_world()[index].cpu().numpy()
        return palm[:3,:3].T@(tip-palm[:3,3])

    def command(self,q):
        action=np.clip(2*(q-self.limits[:,0])/(self.limits[:,1]-self.limits[:,0])-1,-1,1).astype(np.float32)
        obs,_,term,trunc,info=self.env.step(action);self.steps+=1;self.last_info=info
        self.actions.append(action);self.terminal.append(term);self.truncated.append(trunc);self.packets.append(actor_packet(obs))
        if bool(self.articulation.data.joint_effort_target.any()):raise RuntimeError('Unexpected direct target-joint torque')
        if not info['finite']:raise RuntimeError('Nonfinite robot or object state')
        self.success=bool(info['success'])
        if self.steps%10==0 or self.success:
            print(self.phase,'step',self.steps,'angles_deg',np.rad2deg(self.diagnostic_angles()).tolist(),
                'palm',self.palm_pose()[:3,3].tolist(),'contact_peak',self.contact_peak,
                'F_handle_w',self.env.object_contacts.data.force_matrix_w.reshape(-1,3).sum(0).cpu().numpy().tolist(),flush=True)
        if self.success:raise TaskSuccess()
        if term or trunc:raise RuntimeError(f'Task ended without success: {info}')

    def pose_step(self,pose):
        q=self.env.targets[0,self.env.q_indices].cpu().numpy().copy()
        q[:6]=self.solve_arm(pose,q[:6])
        self.command(q)

    def solve_arm(self,pose,previous):
        solution=self.kin.solve(pose,previous,self.env.cfg.robot_base_height)
        # Equivalent full revolutions should not turn a tiny Cartesian move
        # into a multi-radian wrist command.
        for j in range(6):
            choices=solution[j]+2*np.pi*np.arange(-2,3)
            choices=choices[(choices>=self.limits[j,0])&(choices<=self.limits[j,1])]
            if len(choices):solution[j]=choices[np.argmin(abs(choices-previous[j]))]
        change=float(np.abs(solution-previous).max())
        if change>.5:self.ik_jumps.append({'step':self.steps,'phase':self.phase,'max_delta_rad':change})
        return solution

    def approach(self,pose,steps=40):
        # Joint-space move to a clear pre-contact pose. The subsequent contact
        # paths are Cartesian waypoints, solved each 10 Hz control step.
        q=self.env.targets[0,self.env.q_indices].cpu().numpy().copy();end=q.copy()
        end[:6]=self.solve_arm(pose,q[:6])
        for i in range(1,steps+1):
            u=i/steps;u=10*u**3-15*u**4+6*u**5;self.command(q+(end-q)*u)
        for _ in range(4):self.pose_step(pose)

    def save(self,replay_dir=None,error=None,controller_parameters=None):
        base=ROOT/'logs'/self.name
        if self.frames:
            np.savez_compressed(str(base)+'-trajectory.npz',paths=self.paths,poses=self.frames,
                time_s=self.frame_time,phase=self.frame_phase,diagnostic_angles_rad=self.angles,fps=20,
                control_actions=self.actions,control_proprio=[p['proprio']for p in self.packets],joint_bounds=self.limits)
            self.env.export_snapshot(ROOT/f'assets/generated/{self.name}-scene.usd')
        info={k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in self.last_info.items()}
        report={'task':self.task,'success':self.success,'seed':self.seed,'control_steps':self.steps,
            'simulation_time_s':self.ticks*self.env.cfg.physics_dt,'last_info':info,
            'diagnostic_angle_columns':['handle','door']if self.task=='door'else['joint_angle','clockwise_rotation'],
            'peak_contact_force_component_N':self.contact_peak,'peak_nominal_tactile_component':self.tactile_peak,
            'direct_target_torques':False,'object_pose_or_velocity_writes_after_reset':False,
            'robot_state_writes_after_reset':False,'environment_config':asdict(self.env.cfg),
            'controller_parameters':controller_parameters,'error':error,
            'large_ik_target_changes':self.ik_jumps,
            'policy':'Object-aware scripted joint-PD teacher; no learned JEPA/CEM control'}
        if self.success and replay_dir is not None:
            config_hash=hashlib.sha256(json.dumps(asdict(self.env.cfg),sort_keys=True).encode()).hexdigest()[:12]
            meta={'schema':'tactile-episode-v1','episode_id':f'scripted-{self.task}-{self.seed}-{uuid.uuid4().hex[:8]}',
                'split_group':f'scripted-{self.task}-{self.seed}-{config_hash}','task':self.task,'seed':self.seed,
                'domain':'force','control_hz':10,'tactile_hz':100,'action_mode':'position','joint_names':JOINT_NAMES,
                'teacher_uses_privileged_state':True,'policy':'scripted_contact_teacher','task_success':True,
                'environment_config':asdict(self.env.cfg)}
            episode=make_episode(self.packets,self.actions,self.terminal,self.truncated,self.limits,meta)
            path=Path(replay_dir)/f'{meta["episode_id"]}.npz';save_episode(path,episode);report['replay_episode']=str(path)
        Path(str(base)+'.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)
        return report


def run_valve(session,tilt=2.1,radius=.052,depth=.008,sweep_degrees=165.):
    s=session;env=s.env;center=env.center();angle=env.angle()
    # Select an equivalent spoke on the robot-facing side, preserving the
    # sampled initial valve angle rather than resetting it to a special fixture.
    theta0=(angle+np.pi/4)%(np.pi/2)-np.pi/4
    tip=s.fingertip_local(1)
    def pose(theta,z):
        r=Rotation.from_euler('z',theta).as_matrix()@Rotation.from_euler('y',tilt).as_matrix()
        point=center+[radius*np.cos(theta),radius*np.sin(theta),z]
        target=np.eye(4);target[:3,:3]=r;target[:3,3]=point-r@tip;return target
    s.phase='approach';s.approach(pose(theta0,.07),40)
    s.phase='press'
    for z in np.linspace(.07,depth,12):s.pose_step(pose(theta0,z))
    s.phase='rotate clockwise'
    for theta in np.linspace(theta0,theta0-np.deg2rad(sweep_degrees),65):s.pose_step(pose(theta,depth))
    # Frictional slip can leave the spindle a few degrees behind the hand.
    # Continue a bounded additional stroke rather than declaring near-success.
    for extra in np.linspace(0.,np.deg2rad(35.),18)[1:]:s.pose_step(pose(theta-extra,depth))
    raise RuntimeError('Clockwise stroke did not pass the original 135-degree success threshold')


def run_door(session,tilt=2.6,lever_radius=.12,press_depth=0.,turn_degrees=65.,open_degrees=60.,contact_x=-.085,lead_degrees=2.):
    s=session;env=s.env;tip=s.fingertip_local(0)
    origin=env.door.data.body_pos_w[0,env.door.body_names.index('Frame')].cpu().numpy().copy()
    def pose(phi,psi,clearance=0.):
        rz=Rotation.from_euler('z',psi).as_matrix();rx=Rotation.from_euler('x',phi).as_matrix()
        point=origin+rz@(np.array([-env.cfg.door_thickness/2,env.cfg.door_width-env.cfg.handle_edge_inset,env.cfg.handle_height])
            +rx@[contact_x,-lever_radius,0.])
        r=Rotation.from_euler('z',min(psi,np.deg2rad(25.))).as_matrix()@Rotation.from_euler('y',tilt).as_matrix()
        target=np.eye(4);target[:3,:3]=r;target[:3,3]=point-r@tip+[0,0,clearance-press_depth]
        return target
    s.phase='approach';s.approach(pose(0.,0.,.10),40)
    s.phase='touch lever'
    for z in np.linspace(.10,0.,10):s.pose_step(pose(0.,0.,z))
    s.phase='turn lever'
    for phi in np.linspace(0.,np.deg2rad(turn_degrees),35):s.pose_step(pose(phi,env.angles()[1]))
    if not env.evaluator.rotated:raise RuntimeError('Robot contact did not release the 60-degree latch')
    s.phase='pull door'
    lead=lead_degrees;previous_progress=env.angles()[1];command_phi=phi
    for i in range(100):
        actual_phi,actual_psi=env.angles()
        # Follow the real leaf while pressing its lever's back face. Angular
        # lead also shifts contact toward the lever's front face, so it is
        # configurable and defaults to zero for this narrow handle.
        if i and i%5==0:
            if actual_psi-previous_progress<np.deg2rad(1.):lead=min(lead+2.,6.)
            previous_progress=actual_psi
        psi=min(actual_psi+np.deg2rad(lead),np.deg2rad(open_degrees))
        # Regulate above the latch threshold instead of jamming the lever at
        # its 85-degree hard stop, which creates a large closing reaction.
        command_phi=np.clip(command_phi+.25*(np.deg2rad(70.)-actual_phi),np.deg2rad(45.),np.deg2rad(82.))
        s.pose_step(pose(command_phi,psi))
    raise RuntimeError('Pull stroke did not pass the original 50-degree door threshold')

"""Clockwise valve turning with the shared UR5e, Xela hand and observation API."""
import json
import numpy as np
import torch
from isaaclab.assets import Articulation,ArticulationCfg,RigidObject,RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from .grasp_transport_env import GraspTransportEnv
from .manipulation import ROOT
from .valve import ValveConfig,ValveEvaluator,PaperValveReward


class ValveEnv(GraspTransportEnv):
    def __init__(self,cfg=None,device='cuda:0'): super().__init__(cfg or ValveConfig(),device)

    def _target_asset(self):
        self.target_prim_path='/World/Valve/Handle'
        provenance=json.loads((ROOT/'configs/valve-provenance.json').read_text())
        if any(not np.isclose(getattr(self.cfg,k),v)for k,v in provenance['asset_parameters'].items()):
            raise ValueError('Stale valve asset: rebuild with scripts/build_valve_asset.py --config YOUR_CONFIG')
        return ROOT/'assets/generated/dextouch-valve.usda'

    def _create_scene_support(self): self._create_ground()
    def _create_goal(self): pass
    def _support_targets(self): return ['/World/Valve/Mount']
    def _task_size(self): return 2
    def _task_vector(self): return np.array(self.cfg.spawn_half_range,dtype=np.float32)
    def nominal_origin(self): return (*self.cfg.valve_center_xy,0.)

    def _spawn_target(self,path):
        if not path.exists():raise FileNotFoundError('Run scripts/build_valve_asset.py')
        self.valve=Articulation(ArticulationCfg(prim_path='/World/Valve',
            spawn=sim_utils.UsdFileCfg(usd_path=str(path),activate_contact_sensors=True,
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=self.cfg.contact_offset,rest_offset=0.)),
            init_state=ArticulationCfg.InitialStateCfg(pos=self.nominal_origin(),joint_pos={'valve_joint':0.}),
            actuators={'spindle':ImplicitActuatorCfg(joint_names_expr=['valve_joint'],stiffness=0.,
                damping=self.cfg.valve_damping,effort_limit_sim=5.,velocity_limit_sim=self.cfg.valve_velocity_limit)}))
        self.object=RigidObject(RigidObjectCfg(prim_path=self.target_prim_path,spawn=None))
        self.object_half_height=self.cfg.handle_radius

    def _initialize_task_models(self):
        self.valve_index=self.valve.joint_names.index('valve_joint')
        self.evaluator=ValveEvaluator(self.cfg);self.paper_reward=PaperValveReward(self.cfg)

    def _reset_target(self):
        origin=np.array(self.nominal_origin(),dtype=float)
        origin[:2]+=self.np_random.uniform(-np.array(self.cfg.spawn_half_range),self.cfg.spawn_half_range)
        angle=float(self.np_random.uniform(-np.pi,np.pi))
        state=self.valve.data.default_root_state.clone()
        state[0,:3]=torch.as_tensor(origin,device=self.device)
        state[0,3:7]=torch.tensor([1.,0.,0.,0.],device=self.device);state[0,7:]=0
        self.valve.write_root_pose_to_sim(state[:,:7]);self.valve.write_root_velocity_to_sim(state[:,7:])
        q=torch.zeros_like(self.valve.data.default_joint_pos);q[:,self.valve_index]=angle
        self.valve.write_joint_state_to_sim(q,torch.zeros_like(q))
        self.valve.set_joint_position_target(q);self.valve.set_joint_effort_target(torch.zeros_like(q))
        self.valve.reset();self.object.reset()
        self.reset_origin=origin.copy();self.initial_angle=angle

    def _reset_task(self):
        self.evaluator.reset(self.angle())
        self.paper_reward.reset(self._tips_world().cpu().numpy(),self.center())

    def _write_target_data(self): self.valve.write_data_to_sim()
    def _update_target_data(self,dt):
        self.valve.update(dt);self.object.update(dt)
        if dt>0:self.evaluator.update(self.angle())
    def angle(self): return float(self.valve.data.joint_pos[0,self.valve_index])
    def center(self):
        # The articulation owns resets. Its body cache is invalidated by root
        # writes, unlike the read-only RigidObject view during zero-dt resets.
        i=self.valve.body_names.index('Handle')
        return self.valve.data.body_pos_w[0,i].cpu().numpy().copy()

    def _task_transition(self):
        info=self.evaluator.update(self.angle())
        finite=bool(torch.isfinite(self.robot.data.joint_pos).all() and torch.isfinite(self.valve.data.joint_pos).all())
        reward=float(info['success'])
        if self.cfg.reward_mode=='paper':
            reward,terms=self.paper_reward.update(self._tips_world().cpu().numpy(),self.center(),
                info['clockwise_angle_rad'],self.robot.data.joint_vel[0,self.q_indices].cpu().numpy(),info['success'])
            info['privileged_reward_terms']=terms
        info.update({'finite':finite,'magnetic_calibration_available':False,'diagnostic_valve_center_world':self.center()})
        return reward,info['success'] or not finite,info

    def _target_snapshot_states(self,stage):
        return [(stage.GetPrimAtPath('/World/Valve/'+name),self.valve.data.body_state_w[0,i])
                for i,name in enumerate(self.valve.body_names)]

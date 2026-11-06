"""DexTouch-style seek-handle, rotate and pull task using shared robot/touch code."""
import numpy as np
import torch
import json
from isaaclab.assets import Articulation,ArticulationCfg,RigidObject,RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
import isaaclab.sim as sim_utils
from .grasp_transport_env import GraspTransportEnv
from .manipulation import ROOT
from .door import DoorConfig,DoorLatch,DoorEvaluator,PaperDoorReward


class DoorEnv(GraspTransportEnv):
    def __init__(self,cfg=None,device='cuda:0'):
        super().__init__(cfg or DoorConfig(),device)

    def _target_asset(self):
        self.target_prim_path='/World/Door/Handle'
        provenance=json.loads((ROOT/'configs/door-provenance.json').read_text())
        if any(not np.isclose(getattr(self.cfg,k),v)for k,v in provenance['asset_parameters'].items()):
            raise ValueError('Door geometry/mass differs from built asset: rebuild with scripts/build_door_asset.py --config YOUR_CONFIG')
        return ROOT/'assets/generated/dextouch-door.usda'

    def _create_scene_support(self): self._create_ground()
    def _create_goal(self): pass
    def _support_targets(self): return ['/World/Door/Panel','/World/Door/Frame']
    def _task_size(self): return 2
    def _task_vector(self): return np.array(self.cfg.spawn_half_range,dtype=np.float32)

    def _spawn_target(self,path):
        if not path.exists():raise FileNotFoundError('Run scripts/build_door_asset.py')
        self.door=Articulation(ArticulationCfg(prim_path='/World/Door',
            spawn=sim_utils.UsdFileCfg(usd_path=str(path),activate_contact_sensors=True,
                collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=self.cfg.contact_offset,rest_offset=0.)),
            init_state=ArticulationCfg.InitialStateCfg(pos=self.nominal_origin(),
                joint_pos={'door_hinge':0.,'handle_hinge':0.}),
            actuators={
                'leaf':ImplicitActuatorCfg(joint_names_expr=['door_hinge'],stiffness=0.,
                    damping=self.cfg.hinge_damping,effort_limit_sim=10.,velocity_limit_sim=2.),
                'lever':ImplicitActuatorCfg(joint_names_expr=['handle_hinge'],
                    stiffness=self.cfg.handle_stiffness,damping=self.cfg.handle_damping,
                    effort_limit_sim=3.,velocity_limit_sim=4.)}))
        # Read-only rigid view of the articulated handle, for shared TacSL/data
        # adapters. Reset/control always goes through the door articulation.
        self.object=RigidObject(RigidObjectCfg(prim_path=self.target_prim_path,spawn=None))
        self.object_half_height=0.

    def nominal_origin(self):
        # Center the red lever's grasp region horizontally in front of the arm.
        return (self.cfg.door_plane_x,-(self.cfg.door_width-self.cfg.handle_edge_inset-.075),self.cfg.door_bottom)

    def _initialize_task_models(self):
        self.latch=DoorLatch(self.cfg);self.evaluator=DoorEvaluator(self.cfg);self.paper_reward=PaperDoorReward(self.cfg)
        self.door_index=self.door.joint_names.index('door_hinge')
        self.handle_index=self.door.joint_names.index('handle_hinge')
        self._last_latch=None

    def _reset_target(self):
        origin=np.array(self.nominal_origin(),dtype=float)
        offsets=self.np_random.uniform(-np.array(self.cfg.spawn_half_range),np.array(self.cfg.spawn_half_range))
        origin[1:]+=offsets  # Horizontal Y and vertical Z; no yaw randomization.
        root=self.door.data.default_root_state.clone();root[0,:3]=torch.tensor(origin,device=self.device)
        root[0,3:7]=torch.tensor([1.,0.,0.,0.],device=self.device);root[0,7:]=0
        self.door.write_root_pose_to_sim(root[:,:7])
        self.door.write_root_velocity_to_sim(root[:,7:])
        q=torch.zeros_like(self.door.data.default_joint_pos)
        self.door.write_joint_state_to_sim(q,q)
        rest=q.clone();rest[:,self.handle_index]=self.cfg.handle_preload_angle
        self.door.set_joint_position_target(rest);self.door.set_joint_effort_target(q)
        self.door.reset();self.object.reset()
        self.latch.reset();self._last_latch=None
        self._set_latch_limit(False)
        self.reset_origin=origin.copy()

    def _reset_task(self):
        self.evaluator.reset()
        self.paper_reward.reset(self._tips_world().cpu().numpy(),self.handle_position())

    def _write_target_data(self): self.door.write_data_to_sim()
    def _update_target_data(self,dt): self.door.update(dt);self.object.update(dt)

    def angles(self):
        q=self.door.data.joint_pos[0]
        return float(q[self.handle_index]),float(q[self.door_index])

    def _set_latch_limit(self,released):
        if self._last_latch is released:return
        limits=self.door.data.joint_pos_limits.clone()
        limits[:,self.door_index,0]=0.
        limits[:,self.door_index,1]=self.cfg.door_max_angle if released else self.cfg.locked_hinge_slack
        self.door.write_joint_position_limit_to_sim(limits)
        self._last_latch=released

    def _before_physics_step(self):
        phi,psi=self.angles();released=self.latch.update(phi,psi)
        self._set_latch_limit(released)
        # Evaluate at physics frequency: do not miss a brief threshold crossing
        # between two 10 Hz policy observations.
        self.evaluator.update(phi,psi)

    def handle_position(self):
        from isaaclab.utils.math import quat_apply
        s=self.door.data.body_state_w[0,self.door.body_names.index('Handle')]
        p=s[:3]+quat_apply(s[3:7],torch.tensor([-.10,-.075,0.],device=self.device))
        return p.cpu().numpy()

    def _task_transition(self):
        phi,psi=self.angles();info=self.evaluator.update(phi,psi)
        finite=bool(torch.isfinite(self.robot.data.joint_pos).all() and torch.isfinite(self.door.data.joint_pos).all())
        reward=float(info['success'])
        if self.cfg.reward_mode=='paper':
            reward,terms=self.paper_reward.update(self._tips_world().cpu().numpy(),self.handle_position(),
                phi,psi,self.robot.data.joint_vel[0,self.q_indices].cpu().numpy(),info['handle_rotated'],info['success'])
            info['privileged_reward_terms']=terms
        info.update({'latch_released':self.latch.released,'finite':finite,
                     'magnetic_calibration_available':False,'diagnostic_handle_position_world':self.handle_position()})
        return reward,info['success'] or not finite,info

    def _target_snapshot_states(self,stage):
        return [(stage.GetPrimAtPath('/World/Door/'+name),self.door.data.body_state_w[0,i])
                for i,name in enumerate(self.door.body_names)]

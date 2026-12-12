"""Vectorized fixed-wrist Allegro force-only reorientation development scene.

Import only after SimulationApp startup. Stock Isaac Lab 2.3.2 robot settings
are retained; object geometry, tactile observations, and action interface change.
"""
import json
from pathlib import Path
import torch
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg,RigidObjectCfg
from isaaclab.scene import InteractiveScene,InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.allegro import ALLEGRO_HAND_CFG
ROOT=Path(__file__).resolve().parents[2]
FINGERS=('index','middle','ring','thumb')
LINKS=[f'{f}_link_{i}' for f in FINGERS for i in range(4)]

class ReorientationEnv:
 def __init__(self,num_envs=256,config=None,device='cuda:0',track_contact_points=False):
  self.cfg=json.loads((ROOT/'configs/reorientation-v1.json').read_text()) if config is None else config
  self.device=device;self.n=num_envs;cfg=self.cfg
  self.sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=cfg['physics_dt'],device=device,
    physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=cfg['friction'],dynamic_friction=cfg['friction']),
    physx=sim_utils.PhysxCfg(bounce_threshold_velocity=.2)))
  robot=ALLEGRO_HAND_CFG.copy();robot.prim_path='{ENV_REGEX_NS}/Robot'
  robot.spawn.usd_path=str(ROOT/'assets/vendor/isaac/Robots/WonikRobotics/AllegroHand/allegro_hand_instanceable.usd')
  robot.spawn.activate_contact_sensors=True
  @configclass
  class Scene(InteractiveSceneCfg):
   hand:ArticulationCfg=robot
   object:RigidObjectCfg=RigidObjectCfg(prim_path='{ENV_REGEX_NS}/Object',
    spawn=sim_utils.CuboidCfg(size=tuple(cfg['size']),activate_contact_sensors=True,
     collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=.001,rest_offset=0.),
     rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,enable_gyroscopic_forces=True,
       solver_position_iteration_count=8,solver_velocity_iteration_count=0),
     mass_props=sim_utils.MassPropertiesCfg(mass=cfg.get('object_mass'),density=cfg['density'] if 'object_mass' not in cfg else None),
     physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=cfg['friction'],dynamic_friction=cfg['friction']),
     visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.8,.25,.1))),
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,-.17,.56)))
   tactile:ContactSensorCfg=ContactSensorCfg(prim_path='{ENV_REGEX_NS}/Object',update_period=0.,
    filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/'+name for name in LINKS],
    max_contact_data_count_per_prim=128,track_friction_forces=False,
    track_contact_points=track_contact_points)
  self.scene=InteractiveScene(Scene(num_envs=num_envs,env_spacing=.75,replicate_physics=True))
  self.hand=self.scene['hand'];self.object=self.scene['object'];self.sensor=self.scene['tactile']
  self.sim.reset();self.scene.update(cfg['physics_dt'])
  self.names=[f'{f}_joint_{i}' for f in FINGERS for i in range(4)]
  self.ids=[self.hand.joint_names.index(n) for n in self.names]
  self.bounds=self.hand.data.soft_joint_pos_limits[0,self.ids].clone()
  self.synergies=torch.zeros(16,4,device=device)
  self.synergies[[1,2,3,5,6,7,9,10,11],0]=torch.tensor([1.,.6,.3]*3,device=device)
  self.synergies[[13,14,15],0]=torch.tensor([.3,.6,.4],device=device)
  self.synergies[[1,2,3,9,10,11],1]=torch.tensor([1.,.6,.3,-1.,-.6,-.3],device=device)
  self.synergies[[12,13,14,15],2]=torch.tensor([1.,.2,-.4,-.2],device=device)
  self.synergies[[0,4,8,12],3]=torch.tensor([1.,1.,1.,-.5],device=device)
  self.action_dim = 4
  self.action_basis = self.cfg['action_scale'] * self.synergies
  if self.cfg.get('joint_residual_scale',0):
   # Keep the four familiar synergies and add independent joint directions.
   q,_ = torch.linalg.qr(self.synergies.cpu(), mode='complete')
   self.action_basis = torch.cat((self.action_basis, q[:,4:].to(device)*self.cfg['joint_residual_scale']),dim=1)
   self.action_dim = self.action_basis.shape[1]
  self.base=self.hand.data.default_joint_pos[:,self.ids].clone();self.targets=self.base.clone()
  self.history=torch.zeros(num_envs,cfg['history'],16,3,device=device)
  self.initial_position=self.object.data.root_pos_w.clone()
 def command(self,q,track_tactile=True):
  q=torch.maximum(torch.minimum(q,self.bounds[:,1]),self.bounds[:,0]);self.targets=q.clone()
  self.hand.set_joint_position_target(q,joint_ids=self.ids)
  for _ in range(self.cfg['decimation']):
   self.scene.write_data_to_sim();self.sim.step(render=False);self.scene.update(self.cfg['physics_dt'])
  if not track_tactile:return
  forces=self.sensor.data.force_matrix_w[:,0]
  assert forces.shape==(self.n,16,3),forces.shape
  self.history=torch.cat((self.history[:,1:],forces[:,None]),dim=1)
  return self.observe()
 def observe(self):return self.history.clone()
 def step(self,action,track_tactile=True):
  action=torch.as_tensor(action,device=self.device,dtype=torch.float32).clamp(-1,1)
  if self.action_dim == 4:
   return self.command(self.base+self.cfg['action_scale']*(action@self.synergies.T),track_tactile)
  return self.command(self.base+action@self.action_basis.T,track_tactile)
 def reset_open(self):
  q=self.hand.data.default_joint_pos.clone();root=self.hand.data.default_root_state.clone();root[:,:3]+=self.scene.env_origins
  state=self.object.data.default_root_state.clone();state[:,:3]+=self.scene.env_origins
  self.hand.write_root_state_to_sim(root);self.hand.write_joint_state_to_sim(q,torch.zeros_like(q))
  self.object.write_root_state_to_sim(state);self.scene.reset();self.targets=q[:,self.ids].clone()
  self.hand.set_joint_position_target(self.targets,joint_ids=self.ids);self.history.zero_();self.sim.forward();self.scene.update(0.)
  self.initial_position=state[:,:3].clone()
 def snapshot(self):
  state=self.object.data.root_state_w.clone();state[:,:3]-=self.scene.env_origins
  return dict(joint_pos=self.hand.data.joint_pos[:,self.ids].clone(),joint_vel=self.hand.data.joint_vel[:,self.ids].clone(),
   object_state=state,targets=self.targets.clone(),base=self.base.clone(),history=self.history.clone())
 def restore(self,snapshot,indices=None,warmup=10):
  ix=torch.arange(self.n,device=self.device) if indices is None else torch.as_tensor(indices,device=self.device)
  q=self.hand.data.default_joint_pos.clone();qd=torch.zeros_like(q)
  q[:,self.ids]=snapshot['joint_pos'][ix];qd[:,self.ids]=snapshot['joint_vel'][ix]
  self.hand.write_joint_state_to_sim(q,qd)
  state=snapshot['object_state'][ix].clone();state[:,:3]+=self.scene.env_origins
  self.object.write_root_state_to_sim(state);self.scene.reset();self.targets=snapshot['targets'][ix].clone()
  self.base=snapshot['base'][ix].clone();self.history=snapshot['history'][ix].clone()
  self.hand.set_joint_position_target(self.targets,joint_ids=self.ids);self.sim.forward();self.scene.update(0.)
  # Rebuild contact caches and the full history with genuine observations.
  # Snapshot restoration does not claim to restore PhysX solver caches.
  self.history.zero_()
  for _ in range(warmup):self.step(torch.zeros(self.n,self.action_dim,device=self.device))
  self.initial_position=self.object.data.root_pos_w.clone()
 def restore_lanes(self, snapshot, source, lanes):
  """Restore selected lanes without stepping or resetting the other hands."""
  q = self.hand.data.default_joint_pos[lanes].clone()
  qd = torch.zeros_like(q)
  q[:, self.ids] = snapshot['joint_pos'][source]
  qd[:, self.ids] = snapshot['joint_vel'][source]
  state = snapshot['object_state'][source].clone()
  state[:, :3] += self.scene.env_origins[lanes]
  self.hand.write_joint_state_to_sim(q, qd, env_ids=lanes)
  self.object.write_root_state_to_sim(state, env_ids=lanes)
  self.scene.reset(lanes)
  self.targets[lanes] = snapshot['targets'][source]
  self.base[lanes] = snapshot['base'][source]
  self.history[lanes] = 0
  self.initial_position[lanes] = state[:, :3]
  self.hand.set_joint_position_target(self.targets[lanes], joint_ids=self.ids, env_ids=lanes)

 def object_state(self):
  state=self.object.data.root_state_w.clone();state[:,:3]-=self.scene.env_origins
  return state
 def score_state(self):
  state=self.object_state()
  force=self.sensor.data.force_matrix_w[:,0].reshape(self.n,4,4,3).sum(2)
  contacts=(force.norm(dim=-1)>.05).sum(1)
  retained=(self.object.data.root_pos_w-self.initial_position).norm(dim=-1)<self.cfg['drop_distance']
  return dict(state=state,contacts=contacts,retained=retained,contact_retained=retained&(contacts>=2),force=force)
 def close(self):type(self.sim).clear_instance()

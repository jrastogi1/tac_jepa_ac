"""Single-scene Gymnasium grasp-and-transport development environment.

Import after SimulationApp startup. Observations contain no object state.
Physics contacts move the object; TacSL measures SDF overlap but does not apply
extra forces. Compliant PhysX material parameters are explicitly uncalibrated.
"""
import json
import numpy as np
import torch
import gymnasium as gym
from gymnasium import spaces
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Gf
import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
from isaaclab_assets.sensors import GELSIGHT_R15_CFG
from .manipulation import ROOT, ARM_JOINTS, JOINT_NAMES, GraspTransportConfig, TransportEvaluator, PaperGraspReward, StagedGraspReward
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from .layout import XelaLayout
from .adapter import TactileHistory, assemble_patches, tactile_force_xyz
from .tacsl import XelaTacSLCfg


class GraspTransportEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg=None, device="cuda:0"):
        super().__init__()
        self.cfg = cfg or GraspTransportConfig()
        self.cfg.validate()
        self.robot_metadata = json.loads((ROOT / "configs/manipulation-robot.json").read_text())
        object_path=self._target_asset()
        self.layout = XelaLayout()
        surface_path=ROOT/'configs/xela-contact-surfaces.json'
        if not surface_path.exists(): raise FileNotFoundError('Run scripts/project_contact_surfaces.py first')
        surfaces=json.loads(surface_path.read_text())
        manifest=self.layout.manifest()
        if surfaces['source_sha256']!=manifest['source_sha256'] or surfaces['mesh_sha256']!=manifest['source_mesh_sha256']:
            raise ValueError('Stale contact-surface projection: regenerate from pinned CAD')
        self.device = device
        self.sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=self.cfg.physics_dt, device=device,
            physx=sim_utils.PhysxCfg(solver_type=1, min_position_iteration_count=16,
                                    min_velocity_iteration_count=4),
            log_dir=str(ROOT / "logs/isaaclab-grasp")))
        self.stage = self.sim.stage
        initial_q = dict(zip(ARM_JOINTS, self.robot_metadata["initial_arm_joint_positions"]))
        initial_q.update({f"joint_{i}": (.28 if i == 12 else 0.) for i in range(16)})
        self.robot = Articulation(ArticulationCfg(
            prim_path="/World/Robot",
            spawn=sim_utils.UsdFileCfg(usd_path=str(ROOT / "assets/generated/ur5e-xela.usda"),
                activate_contact_sensors=True,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,
                    max_depenetration_velocity=1.)),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0., 0., self.cfg.robot_base_height), joint_pos=initial_q),
            actuators={
                "arm": ImplicitActuatorCfg(joint_names_expr=ARM_JOINTS, stiffness=800., damping=40.,
                    effort_limit_sim=87., velocity_limit_sim=1.),
                "hand": ImplicitActuatorCfg(joint_names_expr=["joint_.*"], stiffness=3., damping=.1,
                    effort_limit_sim=.5, velocity_limit_sim=2.)}))
        self._create_scene_support()
        self._spawn_target(object_path)
        self._create_goal()
        self._initialize_hand_sensors(surfaces)

    def _target_asset(self):
        self.target_prim_path='/World/Object'
        object_metadata=ROOT/f"assets/generated/ycb-{self.cfg.object_id}.json"
        if object_metadata.exists():
            self.object_metadata=json.loads(object_metadata.read_text())
            object_path=ROOT/self.object_metadata['usd']
        elif self.cfg.object_id=="005_tomato_soup_can":
            self.object_metadata={'half_extents_m':self.robot_metadata['object_half_extents_m']}
            object_path=ROOT/'assets/generated/ycb-soup-can.usda'
        else:
            raise FileNotFoundError(f'Build the selected reference object: {object_metadata}')
        return object_path

    def _spawn_target(self,object_path):
        self.object = RigidObject(RigidObjectCfg(prim_path="/World/Object",
            spawn=sim_utils.UsdFileCfg(usd_path=str(object_path),
                activate_contact_sensors=True,
                mass_props=sim_utils.MassPropertiesCfg(mass=self.cfg.object_mass),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,
                    max_depenetration_velocity=1.),
                collision_props=sim_utils.CollisionPropertiesCfg(
                    contact_offset=self.cfg.contact_offset, rest_offset=self.cfg.rest_offset)),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(.5, 0., .8))))
        self.object_half_height = self.object_metadata['half_extents_m'][2]

    def _create_goal(self):
        goal = UsdGeom.Sphere.Define(self.stage, "/World/Goal")
        goal.CreateRadiusAttr(.02)
        goal.CreateDisplayColorAttr([(.8, .05, .04)])
        goal.AddTranslateOp().Set(Gf.Vec3d(*self.cfg.goal_position))

    def _support_targets(self): return ['/World/Table']
    def _palm_contact_targets(self): return [self.target_prim_path,*self._support_targets(),'/World/Ground']
    def _task_size(self): return 5
    def _task_vector(self): return np.array([*self.goal,*self.cfg.spawn_half_range],dtype=np.float32)

    def _initialize_hand_sensors(self,surfaces):
        device=self.device
        # Bind only the hand's colliders to a nominal compliant material. This
        # enables passive penetration/contact response; no probe filtering or
        # kinematic object manipulation is used by the environment.
        material_cfg = sim_utils.RigidBodyMaterialCfg(static_friction=self.cfg.friction,
            dynamic_friction=self.cfg.friction, compliant_contact_stiffness=self.cfg.skin_stiffness,
            compliant_contact_damping=self.cfg.skin_damping)
        material_cfg.func("/World/Materials/Skin", material_cfg)
        material = UsdShade.Material(self.stage.GetPrimAtPath("/World/Materials/Skin"))
        # Imported collision geometry is instanceable. Instance proxies cannot
        # receive per-collider overrides, so expand this single hand before
        # binding the compliant material; otherwise every collider is skipped.
        self.expanded_hand_instances = 0
        while True:
            instances = [p for p in Usd.PrimRange(self.stage.GetPrimAtPath("/World/Robot/Hand"))
                         if p.IsInstance()]
            if not instances: break
            for p in instances:
                p.SetInstanceable(False)
                self.expanded_hand_instances += 1
        self.skin_collider_count = 0
        for p in Usd.PrimRange(self.stage.GetPrimAtPath("/World/Robot/Hand")):
            if p.HasAPI(UsdPhysics.CollisionAPI):
                self.skin_collider_count += 1
                UsdShade.MaterialBindingAPI.Apply(p).Bind(material,
                    bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
                api = PhysxSchema.PhysxCollisionAPI.Apply(p)
                api.CreateContactOffsetAttr(self.cfg.contact_offset)
                api.CreateRestOffsetAttr(self.cfg.rest_offset)
        if self.skin_collider_count != 43:
            raise RuntimeError(f"Expected 26 meshes + 17 primitive hand colliders, got {self.skin_collider_count}")
        appearance=sim_utils.PreviewSurfaceCfg(diffuse_color=(.035,.035,.035),roughness=.7)
        appearance.func("/World/Materials/ReferenceHand",appearance)
        UsdShade.MaterialBindingAPI.Apply(self.stage.GetPrimAtPath("/World/Robot/Hand")).Bind(
            UsdShade.Material(self.stage.GetPrimAtPath("/World/Materials/ReferenceHand")),
            bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        self.sensors = {}
        self.support_sensors = {}
        self.extra_sensor_banks=[{} for _ in self._support_targets()[1:]]
        for patch in self.layout.patches:
            sensor_cfg = XelaTacSLCfg(
                prim_path=f"/World/Robot/Hand/{patch.body}/sensor_{patch.name}",
                render_cfg=GELSIGHT_R15_CFG, enable_camera_tactile=False, enable_force_field=True,
                tactile_array_size=(patch.stop-patch.start, 1), tactile_margin=0.,
                contact_object_prim_path_expr=self.target_prim_path,
                normal_contact_stiffness=self.cfg.skin_stiffness,
                tangential_stiffness=1., friction_coefficient=self.cfg.friction,
                taxel_positions_body=patch.positions_body.tolist(),
                taxel_rotations_body=patch.rotations_body.tolist(),
                contact_surface_offsets_m=surfaces['patches'][patch.name]['offsets_m'])
            self.sensors[patch.name] = sensor_cfg.class_type(sensor_cfg)
            support_cfg = sensor_cfg.copy()
            support_cfg.prim_path += "_shelf"
            support_cfg.contact_object_prim_path_expr = self._support_targets()[0]
            self.support_sensors[patch.name] = support_cfg.class_type(support_cfg)
            for i,(path,bank) in enumerate(zip(self._support_targets()[1:],self.extra_sensor_banks)):
                extra=sensor_cfg.copy();extra.prim_path+=f'_support_{i}'
                extra.contact_object_prim_path_expr=path;bank[patch.name]=extra.class_type(extra)
        # A separate force measurement verifies mechanical collision response.
        self.object_contacts = ContactSensor(ContactSensorCfg(prim_path=self.target_prim_path,
            filter_prim_paths_expr=[f"/World/Robot/Hand/{name}" for name in
                                   ["palm_link"] + [f"link_{i}" for i in range(16)]],
            update_period=0., track_friction_forces=True,
            max_contact_data_count_per_prim=128))
        self.hand_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/Robot/Hand/.*", update_period=0.))
        self.palm_contacts = ContactSensor(ContactSensorCfg(prim_path="/World/Robot/Hand/palm_link",
            filter_prim_paths_expr=self._palm_contact_targets(),
            update_period=0., max_contact_data_count_per_prim=128))
        self.sim.reset()
        self.q_indices = [self.robot.joint_names.index(name) for name in JOINT_NAMES]
        if len(self.robot.joint_names) != 22: raise RuntimeError(self.robot.joint_names)
        self.palm_index = self.robot.body_names.index("palm_link")
        self.tip_patches = [next(p for p in self.layout.patches if p.body == f"link_{i}" and "aftc" in p.name)
                            for i in (3, 7, 11, 15)]
        self.contact_body_ids = [self.hand_contacts.body_names.index(f"link_{i}")
                                for i in (1,2,3,5,6,7,9,10,11,13,14,15)]
        # Figure 2 has four palm FSR sites. Positions are inferred from the
        # figure, not author calibration. Actual contact impulses are assigned
        # to the closest region; the palm force is never duplicated four times.
        self.palm_sites_local = torch.tensor([[.018,y,z] for z in (-.017,-.050)
                                              for y in (-.025,.025)], device=device)
        self.history = TactileHistory(1, device=device)
        self.force = torch.zeros(1, 368, 3, device=device)
        self.ready = False
        self.physics_steps = 0
        self.tactile_samples = 0
        self._initialize_task_models()
        self.action_space = spaces.Box(-1., 1., (22,), dtype=np.float32)
        self.observation_space = spaces.Dict({
            "proprioception": spaces.Box(-np.inf, np.inf, (69,), dtype=np.float32),
            "tactile_force": spaces.Box(-np.inf, np.inf, (368, 3), dtype=np.float32),
            "tactile_history": spaces.Box(-np.inf, np.inf, (10, 368, 3), dtype=np.float32),
            "history_ready": spaces.Box(0, 1, (1,), dtype=np.float32),
            "task": spaces.Box(-np.inf, np.inf, (self._task_size(),), dtype=np.float32)})
        if self.cfg.observation_mode == "dextouch":
            self.observation_space = spaces.Dict({
                "proprioception": spaces.Box(-np.inf, np.inf, (69,), dtype=np.float32),
                "tactile_contact": spaces.Box(0, 1, (16,), dtype=np.float32),
                "task": spaces.Box(-np.inf, np.inf, (self._task_size(),), dtype=np.float32)})
        self._needs_reset = True

    def _initialize_task_models(self):
        self.evaluator=TransportEvaluator(self.cfg);self.paper_reward=PaperGraspReward(self.cfg)
        self.staged_reward=StagedGraspReward(self.cfg)

    def _create_scene_support(self):
        """Ground-level robot beside a full-height white shelf, from reference video."""
        self._create_ground()
        self._create_shelf()

    def _create_ground(self):
        ground = sim_utils.CuboidCfg(size=(8.,8.,.05), collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.4,.4,.4)))
        ground.func("/World/Ground", ground, translation=(0,0,-.025))
        ground_prim=self.stage.GetPrimAtPath("/World/Ground")
        UsdPhysics.RigidBodyAPI.Apply(ground_prim).CreateKinematicEnabledAttr(True)
        PhysxSchema.PhysxRigidBodyAPI.Apply(ground_prim).CreateDisableGravityAttr(True)
        self.ground=RigidObject(RigidObjectCfg(prim_path="/World/Ground",spawn=None,
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0,0,-.025))))
        # Checker tiles are visual only; the continuous ground collider has no seams.
        tiles = UsdGeom.Mesh.Define(self.stage, "/World/CheckerFloor")
        verts, faces, colors = [], [], []
        for i in range(-8,8):
            for j in range(-8,8):
                k=len(verts); x,y=i*.5,j*.5
                verts.extend([(x,y,.0002),(x+.5,y,.0002),(x+.5,y+.5,.0002),(x,y+.5,.0002)])
                faces.extend([k,k+1,k+2,k+3]); colors.append((.48,.48,.48) if (i+j)%2 else (.30,.30,.30))
        tiles.CreatePointsAttr(verts); tiles.CreateFaceVertexCountsAttr([4]*len(colors))
        tiles.CreateFaceVertexIndicesAttr(faces); tiles.CreateSubdivisionSchemeAttr("none")
        tiles.CreateDisplayColorAttr(colors); tiles.GetDisplayColorPrimvar().SetInterpolation("uniform")
    def _create_shelf(self):
        # A kinematic, watertight SDF shelf supplies both physical collisions
        # and tactile measurements. The previous task sensed only the target,
        # making the shelf incorrectly invisible to touch during exploration.
        import trimesh
        mesh = trimesh.creation.box(extents=(*self.cfg.table_size_xy,self.cfg.table_height))
        prim = UsdGeom.Xform.Define(self.stage,"/World/Table").GetPrim()
        UsdGeom.Xformable(prim).AddTranslateOp().Set(Gf.Vec3d(*self.cfg.table_center_xy,self.cfg.table_height/2))
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
        geom = UsdGeom.Mesh.Define(self.stage,"/World/Table/geometry")
        geom.CreatePointsAttr([Gf.Vec3f(*v) for v in mesh.vertices])
        geom.CreateFaceVertexCountsAttr([3]*len(mesh.faces)); geom.CreateFaceVertexIndicesAttr(mesh.faces.ravel().tolist())
        geom.CreateSubdivisionSchemeAttr("none"); geom.CreateDisplayColorAttr([(.85,.85,.85)])
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr("sdf")
        PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(geom.GetPrim()).CreateSdfResolutionAttr(128)
        self.table = RigidObject(RigidObjectCfg(prim_path="/World/Table",spawn=None,
            init_state=RigidObjectCfg.InitialStateCfg(pos=(*self.cfg.table_center_xy,self.cfg.table_height/2))))

    def reset(self, *, seed=None, options=None):
        super().reset(seed=self.cfg.seed if seed is None and not hasattr(self, "targets") else seed)
        options = options or {}
        q = self.robot.data.default_joint_pos.clone()
        qd = torch.zeros_like(q)
        self.robot.write_joint_state_to_sim(q, qd)
        self.targets = q.clone()
        self.robot.set_joint_position_target(self.targets)
        self.robot.reset()
        self._reset_target()
        self._write_target_data()
        self.robot.write_data_to_sim()
        self.sim.forward()
        self.robot.update(0.)
        self._update_target_data(0.)
        for bank in [self.sensors,self.support_sensors,*self.extra_sensor_banks]:
            for sensor in bank.values():sensor.reset()
        self.object_contacts.reset()
        self.hand_contacts.reset(); self.palm_contacts.reset()
        self._contact_data_valid = False
        self.history.reset([0])
        self.force.zero_()
        self.ready = False
        self.elapsed_steps = 0
        self._reset_task()
        self._previous_force = self.force.clone()
        self._previous_q = self.robot.data.joint_pos[0,self.q_indices].clone()
        self._previous_dq = self.robot.data.joint_vel[0,self.q_indices].clone()
        self.sample_q = self._previous_q.clone(); self.sample_dq = self._previous_dq.clone()
        self.sample_time = self.tactile_samples*self.cfg.tactile_dt
        self._needs_reset = False
        return self._observation(), {"magnetic_calibration_available": False,
                                    "development_environment": True}

    def _reset_target(self):
        state = self.object.data.default_root_state.clone()
        center, ranges = np.array(self.cfg.spawn_center), np.array(self.cfg.spawn_half_range)
        offsets = self.np_random.uniform(-ranges, ranges)
        xy = center + offsets[list(self.cfg.spawn_axis_order)]
        yaw = self.np_random.uniform(-np.pi, np.pi)
        state[0, :3] = torch.tensor([*xy, self.cfg.table_height+self.object_half_height+.005], device=self.device)
        state[0, 3:7] = torch.tensor([np.cos(yaw/2), 0., 0., np.sin(yaw/2)], device=self.device)
        state[0, 7:] = 0
        self.object.write_root_state_to_sim(state)
        self.object.reset()

    def _reset_task(self):
        self.evaluator.reset(initial_height=float(self.object.data.root_pos_w[0,2]))
        self.goal = np.array(self.cfg.goal_position, dtype=np.float32)
        self.paper_reward.reset(self._tips_world().cpu().numpy(), self.object.data.root_pos_w[0].cpu().numpy(), self.goal)
        self.staged_reward.reset(self._tips_world().cpu().numpy(), self.object.data.root_pos_w[0].cpu().numpy(), self.goal)

    def _write_target_data(self):
        self.object.write_data_to_sim();self.table.write_data_to_sim()

    def _update_target_data(self,dt):
        self.object.update(dt);self.table.update(dt)

    def _before_physics_step(self): pass

    def _physics_step(self):
        self._before_physics_step()
        self.robot.write_data_to_sim()
        self._write_target_data()
        self.sim.step(render=False)
        self.robot.update(self.cfg.physics_dt)
        self._update_target_data(self.cfg.physics_dt)
        self.physics_steps += 1
        self.object_contacts.update(self.cfg.physics_dt, force_recompute=True)
        self.hand_contacts.update(self.cfg.physics_dt, force_recompute=True)
        self.palm_contacts.update(self.cfg.physics_dt, force_recompute=True)
        self._contact_data_valid = True
        patches = {}
        for patch in self.layout.patches:
            sensor = self.sensors[patch.name]; shelf = self.support_sensors[patch.name]
            sensor.update(self.cfg.physics_dt, force_recompute=True)
            shelf.update(self.cfg.physics_dt, force_recompute=True)
            a,b = sensor.data,shelf.data
            value = tactile_force_xyz(a.tactile_normal_force,a.tactile_shear_force)
            value += tactile_force_xyz(b.tactile_normal_force,b.tactile_shear_force)
            for bank in self.extra_sensor_banks:
                extra=bank[patch.name];extra.update(self.cfg.physics_dt,force_recompute=True)
                value+=tactile_force_xyz(extra.data.tactile_normal_force,extra.data.tactile_shear_force)
            # Analytic floor plane, same nominal normal/tangential model.
            body = self.robot.data.body_state_w[:,self.robot.body_names.index(patch.body)]
            points = sensor.contact_points_pos_w
            depth = (-points[...,2]).clamp(min=0)
            velocity = body[:,None,7:10] + torch.cross(body[:,None,10:13].expand_as(points),points-body[:,None,:3],dim=-1)
            speed = torch.linalg.vector_norm(velocity[...,:2],dim=-1).clamp(min=1e-9)
            floor = torch.zeros_like(points); floor[...,2] = self.cfg.skin_stiffness*depth
            friction = torch.minimum(speed,self.cfg.friction*floor[...,2])
            floor[...,:2] = -velocity[...,:2]/speed[...,None]*friction[...,None]
            value += quat_apply_inverse(a.tactile_points_quat_w,floor)
            patches[patch.name] = value
        current = assemble_patches(self.layout,patches)
        now = self.physics_steps*self.cfg.physics_dt
        q = self.robot.data.joint_pos[0,self.q_indices]; dq = self.robot.data.joint_vel[0,self.q_indices]
        # 120 Hz physics and 100 Hz JEPA history are not commensurate. Interpolate
        # bracketed samples with matching q/dq, delivered with <1 physics-step
        # latency, instead of silently changing the simulation frequency.
        next_time = (self.tactile_samples+1)*self.cfg.tactile_dt
        if next_time <= now+1e-8:
            alpha = min(1.,max(0.,(next_time-(now-self.cfg.physics_dt))/self.cfg.physics_dt))
            self.force = torch.lerp(self._previous_force,current,alpha)
            self.sample_q = torch.lerp(self._previous_q,q,alpha)
            self.sample_dq = torch.lerp(self._previous_dq,dq,alpha)
            self.sample_time = next_time
            _,ready = self.history.push(self.force,next_time)
            self.tactile_samples += 1; self.ready = bool(ready[0])
        self._previous_force = current.clone(); self._previous_q = q.clone(); self._previous_dq = dq.clone()

    def step(self, action):
        if self._needs_reset: raise RuntimeError("Call reset before stepping a new episode")
        self._apply_action(action)
        for _ in range(self.cfg.decimation): self._physics_step()
        self.elapsed_steps += 1
        reward,terminated,info=self._task_transition()
        truncated = self.elapsed_steps*self.cfg.control_dt + 1e-8 >= self.cfg.episode_seconds
        self._needs_reset = bool(terminated or truncated)
        return self._observation(), float(reward), bool(terminated), bool(truncated), info

    def _apply_action(self,action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (22,) or not np.isfinite(action).all():
            raise ValueError("Expected finite normalized 22-joint action")
        scales = torch.tensor([self.cfg.action_arm_scale]*6 + [self.cfg.action_hand_scale]*16, device=self.device)
        limits = self.robot.data.soft_joint_pos_limits[:, self.q_indices]
        command = torch.tensor(np.clip(action,-1,1),device=self.device)
        if self.cfg.action_mode == "position":
            desired = limits[...,0]+(command+1)*.5*(limits[...,1]-limits[...,0])
        else:
            desired = self.targets[:,self.q_indices]+command*scales
        self.targets[:, self.q_indices] = torch.clamp(desired, min=limits[..., 0], max=limits[..., 1])
        self.robot.set_joint_position_target(self.targets)

    def _task_transition(self):
        position = self.object.data.root_pos_w[0].cpu().numpy()
        contact = bool(torch.linalg.vector_norm(self.object_contacts.data.force_matrix_w, dim=-1).max() > .01)
        info = self.evaluator.update(position, self.object_half_height, self.goal, self.cfg.control_dt,
                                     hand_contact=contact)
        finite = bool(torch.isfinite(self.robot.data.joint_pos).all() and torch.isfinite(self.object.data.root_state_w).all())
        # Transport below shelf height is intentional (see the red reference
        # goal near the ground). Only an unheld object reaching the floor drops.
        fallen = position[2] < self.object_half_height+.01 and not contact
        terminated = info["success"] or fallen or not finite
        info.update({"object_position_world": position.copy(), "fallen": bool(fallen), "finite": finite,
                     "magnetic_calibration_available": False})
        reward = float(info["success"])
        if self.cfg.reward_mode == "paper":
            reward, terms = self.paper_reward.update(self._tips_world().cpu().numpy(),position,self.goal,
                info["object_origin_height_m"],info["ever_lifted"],self.robot.data.joint_vel[0,self.q_indices].cpu().numpy())
            info["privileged_reward_terms"] = terms
        if self.cfg.reward_mode == "staged":
            # Object sensor filters palm then link_0..15; exclude palm and
            # aggregate four links per finger. Shelf contacts cannot count.
            forces = torch.linalg.vector_norm(self.object_contacts.data.force_matrix_w[0,0], dim=-1)
            if forces.numel() != 17:
                raise RuntimeError('Expected palm plus sixteen object/hand contact filters')
            finger_contacts = (forces[1:].reshape(4,4).amax(dim=1) > self.cfg.reward_contact_threshold).cpu().numpy()
            reward, terms = self.staged_reward.update(self._tips_world().cpu().numpy(), position, self.goal,
                finger_contacts, info['ever_lifted'], info['success'],
                self.robot.data.joint_vel[0,self.q_indices].cpu().numpy())
            info['privileged_reward_terms'] = terms
            info['object_contact_fingers'] = int(finger_contacts.sum())
        return reward,terminated,info

    def hold_action(self):
        if self.cfg.action_mode == "delta": return np.zeros(22,dtype=np.float32)
        limits = self.robot.data.soft_joint_pos_limits[0,self.q_indices]
        return (2*(self.targets[0,self.q_indices]-limits[:,0])/(limits[:,1]-limits[:,0])-1).cpu().numpy()

    def _tips_world(self):
        tips = []
        for patch in self.tip_patches:
            body = self.robot.data.body_state_w[0,self.robot.body_names.index(patch.body)]
            local = torch.tensor(patch.positions_body.mean(axis=0),device=self.device,dtype=torch.float32)
            tips.append(body[:3]+quat_apply(body[3:7],local))
        return torch.stack(tips)

    def binary_contacts(self):
        if not self._contact_data_valid: return torch.zeros(16,device=self.device)
        finger = self.hand_contacts.data.net_forces_w[0,self.contact_body_ids]
        body = self.robot.data.body_state_w[0,self.palm_index]
        sites = body[:3]+quat_apply(body[3:7].expand(4,4),self.palm_sites_local)
        palm = torch.zeros(4,3,device=self.device)
        force,points,normals,_,counts,starts = self.palm_contacts.contact_physx_view.get_contact_data(dt=self.cfg.physics_dt)
        for count,start in zip(counts.flatten(),starts.flatten()):
            n,s = int(count),int(start)
            if n:
                region = torch.cdist(points[s:s+n],sites).argmin(dim=1)
                palm.index_add_(0,region,normals[s:s+n]*force[s:s+n].reshape(-1,1))
        return (torch.linalg.vector_norm(torch.cat((finger,palm)),dim=-1)>.01).float()

    def _observation(self):
        proprio = torch.cat((self.robot.data.joint_pos[0, self.q_indices],
            self.robot.data.joint_vel[0, self.q_indices],
            self.robot.data.body_state_w[0, self.palm_index],
            quat_apply_inverse(self.robot.data.body_quat_w[0,self.palm_index].expand(4,4),
                self._tips_world()-self.robot.data.body_pos_w[0,self.palm_index]).reshape(-1)))
        task = self._task_vector()
        if self.cfg.observation_mode == "dextouch":
            return {"proprioception":proprio.cpu().numpy().astype(np.float32),
                    "tactile_contact":self.binary_contacts().cpu().numpy(),"task":task}
        return {"proprioception": proprio.cpu().numpy().astype(np.float32),
                "tactile_force": self.force[0].cpu().numpy().copy(),
                "tactile_history": self.history.values[0].cpu().numpy().copy(),
                "history_ready": np.array([self.ready], dtype=np.float32),
                "task": task}

    def close(self):
        type(self.sim).clear_instance()

    def export_snapshot(self, path, show_taxels=False):
        """Export measured body poses; PhysX normally updates Fabric, not USD."""
        # Bake only a detached copy: modifying live rigid-body USD transforms
        # can invalidate physics/sensor state if stepping continues afterwards.
        stage=Usd.Stage.Open(self.stage.Flatten())
        bodies = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot"))
                  if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        states = [(bodies[name], self.robot.data.body_state_w[0, i])
                  for i, name in enumerate(self.robot.body_names)]
        states.extend(self._target_snapshot_states(stage))
        for prim, state in states:
            v = state.cpu().numpy()
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            xf.SetResetXformStack(True)
            xf.AddTranslateOp(precision=UsdGeom.XformOp.PrecisionDouble, opSuffix="snapshot").Set(Gf.Vec3d(*v[:3].tolist()))
            xf.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble, opSuffix="snapshot").Set(
                Gf.Quatd(float(v[3]), Gf.Vec3d(*v[4:7].tolist())))
        points = np.concatenate([self.sensors[p.name].data.tactile_points_pos_w[0].cpu().numpy()
                                 for p in self.layout.patches])
        dots = UsdGeom.Points.Define(stage, "/World/XelaTaxelOverlay")
        dots.CreatePointsAttr([Gf.Vec3f(*v.tolist()) for v in points])
        dots.CreateWidthsAttr([.0014]*368)
        dots.CreateDisplayColorAttr([(1., .15, .05)]*368)
        if not show_taxels: dots.CreateVisibilityAttr("invisible")
        stage.Export(str(path))

    def _target_snapshot_states(self,stage):
        return [(stage.GetPrimAtPath(self.target_prim_path),self.object.data.root_state_w[0])]

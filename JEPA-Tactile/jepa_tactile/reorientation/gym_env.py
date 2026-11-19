"""Fixed-wrist reorientation on Isaac Gym with normal-only force observations.

GPU PhysX with CPU contact reporting is deliberate: the custom GPU pairwise
tensor combines normal and friction forces, whereas the trained actor consumes
Isaac Lab force_matrix_w (normal forces only). Contact reports expose lambda
and normals separately. Their units/sign are tested with a known resting mass.
"""
import json
from pathlib import Path
from isaacgym import gymapi, gymtorch
from numba import njit
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
FINGERS = ('index', 'middle', 'ring', 'thumb')
LINKS = [f'{finger}_link_{joint}' for finger in FINGERS for joint in range(4)]


def wxyz(state):
    result = state.clone()
    result[..., 3:7] = state[..., [6, 3, 4, 5]]
    return result


def xyzw(state):
    result = state.clone()
    result[..., 3:7] = state[..., [4, 5, 6, 3]]
    return result


@njit
def _sum_link_forces(contacts, channels, object_id, result):
    # Normal-only force in N. Keep report order and float32 addition for
    # repeated contacts on the same link, excluding friction impulses.
    for contact in contacts:
        a,b = contact.body0,contact.body1
        if a == object_id:
            body,sign = b,np.float32(1.)
        elif b == object_id:
            body,sign = a,np.float32(-1.)
        else:
            continue
        if body < 0 or body >= len(channels):
            continue
        channel = channels[body]
        if channel < 0:
            continue
        magnitude = sign * contact['lambda']
        result[channel,0] += magnitude * contact.normal.x
        result[channel,1] += magnitude * contact.normal.y
        result[channel,2] += magnitude * contact.normal.z


class GymReorientationEnv:
    def __init__(self, num_envs, config, asset=None, *, batch_substeps=False):
        self.cfg = dict(config)
        self.n = num_envs
        self.device = torch.device('cpu')
        self.gym = gymapi.acquire_gym()
        params = gymapi.SimParams()
        # PhysX integrates at dt/substeps. Contact collection reads the last
        # substep, exactly where a control tick samples the normal forces.
        decimation = self.cfg['decimation']
        params.substeps = decimation if batch_substeps else 1
        params.dt = self.cfg['physics_dt'] * params.substeps
        self.sim_calls_per_tick = decimation // params.substeps
        params.up_axis = gymapi.UP_AXIS_Z
        params.gravity = gymapi.Vec3(0, 0, -9.81)
        params.use_gpu_pipeline = False
        params.physx.use_gpu = True
        params.physx.solver_type = 1
        params.physx.num_position_iterations = 8
        params.physx.num_velocity_iterations = 0
        params.physx.bounce_threshold_velocity = .2
        params.physx.contact_collection = gymapi.ContactCollection.CC_LAST_SUBSTEP
        self.sim = self.gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
        if self.sim is None:
            raise RuntimeError('Unable to create native Isaac Gym PhysX scene')
        asset = Path(asset or ROOT/'assets/generated/gym-reorientation/allegro.urdf')
        if not asset.is_file():
            raise FileNotFoundError('Run scripts/prepare_gym_reorientation_asset.py: ' + str(asset))
        self.asset_manifest = json.loads(asset.with_name('manifest.json').read_text())
        options = gymapi.AssetOptions()
        options.fix_base_link = True
        options.thickness = 0.
        options.collapse_fixed_joints = False
        options.disable_gravity = True
        options.angular_damping = .01
        options.linear_damping = 0.
        if hasattr(options,'enable_gyroscopic_forces'):
            options.enable_gyroscopic_forces = False
        options.max_linear_velocity = 1000.
        options.max_angular_velocity = 64.
        options.default_dof_drive_mode = gymapi.DOF_MODE_POS
        # Preserve the positive mass/COM/inertia authored in the task USD.
        options.override_inertia = False
        hand_asset = self.gym.load_asset(self.sim, str(asset.parent), asset.name, options)
        if hand_asset is None:
            raise RuntimeError('Unable to import the prepared Allegro articulation')
        self.joint_names = self.gym.get_asset_dof_names(hand_asset)
        self.names = [f'{finger}_joint_{joint}' for finger in FINGERS for joint in range(4)]
        if len(self.joint_names) != 16:
            raise ValueError(('Expected exactly 16 DOFs', self.joint_names))
        self.ids = torch.tensor([self.joint_names.index(name) for name in self.names], dtype=torch.long)
        properties = self.gym.get_asset_dof_properties(hand_asset)
        properties['driveMode'].fill(gymapi.DOF_MODE_POS)
        properties['stiffness'].fill(3.)
        properties['damping'].fill(.1)
        properties['effort'].fill(.5)
        if 'friction' in properties.dtype.names:
            properties['friction'].fill(.01)
        self.bounds = torch.tensor(np.stack((properties['lower'][self.ids], properties['upper'][self.ids]), axis=1).copy())
        hand_shapes = self.gym.get_asset_rigid_shape_properties(hand_asset)
        self.hand_collision_contract = dict(native_asset_filters=[int(p.filter) for p in hand_shapes],
            native_contact_offsets=[float(p.contact_offset) for p in hand_shapes],
            native_rest_offsets=[float(p.rest_offset) for p in hand_shapes],
            applied_contact_offset=.002,applied_rest_offset=0.,actor_filter=-1,
            provenance='USD authored hand collider contactOffset=0.002 and restOffset=0; preserve asset-loader filters as in Jai native Allegro tasks')
        for shape in hand_shapes:
            shape.contact_offset = .002
            shape.rest_offset = 0.
            shape.friction = self.cfg['friction']
            shape.restitution = 0.
        self.gym.set_asset_rigid_shape_properties(hand_asset, hand_shapes)
        box_options = gymapi.AssetOptions()
        box_options.angular_damping = .05
        box_options.linear_damping = 0.
        box_options.density = self.cfg.get('object_mass', np.prod(self.cfg['size'])*self.cfg['density']) / np.prod(self.cfg['size'])
        if hasattr(box_options, 'enable_gyroscopic_forces'):
            box_options.enable_gyroscopic_forces = True
        box = self.gym.create_box(self.sim, *self.cfg['size'], box_options)
        box_shapes = self.gym.get_asset_rigid_shape_properties(box)
        for shape in box_shapes:
            shape.friction = self.cfg['friction']
            shape.restitution = 0.
            shape.contact_offset = .001
            shape.rest_offset = 0.
        self.gym.set_asset_rigid_shape_properties(box, box_shapes)
        self.envs = []
        origins = []
        self.contact_ids = []
        self.object_ids = []
        self.hand_handles = []
        self.object_handles = []
        quaternion = np.array([.257551, .283045, .683330, -.621782])
        quaternion /= np.linalg.norm(quaternion)
        self.hand_quaternion = quaternion.tolist()
        for i in range(num_envs):
            env = self.gym.create_env(self.sim, gymapi.Vec3(-.375,-.375,0), gymapi.Vec3(.375,.375,.75), max(1,int(np.sqrt(num_envs))))
            pose = gymapi.Transform()
            pose.p = gymapi.Vec3(0, 0, .5)
            pose.r = gymapi.Quat(*quaternion[[1,2,3,0]].tolist())
            hand = self.gym.create_actor(env, hand_asset, pose, 'hand', i, -1)
            self.gym.set_actor_dof_properties(env, hand, properties)
            pose = gymapi.Transform(); pose.p = gymapi.Vec3(0, -.17, .56)
            obj = self.gym.create_actor(env, box, pose, 'object', i, 0)
            p = self.gym.get_env_origin(env)
            origins.append([p.x,p.y,p.z])
            self.contact_ids.append([self.gym.find_actor_rigid_body_index(env,hand,name,gymapi.DOMAIN_ENV) for name in LINKS])
            object_name = self.gym.get_actor_rigid_body_names(env,obj)[0]
            self.object_ids.append(self.gym.find_actor_rigid_body_index(env,obj,object_name,gymapi.DOMAIN_ENV))
            if min(self.contact_ids[-1]) < 0:
                raise ValueError('Imported hand is missing a tactile contact link')
            self.envs.append(env); self.hand_handles.append(hand); self.object_handles.append(obj)
        self.origins = torch.tensor(origins, dtype=torch.float32)
        self.contact_channels = np.full((num_envs,max(max(row) for row in self.contact_ids)+1),-1,dtype=np.int32)
        self.contact_channels[np.arange(num_envs)[:,None],self.contact_ids] = np.arange(16)
        self.gym.prepare_sim(self.sim)
        self.roots = gymtorch.wrap_tensor(self.gym.acquire_actor_root_state_tensor(self.sim)).view(num_envs,2,13)
        self.dofs = gymtorch.wrap_tensor(self.gym.acquire_dof_state_tensor(self.sim)).view(num_envs,16,2)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        self.default_roots = self.roots.clone()
        # Gym CPU root tensors use environment-local positions, unlike Lab's
        # root_state_w. get_env_origin is for placement/display, not these resets.
        root_spread = float((self.default_roots[:,0]-self.default_roots[:1,0]).abs().max())
        if root_spread > 2e-5:
            raise RuntimeError(('Unexpected native root tensor coordinate convention',root_spread))
        self.coordinate_contract = dict(root_tensor_frame='environment-local',
                                        identical_initial_hand_root_max_difference=root_spread)
        self.default_q = torch.zeros(num_envs,16)
        self.default_q[:,self.joint_names.index('thumb_joint_0')] = .28
        self.base = self.default_q[:,self.ids].clone()
        self.targets = self.base.clone()
        self.native_targets = self.default_q.clone()
        self.hand_indices = torch.arange(num_envs,dtype=torch.int32)*2
        self.history = torch.zeros(num_envs,self.cfg['history'],16,3)
        self.synergies = torch.zeros(16,4)
        self.synergies[[1,2,3,5,6,7,9,10,11],0] = torch.tensor([1.,.6,.3]*3)
        self.synergies[[13,14,15],0] = torch.tensor([.3,.6,.4])
        self.synergies[[1,2,3,9,10,11],1] = torch.tensor([1.,.6,.3,-1.,-.6,-.3])
        self.synergies[[12,13,14,15],2] = torch.tensor([1.,.2,-.4,-.2])
        self.synergies[[0,4,8,12],3] = torch.tensor([1.,1.,1.,-.5])
        self.last_force = torch.zeros(num_envs,16,3)
        self.initial_position = self.roots[:,1,:3].clone()
        self.restore_audit = {}

    def _set_targets(self):
        self.native_targets[:,self.ids] = self.targets
        self.gym.set_dof_position_target_tensor(self.sim,gymtorch.unwrap_tensor(self.native_targets.contiguous()))

    def _normal_forces(self):
        result = np.zeros((self.n,16,3),dtype=np.float32)
        for i, env in enumerate(self.envs):
            contacts = self.gym.get_env_rigid_contacts(env)
            _sum_link_forces(contacts,self.contact_channels[i],self.object_ids[i],result[i])
        return torch.from_numpy(result)

    def command(self, q, *, record_tactile=True, return_history=True):
        q = torch.as_tensor(q,dtype=torch.float32,device='cpu')
        if q.shape != (self.n,16) or not torch.isfinite(q).all():
            raise ValueError('Expected finite [N,16] joint targets')
        self.targets = q.clamp(min=self.bounds[:,0],max=self.bounds[:,1]).contiguous()
        self._set_targets()
        for _ in range(self.sim_calls_per_tick):
            self.gym.simulate(self.sim)
            self.gym.fetch_results(self.sim,True)
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_dof_state_tensor(self.sim)
        if record_tactile:
            self.last_force = self._normal_forces()
            self.history = torch.cat((self.history[:,1:],self.last_force[:,None]),dim=1)
            if return_history:
                return self.observe()
        return None

    def step(self, action, *, record_tactile=True):
        action = torch.as_tensor(action,dtype=torch.float32,device='cpu')
        if action.shape != (self.n,4) or not torch.isfinite(action).all():
            raise ValueError('Expected finite [N,4] synergy actions')
        return self.command(self.base+self.cfg['action_scale']*(action.clamp(-1,1)@self.synergies.T),
                            record_tactile=record_tactile)

    def observe(self):
        return self.history.clone()

    def reset_open(self):
        """Reset the free object and open hand before native grasp search."""
        self.roots.copy_(self.default_roots)
        self.dofs[:,:,0] = self.default_q
        self.dofs[:,:,1].zero_()
        self.base = self.default_q[:,self.ids].clone()
        self.targets = self.base.clone()
        self.gym.set_actor_root_state_tensor(self.sim,gymtorch.unwrap_tensor(self.roots.view(-1,13)))
        self.gym.set_dof_state_tensor_indexed(self.sim,gymtorch.unwrap_tensor(self.dofs.view(-1,2)),
                                            gymtorch.unwrap_tensor(self.hand_indices),self.n)
        self._set_targets()
        self.history.zero_(); self.last_force.zero_()
        self.initial_position = self.roots[:,1,:3].clone()

    def snapshot(self):
        state = wxyz(self.roots[:,1])
        return dict(joint_pos=self.dofs[:,self.ids,0].clone(),joint_vel=self.dofs[:,self.ids,1].clone(),
                    object_state=state,targets=self.targets.clone(),base=self.base.clone(),history=self.history.clone())

    def restore(self, bank, indices=None, warmup=10, *, record_tactile=True):
        ix = torch.arange(self.n) if indices is None else torch.as_tensor(indices,dtype=torch.long)
        if len(ix) != self.n:
            raise ValueError('One snapshot index is required per environment')
        self.roots.copy_(self.default_roots)
        self.roots[:,1] = xyzw(bank['object_state'][ix].cpu())
        self.dofs[:,self.ids,0] = bank['joint_pos'][ix].cpu()
        self.dofs[:,self.ids,1] = bank['joint_vel'][ix].cpu()
        self.targets = bank['targets'][ix].cpu().clone()
        self.base = bank['base'][ix].cpu().clone()
        self.gym.set_actor_root_state_tensor(self.sim,gymtorch.unwrap_tensor(self.roots.view(-1,13)))
        self.gym.set_dof_state_tensor_indexed(self.sim,gymtorch.unwrap_tensor(self.dofs.view(-1,2)),
                                            gymtorch.unwrap_tensor(self.hand_indices),self.n)
        self._set_targets()
        restored = self.snapshot()
        self.restore_audit = {key:float((restored[key]-bank[key][ix].cpu()).abs().max()) for key in ('joint_pos','joint_vel','object_state')}
        if max(self.restore_audit.values()) > 2e-5:
            raise AssertionError(('Snapshot state transfer mismatch',self.restore_audit))
        self.history.zero_(); self.last_force.zero_()
        for _ in range(warmup):
            self.step(torch.zeros(self.n,4),record_tactile=record_tactile)
        self.initial_position = self.roots[:,1,:3].clone()

    def object_state(self):
        state = wxyz(self.roots[:,1])
        if not torch.isfinite(state).all() or not torch.isfinite(self.history).all():
            raise RuntimeError('Nonfinite native simulator state or tactile forces')
        return state

    def score_state(self):
        state = self.object_state()
        force = self.last_force.reshape(self.n,4,4,3).sum(2)
        contacts = (force.norm(dim=-1)>.05).sum(1)
        retained = (self.roots[:,1,:3]-self.initial_position).norm(dim=-1) < self.cfg['drop_distance']
        return dict(state=state,contacts=contacts,retained=retained,contact_retained=retained&(contacts>=2),force=force)

    def close(self):
        if self.sim is not None:
            self.gym.destroy_sim(self.sim)
            self.sim = None

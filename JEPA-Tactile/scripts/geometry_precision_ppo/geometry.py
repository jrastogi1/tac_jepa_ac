"""Object-only variants in the stock Allegro scene."""
import os


def authored_side():
    return .06 if os.environ.get('ALLEGRO_MEASURED_SCALE') == '1' else .05

VARIANTS = {
    'stock': None,
    'target-volume-cube': ((.045*.035*.055)**(1/3),)*3,
    'aspect-mild': (.048,.042,.053),
    'aspect-intermediate': (.0465,.0385,.054),
    'target': (.045,.035,.055),
}


def configure(cfg, name):
    size = VARIANTS[name]
    if size is None:
        return
    stock = cfg.object_cfg.spawn
    # Preserve the stock asset and collision material for the object-only transfer.
    # DexCube has a 50 mm authored cube before the stock 1.2 scale.
    # New workstreams use the measured 60 mm unscaled collider. Preserve the
    # historical convention for previous experiment entry points.
    authored_size = authored_side()
    cfg.object_cfg.spawn = stock.replace(scale=tuple(d/authored_size for d in size))
    cfg.goal_object_cfg.markers['goal'] = cfg.goal_object_cfg.markers['goal'].replace(
        scale=cfg.object_cfg.spawn.scale)


def properties(env):
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics
    prim = env.sim.stage.GetPrimAtPath('/World/envs/env_0/object')
    cache = UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.guide])
    colliders = []
    for child in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
        if not child.HasAPI(UsdPhysics.CollisionAPI):
            continue
        local = cache.ComputeUntransformedBound(child).ComputeAlignedBox().GetSize()
        matrix = UsdGeom.XformCache().GetLocalToWorldTransform(child)
        scale = np.linalg.norm(np.array(matrix)[:3,:3],axis=1)
        colliders.append(dict(prim=str(child.GetPath()), dimensions_m=(np.asarray(local)*scale).tolist(),
                             api_types=list(child.GetAppliedSchemas())))
    view = env.object.root_physx_view
    def first(name):
        method = getattr(view,name,None)
        return method()[0].tolist() if method is not None else None
    return dict(authored_scale=list(env.cfg.object_cfg.spawn.scale),collision=colliders,
                mass_kg=first('get_masses'),inertia=first('get_inertias'),center_of_mass=first('get_coms'),
                material_properties=first('get_material_properties'),contact_offsets=first('get_contact_offsets'),
                rest_offsets=first('get_rest_offsets'))

# The held-out labels are absent from the multi-geometry spawner.
VARIANTS.update({
    **{f'scale{mm}': (mm/1000,)*3 for mm in (62,57,52,48)},
    'small-cube': (.050,.050,.050),
    'large-cube': (.063,.063,.063),
    'near-target': (.047,.036,.054),
    'wide': (.055,.038,.049),
    'long': (.043,.041,.061),
    'short': (.050,.047,.043),
    'heldout-interpolation': (.049,.040,.053),
    'heldout-extrapolation': (.043,.034,.057),
})
TRAIN_GEOMETRIES = ('stock','target-volume-cube','target','near-target',
                    'small-cube','large-cube','wide','long','short')
HELDOUT_GEOMETRIES = ('heldout-interpolation','heldout-extrapolation')


def training_mixture(cfg):
    from isaaclab import sim
    stock = cfg.object_cfg.spawn
    # Eight repeating slots give the stated 25/25/50 family weights.
    names = ('stock','target-volume-cube','target','near-target','small-cube','large-cube','wide','long')
    if os.environ.get('ALLEGRO_GOAL_CONTROL_MIXTURE') == '1':
        names = ('stock','scale62','scale57','scale52','scale48','target-volume-cube','aspect-mild','target')
    configs = [stock.replace(scale=tuple(d/authored_side() for d in VARIANTS[name])) if VARIANTS[name] is not None
               else stock.copy() for name in names]
    cfg.object_cfg.spawn = sim.MultiAssetSpawnerCfg(assets_cfg=configs,random_choice=False)
    cfg.scene.replicate_physics = False
    cfg.scene.clone_in_fabric = False


def lane_dimensions(env):
    import torch
    stage = env.sim.stage
    dimensions = []
    for i in range(env.num_envs):
        prim = stage.GetPrimAtPath(f'/World/envs/env_{i}/object')
        values = prim.GetAttribute('xformOp:scale').Get()
        if values is None:
            raise ValueError(f'Missing authored object size in lane {i}')
        dimensions.append([float(x)*authored_side() for x in values])
    return torch.tensor(dimensions,device=env.device)


def build_env(cfg,agent,geometry,condition,successive_fraction=.5, *, mixed_horizon=False):
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from environment import PrecisionEnv
    if geometry == 'mixture':
        training_mixture(cfg)
    else:
        configure(cfg,geometry)
    class GeometryEnv(PrecisionEnv):
        def __init__(self,cfg):
            super().__init__(cfg)
            if mixed_horizon:
                import torch
                self.lane_episode_lengths = torch.full((self.num_envs,), self.max_episode_length,
                                                        dtype=torch.long, device=self.device)
            if condition:
                self.geometry_dims = lane_dimensions(self)

        def _get_observations(self):
            import torch
            result = super()._get_observations()
            if condition:
                result['policy'] = torch.cat((result['policy'],self.geometry_dims/.06),dim=-1)
            return result

        def _reset_idx(self,ids):
            super()._reset_idx(ids)
            if mixed_horizon:
                import torch
                lanes = self.hand._ALL_INDICES if ids is None else ids
                short = torch.rand(len(lanes), device=self.device)<.5
                self.lane_episode_lengths[lanes] = torch.where(short, 300, 600)
            if successive_fraction != .5:
                import torch
                lanes = self.hand._ALL_INDICES if ids is None else ids
                self.fixed[lanes] = torch.rand(len(lanes),device=self.device) >= successive_fraction
                self._sample(lanes)

    if condition:
        cfg.observation_space += 3
    return RslRlVecEnvWrapper(GeometryEnv(cfg),clip_actions=agent.clip_actions)


def expand_model(source,new):
    """Expand both MLP inputs and empirical normalizers while preserving old outputs."""
    import torch
    out = {}
    for name,old in source.items():
        ref = new[name]
        if old.shape == ref.shape:
            out[name] = old
        elif name in ('actor.0.weight','critic.0.weight'):
            out[name] = torch.nn.functional.pad(old,(0,3))
        elif 'obs_normalizer.' in name and ref.shape[-1]==old.shape[-1]+3:
            value = ref.clone()
            value[..., :old.shape[-1]] = old
            out[name] = value
        else:
            raise ValueError(f'Unexpected expanded parameter {name}: {old.shape} to {ref.shape}')
    return out

"""Link-normal contact observations for the exact precision simulator scene."""
import hashlib
import json
from pathlib import Path

FINGERS = ('index','middle','ring','thumb')
LINKS = tuple(f'{finger}_link_{i}' for finger in FINGERS for i in range(4))


def enable(cfg):
    cfg.object_cfg.spawn.activate_contact_sensors = True


def enable_contact_processing():
    import carb
    carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)


def attach(env):
    """Bind directly to the same rigid prim that the stock asset resolved."""
    from isaacsim.core.simulation_manager import SimulationManager
    from isaaclab.sim import get_all_matching_child_prims
    from pxr import UsdPhysics

    template = "/World/envs/env_0/object"
    bodies = get_all_matching_child_prims(
        template, predicate=lambda prim: prim.HasAPI(UsdPhysics.RigidBodyAPI),
        traverse_instance_prims=False,
    )
    if len(bodies) != 1:
        raise ValueError(f"Expected one rigid object body, found {len(bodies)}")
    collider = "/World/envs/env_*/object" + bodies[0].GetPath().pathString[len(template):]
    if not set(LINKS).issubset(env.hand.body_names):
        raise ValueError(f"Contact filter links are absent from {env.hand.body_names}")
    # Keep the same single-body glob used by RigidObject. ContactSensor wraps a
    # single leaf in parentheses, which failed on this stock/fabric scene.
    physics = SimulationManager.get_physics_sim_view()
    view = physics.create_rigid_contact_view(
        collider, filter_patterns=[f"/World/envs/env_*/Robot/{link}" for link in LINKS],
        max_contact_data_count=128*env.num_envs,
    )
    if view.filter_count != len(LINKS):
        raise RuntimeError(f"Could not resolve the filtered stock contact view: {collider}")
    return view, env.physics_dt, env.num_envs


def read(sensor):
    import torch
    view, dt, count = sensor
    f = view.get_contact_force_matrix(dt=dt)
    if f.shape != (count,16,3):
        raise ValueError(f"Expected 16 link-normal forces, got {tuple(f.shape)}")
    return torch.nan_to_num(f,nan=0.,posinf=0.,neginf=0.)


def current_stock_teacher(path, geometry):
    if geometry != 'stock':
        raise ValueError('The current privileged checkpoint is authorized for the stock cube')
    source = Path('runs/precision-ppo-followup-20261126/continuation/training/complete.json')
    record = json.loads(source.read_text())
    if record['completed'] != 25000 or Path(record['checkpoint']).resolve() != Path(path).resolve():
        raise ValueError('Expected the published 25,000-update stock-cube teacher')


def qualified_teacher(path, checkpoint, geometry):
    """Require task-matched observed per-angle qualification for demos."""
    report_path = Path(path)
    report = json.loads(report_path.read_text())
    entries = [json.loads(Path(p).read_text()) for p in report['artifact_paths']]
    if not entries or any(Path(e['checkpoint']).resolve()!=Path(checkpoint).resolve()
                          or e['geometry']!=geometry for e in entries):
        raise ValueError('Qualification does not match the teacher and geometry')
    horizon = report.get('by_horizon',{}).get('600',{})
    if report['criterion']!='10cm+stock' or report['bank']!='locked' or not horizon.get('all_observed_angles_at_95'):
        raise ValueError('Teacher requires locked 600-tick project-condition qualification on all 72 angles')


def split(reset_id):
    value = int(hashlib.sha256(reset_id.encode()).hexdigest()[:8],16)%100
    return 'train' if value<80 else 'validation' if value<90 else 'test'

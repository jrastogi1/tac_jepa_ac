"""Determine Gym contact-report units/sign using a resting box of known weight."""
from pathlib import Path
import json
from isaacgym import gymapi
import numpy as np

gym = gymapi.acquire_gym()
params = gymapi.SimParams()
params.dt = 1. / 120
params.substeps = 1
params.up_axis = gymapi.UP_AXIS_Z
params.gravity = gymapi.Vec3(0, 0, -9.81)
params.use_gpu_pipeline = False
params.physx.use_gpu = True
params.physx.contact_collection = gymapi.ContactCollection.CC_LAST_SUBSTEP
sim = gym.create_sim(0, -1, gymapi.SIM_PHYSX, params)
if sim is None:
    raise RuntimeError('No native GPU PhysX scene')
try:
    fixed = gymapi.AssetOptions(); fixed.fix_base_link = True
    ground = gym.create_box(sim, 1, 1, .1, fixed)
    box = gym.create_box(sim, .05, .05, .05, gymapi.AssetOptions())
    env = gym.create_env(sim, gymapi.Vec3(-1,-1,0), gymapi.Vec3(1,1,1), 1)
    pose = gymapi.Transform();pose.p.z = -.05
    floor = gym.create_actor(env, ground, pose, 'floor', 0, 0)
    pose.p.z = .2
    obj = gym.create_actor(env, box, pose, 'box', 0, 0)
    mass = gym.get_actor_rigid_body_properties(env, obj)[0].mass
    gym.prepare_sim(sim)
    for _ in range(240):
        gym.simulate(sim);gym.fetch_results(sim, True)
    contacts = gym.get_env_rigid_contacts(env)
    object_id = gym.find_actor_rigid_body_index(env, obj, gym.get_actor_rigid_body_names(env,obj)[0], gymapi.DOMAIN_ENV)
    force = np.zeros(3)
    for contact in contacts:
        normal = np.array([contact['normal'][key] for key in ('x','y','z')])
        if int(contact['body0']) == object_id:
            force += normal * float(contact['lambda'])
        elif int(contact['body1']) == object_id:
            force -= normal * float(contact['lambda'])
    expected = mass * 9.81
    candidates = [(scale,sign,abs(sign*force[2]*scale-expected)) for scale in (1.,1./params.dt) for sign in (1.,-1.)]
    scale, sign, error = min(candidates,key=lambda x:x[2])
    if error / expected > .02:
        raise AssertionError(('Normal contact calibration failed',force,expected,candidates))
    report = dict(passed=True, dt=params.dt, mass=mass, expected_weight=expected,
                  contact_dtype=str(contacts.dtype), contacts=len(contacts),
                  normal_times_lambda=force.tolist(), lambda_to_newtons=scale,
                  normal_body0_sign=sign, relative_force_error=error/expected,
                  pipeline='CPU tensor/contact reporting; GPU PhysX')
    output=Path(__file__).resolve().parents[1]/'logs/gym-normal-contact-contract.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
finally:
    gym.destroy_sim(sim)

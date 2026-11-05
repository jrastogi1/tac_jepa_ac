"""Check shelf/floor geometry, environment touch, and the reference interfaces."""
import json
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':False,'limit_cpu_threads':4},
    experience=str(root/'configs/physics-headless.kit'))
try:
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    from pxr import Usd,UsdGeom
    from jepa_tactile.grasp_transport_env import GraspTransportEnv
    from jepa_tactile.manipulation import GraspTransportConfig,ArmKinematics
    env=GraspTransportEnv(GraspTransportConfig.load(root/'configs/grasp-transport.json'))
    obs,_=env.reset(seed=42)
    assert obs['proprioception'].shape==(69,)
    base=env.robot.data.body_pos_w[0,env.robot.body_names.index('base_link')].cpu().numpy()
    assert np.allclose(base,[0,0,0],atol=1e-6)
    bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(
        env.stage.GetPrimAtPath('/World/Table')).ComputeAlignedRange()
    low,high=np.array(bounds.GetMin()),np.array(bounds.GetMax())
    assert np.allclose(low,[.375,-.4,0],atol=1e-6)
    assert np.allclose(high,[.825,.4,.65],atol=1e-6)
    assert env.goal[2]<low[2]+env.cfg.table_height
    times=[]
    original=env._physics_step
    def tick():
        n=env.tactile_samples;original()
        if n!=env.tactile_samples: times.append(env.sample_time)
    env._physics_step=tick
    for _ in range(5): env.step(env.hold_action())
    probe_sensor=next(iter(env.support_sensors.values()))
    queries=torch.zeros(1,probe_sensor.num_tactile_points,3,device=env.device)
    print('SHELF_SDF_CENTER',probe_sensor._contact_object_sdf_view.get_sdf_and_gradients(queries)[0,0].tolist(),
        'POSE',probe_sensor._contact_object_body_view.get_transforms().tolist(),flush=True)
    assert len(times)==50 and np.allclose(np.diff(times),.01)
    assert env.ready and not np.isnan(obs['proprioception']).any()
    env.export_snapshot(root/'assets/generated/dextouch-matched-scene.usd')
    # Instrumented fingertips approach the shelf top under joint PD control.
    # Initial fingertips are clear; the target lowers them into real contact.
    kin=ArmKinematics(env.robot_metadata)
    start=np.eye(4);start[:3,:3]=Rotation.from_euler('y',2.1).as_matrix();start[:3,3]=[.45,0,.80]
    end=start.copy();end[2,3]=.72
    env.reset(seed=4)
    q0=env.robot.data.joint_pos[0,env.q_indices[:6]].cpu().numpy()
    qs=kin.solve(start,q0,env.cfg.robot_base_height)
    qe=kin.solve(end,qs,env.cfg.robot_base_height)
    env.targets[0,env.q_indices[:6]]=torch.tensor(qs,device=env.device,dtype=torch.float32)
    env.robot.write_joint_state_to_sim(env.targets,torch.zeros_like(env.targets))
    env.robot.set_joint_position_target(env.targets);env.sim.forward()
    for _ in range(24): env._physics_step()
    env.targets[0,env.q_indices[:6]]=torch.tensor(qe,device=env.device,dtype=torch.float32)
    env.robot.set_joint_position_target(env.targets)
    shelf_peak=0.;object_peak=0.;binary_peak=0.
    for i in range(240):
        env._physics_step()
        shelf_peak=max(shelf_peak,max(float(s.data.tactile_normal_force.abs().max()) for s in env.support_sensors.values()))
        object_peak=max(object_peak,max(float(s.data.tactile_normal_force.abs().max()) for s in env.sensors.values()))
        binary=env.binary_contacts()
        assert binary.shape==(16,) and ((binary==0)|(binary==1)).all()
        binary_peak=max(binary_peak,float(binary.max()))
        if i in (0,120,239):
            all_points=torch.cat([s.data.tactile_points_pos_w for s in env.sensors.values()],dim=1)
            q=torch.abs(all_points-torch.tensor([.6,0,.325],device=env.device))-torch.tensor([.225,.4,.325],device=env.device)
            sdf=torch.linalg.vector_norm(q.clamp(min=0),dim=-1)+q.max(dim=-1).values.clamp(max=0)
            norms=torch.linalg.vector_norm(env.hand_contacts.data.net_forces_w[0],dim=-1)
            print('TOUCH_DIAGNOSTIC',i,'analytic_min',float(sdf.min()),'palm',env.robot.data.body_pos_w[0,env.palm_index].tolist(),
                'contact_bodies',[(n,float(v))for n,v in zip(env.hand_contacts.body_names,norms)if v>.01],flush=True)
    print('SHELF_TOUCH',shelf_peak,object_peak,binary_peak,flush=True)
    assert shelf_peak>1e-4 and binary_peak==1, 'Shelf touch absent from tactile/baseline observations'
    assert object_peak<1e-4, 'Shelf test unexpectedly contacted the target object'
    # Re-encode the same state through the 90-value baseline interface.
    env.cfg.observation_mode='dextouch'
    baseline=env._observation()
    assert sum(v.size for v in baseline.values())==90
    assert set(baseline)=={'proprioception','tactile_contact','task'}
    baseline,_=env.reset(seed=42)
    assert not baseline['tactile_contact'].any()
    report={'status':'passed','base_world':base.tolist(),'shelf_bounds':[low.tolist(),high.tolist()],
            'goal_world':env.goal.tolist(),'physics_hz':1/env.cfg.physics_dt,'action_hz':1/env.cfg.control_dt,
            'tactile_hz':100,'samples_in_half_second':len(times[:50]),
            'shelf_tactile_peak':shelf_peak,'target_tactile_peak_in_wall_test':object_peak,
            'binary_shelf_contact':bool(binary_peak),'baseline_state_dimension':90,
            'dimensions_and_initial_pose':'inferred from public figures/video; not author measurements'}
    (root/'logs/dextouch-reference-validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
except BaseException:
    import traceback;traceback.print_exc()
    import os;sys.stdout.flush();sys.stderr.flush();os._exit(1)
finally:
    if 'env' in locals():env.close()
    app.set_setting('/app/fastShutdown',True);app.close(wait_for_replicator=False)

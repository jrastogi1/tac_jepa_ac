"""Scripted finger stroke on the passive valve; zero direct spindle torques."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':False,'limit_cpu_threads':4},
    experience=str(root/'configs/physics-headless.kit'))
try:
    import numpy as np,torch
    from scipy.spatial.transform import Rotation
    from isaaclab.utils.math import quat_apply_inverse
    from jepa_tactile.valve import ValveConfig
    from jepa_tactile.valve_env import ValveEnv
    from jepa_tactile.manipulation import ArmKinematics
    env=ValveEnv(ValveConfig.load(root/'configs/valve-xela.json'));env.reset(seed=0)
    # Deterministic zero-yaw fixture; only the robot subsequently moves the valve.
    zero=torch.zeros_like(env.valve.data.joint_pos)
    env.valve.write_joint_state_to_sim(zero,zero);env.valve.set_joint_position_target(zero)
    env.sim.forward();env.valve.update(0.);env.object.update(0.);env._reset_task()
    # Query the cooked PhysX SDF: gaps between cross lobes must remain empty.
    sensor=next(iter(env.sensors.values()))
    points=torch.zeros((1,sensor.num_tactile_points,3),device=env.device)
    points[0,:3]=torch.tensor([[.05,.05,0.],[.05,0.,0.],[0.,0.,.04]],device=env.device)
    distance=sensor._contact_object_sdf_view.get_sdf_and_gradients(points)[0,:3,-1]
    assert distance[0]>.01 and distance[1]<0 and distance[2]>.01,distance
    print('CROSS_SDF_GAP_PASS',distance.tolist(),flush=True)
    palm=env.robot.data.body_state_w[0,env.palm_index]
    local_tip=quat_apply_inverse(palm[3:7],env._tips_world()[1]-palm[:3]).cpu().numpy()
    center=env.center();kin=ArmKinematics(env.robot_metadata)
    rotation=Rotation.from_euler('y',np.pi/2).as_matrix()
    q0=env.robot.data.joint_pos[0,env.q_indices[:6]].cpu().numpy()
    def arm_target(theta,z,qseed):
        r=Rotation.from_euler('z',theta).as_matrix()@rotation
        tip=center+np.array([.052*np.cos(theta),.052*np.sin(theta),z])
        pose=np.eye(4);pose[:3,:3]=r;pose[:3,3]=tip-r@local_tip
        return kin.solve(pose,qseed,env.cfg.robot_base_height)
    q=arm_target(0.,.055,q0)
    env.targets[0,env.q_indices[:6]]=torch.tensor(q,device=env.device,dtype=torch.float32)
    env.robot.write_joint_state_to_sim(env.targets,torch.zeros_like(env.targets))
    env.robot.set_joint_position_target(env.targets);env.sim.forward()
    trajectory=[];forces=[];peak=0.;mechanical=0.;binary=0.
    def ticks(count):
        global peak,mechanical,binary
        for _ in range(count):
            env._physics_step();env.evaluator.update(env.angle())
            peak=max(peak,max(float(s.data.tactile_normal_force.abs().max())for s in env.sensors.values()))
            mechanical=max(mechanical,float(env.object_contacts.data.force_matrix_w.abs().max()))
            binary=max(binary,float(env.binary_contacts().max()))
            trajectory.append([env.angle(),env.evaluator.clockwise]);forces.append(env.force[0].cpu().numpy().copy())
    ticks(24)
    for theta,z in [(0.,.008)]+[(t,.008)for t in np.linspace(0.,-np.pi/3,13)[1:]]:
        q=arm_target(theta,z,q)
        env.targets[0,env.q_indices[:6]]=torch.tensor(q,device=env.device,dtype=torch.float32)
        env.robot.set_joint_position_target(env.targets);ticks(30)
    maximum=float(np.array(trajectory)[:,1].max())
    print('VALVE_TOUCH',peak,mechanical,binary,'clockwise',maximum,flush=True)
    env.export_snapshot(root/'assets/generated/valve-contact-scene.usd')
    np.savez_compressed(root/'logs/valve-robot-contact.npz',joint_and_clockwise_angle_rad=trajectory,
        force_xyz=forces,physics_dt=env.cfg.physics_dt,spindle_effort_targets=env.valve.data.joint_effort_target.cpu().numpy())
    assert peak>1e-4 and mechanical>.01 and binary==1,'Missing handle tactile/mechanical contact'
    assert maximum>.02,'Scripted finger contact did not rotate the valve clockwise'
    assert not env.valve.data.joint_effort_target.any(),'Spindle torque leaked into contact test'
    assert np.isfinite(forces).all() and torch.isfinite(env.valve.data.joint_pos).all()
    report={'status':'passed','handle_tactile_peak':peak,'handle_contact_force_peak_N':mechanical,
        'binary_contact':True,'maximum_clockwise_angle_rad':maximum,'direct_spindle_torques':False,
        'cooked_sdf_preserves_spoke_gaps':True,
        'scope':'Robot joint-PD contact stroke; not a trained 135-degree opening policy'}
    (root/'logs/valve-touch-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
except BaseException:
    import traceback,os;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
finally:
    if 'env'in locals():env.close()
    app.set_setting('/app/fastShutdown',True);app.close(wait_for_replicator=False)

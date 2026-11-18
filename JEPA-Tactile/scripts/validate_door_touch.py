"""Physical robot-finger contact with the articulated lever, without door torques."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':False,'limit_cpu_threads':4},
    experience=str(root/'configs/physics-headless.kit'))
try:
    import numpy as np,torch
    from scipy.spatial.transform import Rotation
    from jepa_tactile.door_env import DoorEnv
    from jepa_tactile.door import DoorConfig
    from jepa_tactile.manipulation import ArmKinematics
    env=DoorEnv(DoorConfig.load(root/'configs/door-xela.json'));env.reset(seed=0)
    for _ in range(60):env._physics_step()
    handle=env.handle_position();phi0,_=env.angles()
    kin=ArmKinematics(env.robot_metadata)
    start=np.eye(4);start[:3,:3]=Rotation.from_euler('y',2.1).as_matrix()
    start[:3,3]=[handle[0]-.1375,handle[1],handle[2]+.15]
    end=start.copy();end[2,3]=handle[2]-.025
    qs=kin.solve(start,env.robot.data.joint_pos[0,env.q_indices[:6]].cpu().numpy(),0.)
    qe=kin.solve(end,qs,0.)
    env.targets[0,env.q_indices[:6]]=torch.tensor(qs,device=env.device,dtype=torch.float32)
    env.robot.write_joint_state_to_sim(env.targets,torch.zeros_like(env.targets))
    env.robot.set_joint_position_target(env.targets);env.sim.forward()
    for _ in range(24):env._physics_step()
    env.targets[0,env.q_indices[:6]]=torch.tensor(qe,device=env.device,dtype=torch.float32)
    env.robot.set_joint_position_target(env.targets)
    peak=0.;binary_peak=0.;mechanical_peak=0.;trajectory=[];forces=[]
    for i in range(240):
        env._physics_step()
        peak=max(peak,max(float(s.data.tactile_normal_force.abs().max())for s in env.sensors.values()))
        mechanical_peak=max(mechanical_peak,float(env.object_contacts.data.force_matrix_w.abs().max()))
        binary=env.binary_contacts();binary_peak=max(binary_peak,float(binary.max()))
        trajectory.append(env.angles());forces.append(env.force[0].cpu().numpy().copy())
    phi_max=float(np.array(trajectory)[:,0].max())
    print('LEVER_TOUCH',peak,binary_peak,mechanical_peak,'handle range',phi0,phi_max,flush=True)
    np.savez_compressed(root/'logs/door-robot-contact.npz',handle_door_angles=trajectory,
        force_xyz=forces,physics_dt=env.cfg.physics_dt,door_joint_effort_targets=env.door.data.joint_effort_target.cpu().numpy())
    env.export_snapshot(root/'assets/generated/door-contact-scene.usd')
    assert peak>1e-4 and binary_peak==1 and mechanical_peak>.01
    assert phi_max>=env.cfg.handle_threshold,'Finger contact did not rotate the passive handle through 60 degrees'
    assert not env.door.data.joint_effort_target.any(),'Diagnostic door torque leaked into robot-contact test'
    assert torch.isfinite(env.robot.data.joint_pos).all() and torch.isfinite(env.door.data.joint_pos).all()
    report={'status':'passed','handle_tactile_peak':peak,'handle_contact_force_peak_N':mechanical_peak,
        'binary_contact':True,'initial_handle_angle_rad':phi0,'max_handle_angle_rad':phi_max,
        'external_door_torques':False,'scope':'Scripted robot joint-PD contact; not a trained opening policy'}
    (root/'logs/door-touch-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
except BaseException:
    import traceback,os;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
finally:
    if 'env'in locals():env.close()
    app.set_setting('/app/fastShutdown',True);app.close(wait_for_replicator=False)

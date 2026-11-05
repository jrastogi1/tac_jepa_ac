"""GPU checks of latch mechanics, passive hinges, resets, timing and interfaces.

Joint torques below are diagnostic loads, NOT robot policy actions or evidence
of a learned hand opening the door. Contact-only robot tests are separate.
"""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':False,'limit_cpu_threads':4},
    experience=str(root/'configs/physics-headless.kit'))
try:
    import numpy as np,torch
    from jepa_tactile.door import DoorConfig
    from jepa_tactile.door_env import DoorEnv
    env=DoorEnv(DoorConfig.load(root/'configs/door-xela.json'))
    initial=[]
    for seed in (7,7,8):
        obs,_=env.reset(seed=seed)
        assert env.observation_space.contains(obs)
        assert obs['proprioception'].shape==(69,) and obs['task'].shape==(2,)
        assert not obs['history_ready'][0] and not obs['tactile_history'].any()
        assert not env.latch.released and not env.evaluator.rotated
        assert abs(env.angles()[0])<1e-6 and abs(env.angles()[1])<1e-6
        frame=env.door.data.body_pos_w[0,env.door.body_names.index('Frame')].cpu().numpy()
        assert np.allclose(frame,env.reset_origin,atol=2e-6),(frame,env.reset_origin)
        assert not env.door.data.joint_vel.any()
        initial.append(frame.copy())
    assert np.array_equal(initial[0],initial[1]) and not np.array_equal(initial[1],initial[2])
    for seed in range(20):
        env.reset(seed=seed);delta=env.reset_origin-np.array(env.nominal_origin())
        assert abs(delta[0])<1e-9 and abs(delta[1])<=.55 and abs(delta[2])<=.20
        assert env.reset_origin[2]-env.cfg.frame_width>=0
        expected=env.reset_origin+[-env.cfg.door_thickness/2-.10,
            env.cfg.door_width-env.cfg.handle_edge_inset-.075,env.cfg.handle_height]
        assert np.allclose(env.handle_position(),expected,atol=2e-6),'Stale handle position after reset'
    print('RESET_AND_RANDOMIZATION_PASS',flush=True)
    env.reset(seed=0)
    start_samples=env.tactile_samples
    for _ in range(5):
        obs,_,term,trunc,info=env.step(env.hold_action())
        assert not term and not trunc and info['finite']
    assert env.tactile_samples-start_samples==50 and env.ready
    assert not info['success'] and not env.latch.released
    env.export_snapshot(root/'assets/generated/door-closed-scene.usd')
    print('HOLD_TIMING_PASS',env.angles(),flush=True)
    # Park the robot behind its base for the passive-door load test. A robot
    # holding the initial reaching pose otherwise physically obstructs the
    # opening leaf, which is expected and requires coordinated policy motion.
    park=env.targets.clone();park[0,env.q_indices[0]]+=np.pi/2
    env.robot.write_joint_state_to_sim(park,torch.zeros_like(park))
    env.targets=park;env.robot.set_joint_position_target(park);env.sim.forward()
    def torque(leaf,handle):
        effort=torch.zeros_like(env.door.data.joint_pos)
        effort[0,env.door_index]=leaf;effort[0,env.handle_index]=handle
        env.door.set_joint_effort_target(effort)
    # Pull/push on a latched leaf: the solver must block it before handle turn.
    torque(2.,0.)
    locked=[]
    for _ in range(60):env._physics_step();locked.append(env.angles()[1])
    print('LOCKED_PEAK',max(locked),flush=True)
    assert max(np.abs(locked))<np.deg2rad(.5), 'Locked door was forced open'
    assert not env.evaluator.success and not env.latch.released
    # Turn the lever under load, hold it down, then pull the passive door.
    torque(0.,1.)
    for _ in range(180):
        env._physics_step()
        if env.latch.released:break
    print('HANDLE_RELEASE',env.angles(),env.latch.released,flush=True)
    assert env.latch.released and env.evaluator.rotated
    released_at=env.angles()[0]
    torque(2.,1.)
    trajectory=[]
    for _ in range(300):
        env._physics_step();phi,psi=env.angles();trajectory.append([phi,psi])
        if env.evaluator.success:break
    print('OPENING',env.angles(),env.evaluator.success,'velocity',env.door.data.joint_vel.tolist(),flush=True)
    assert env.evaluator.success and env.angles()[1]>=env.cfg.door_threshold
    env.export_snapshot(root/'assets/generated/door-open-scene.usd')
    # After the leaf clears the strike, releasing the handle must not teleport
    # the door shut. The spring should return the lever while the leaf is free.
    torque(0.,0.)
    for _ in range(120):env._physics_step()
    assert env.latch.released and env.angles()[1]>env.cfg.relatch_angle
    phi_after=env.angles()[0]
    assert phi_after<released_at
    env.reset(seed=0)
    assert not env.evaluator.success and not env.latch.released
    # A second closing episode must not inherit reward maxima or hinge release.
    torque(2.,0.)
    for _ in range(30):env._physics_step()
    assert env.angles()[1]<np.deg2rad(.5)
    env.cfg.observation_mode='dextouch'
    obs=env._observation()
    assert set(obs)=={'proprioception','tactile_contact','task'} and sum(v.size for v in obs.values())==87
    assert np.isfinite(obs['proprioception']).all()
    env.reset(seed=42);env.cfg.episode_seconds=.1
    _,_,term,trunc,_=env.step(env.hold_action());assert trunc and not term
    try:env.step(env.hold_action());raise AssertionError('No reset required after truncation')
    except RuntimeError:pass
    report={'status':'passed','door_joints':env.door.joint_names,
        'robot_joints':22,'xela_taxels':368,'baseline_dimension':87,
        'max_latched_leaf_angle_rad':float(np.abs(locked).max()),'handle_release_angle_rad':released_at,
        'opened_leaf_angle_rad':float(np.array(trajectory)[:,1].max()),
        'returned_handle_angle_rad':phi_after,'reset_randomization_timing_timeout':'passed',
        'scope':'Passive mechanics under diagnostic door torques; not a learned robot manipulation result'}
    np.savez_compressed(root/'logs/door-mechanics.npz',handle_door_angles=trajectory,physics_dt=env.cfg.physics_dt)
    (root/'logs/door-sim-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
except BaseException:
    import traceback,os;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
finally:
    if 'env'in locals():env.close()
    app.set_setting('/app/fastShutdown',True);app.close(wait_for_replicator=False)

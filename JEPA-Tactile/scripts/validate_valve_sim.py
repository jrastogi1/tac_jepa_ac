"""Validate valve passive mechanics with diagnostic loads, never policy torques."""
import json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':False,'limit_cpu_threads':4},
    experience=str(root/'configs/physics-headless.kit'))
try:
    import numpy as np,torch
    from jepa_tactile.valve import ValveConfig
    from jepa_tactile.valve_env import ValveEnv
    env=ValveEnv(ValveConfig.load(root/'configs/valve-xela.json'))
    states=[]
    for seed in (7,7,8):
        obs,_=env.reset(seed=seed)
        assert env.observation_space.contains(obs) and obs['proprioception'].shape==(69,)
        assert not obs['history_ready'][0] and not obs['tactile_history'].any()
        assert not env.evaluator.success and env.evaluator.clockwise==0
        assert np.isclose(env.angle(),env.initial_angle,atol=2e-6)
        assert not env.valve.data.joint_vel.any()
        states.append([*env.reset_origin,env.initial_angle])
    assert np.array_equal(states[0],states[1]) and not np.array_equal(states[1],states[2])
    for seed in range(20):
        env.reset(seed=seed);delta=env.reset_origin-np.array(env.nominal_origin())
        assert np.abs(delta[:2]).max()<=.3 and delta[2]==0 and -np.pi<=env.initial_angle<=np.pi
        center=env.center();assert np.allclose(center,env.reset_origin+[0,0,env.cfg.valve_height],atol=2e-6),(center,env.reset_origin)
    env.reset(seed=0);start=env.tactile_samples
    for _ in range(5):
        obs,_,term,trunc,info=env.step(env.hold_action())
        assert not term and not trunc and info['finite'] and env.observation_space.contains(obs)
    assert env.tactile_samples-start==50 and env.ready
    assert abs(env.evaluator.clockwise)<.01,'Valve turned by itself'
    env.export_snapshot(root/'assets/generated/valve-closed-scene.usd')
    print('RESET_TIMING_HOLD_PASS',env.angle(),flush=True)
    def park():
        q=env.targets.clone();q[0,env.q_indices[0]]+=np.pi/2
        env.robot.write_joint_state_to_sim(q,torch.zeros_like(q));env.targets=q
        env.robot.set_joint_position_target(q);env.sim.forward()
    def load(value):
        t=torch.zeros_like(env.valve.data.joint_pos);t[:,env.valve_index]=value
        env.valve.set_joint_effort_target(t)
    # Positive Z is counterclockwise viewed from above: it must never succeed.
    env.reset(seed=0);park();load(.12)
    for _ in range(200):env._physics_step()
    ccw=env.evaluator.update(env.angle())
    assert ccw['clockwise_angle_rad']<-.2 and not ccw['success'],ccw
    # A randomized initial angle near -pi must still require >135 degrees.
    env.reset(seed=0);park();load(-.12);trajectory=[]
    for _ in range(400):
        env._physics_step();state=env.evaluator.update(env.angle())
        trajectory.append([env.angle(),state['clockwise_angle_rad']])
        if state['success']:break
    print('CLOCKWISE_LOAD',state,flush=True)
    assert state['success'] and state['clockwise_angle_rad']>env.cfg.success_angle
    env.export_snapshot(root/'assets/generated/valve-rotated-scene.usd')
    # Continue beyond a full revolution to prove there is no +/-pi joint stop.
    for _ in range(300):env._physics_step()
    state=env.evaluator.update(env.angle());assert state['clockwise_angle_rad']>2*np.pi,state
    env.reset(seed=0);assert not env.evaluator.success and env.evaluator.clockwise==0
    assert not env.valve.data.joint_effort_target.any()
    env.cfg.observation_mode='dextouch';obs=env._observation()
    assert set(obs)=={'proprioception','tactile_contact','task'} and sum(v.size for v in obs.values())==87
    env.cfg.episode_seconds=.1
    _,_,term,trunc,_=env.step(env.hold_action());assert trunc and not term
    try:env.step(env.hold_action());raise AssertionError('Missing reset requirement')
    except RuntimeError:pass
    report={'status':'passed','passive_joints':env.valve.joint_names,'baseline_dimension':87,
        'counterclockwise_rejected':True,'clockwise_success_angle_rad':float(np.array(trajectory)[-1,1]),
        'continuous_clockwise_angle_rad':state['clockwise_angle_rad'],'timing_reset_timeout':'passed',
        'scope':'Diagnostic spindle loads; not a trained robot manipulation result'}
    np.savez_compressed(root/'logs/valve-mechanics.npz',joint_and_clockwise_angle_rad=trajectory,physics_dt=env.cfg.physics_dt)
    (root/'logs/valve-sim-validation.json').write_text(json.dumps(report,indent=2)+'\n');print(report,flush=True)
except BaseException:
    import traceback,os;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
finally:
    if 'env'in locals():env.close()
    app.set_setting('/app/fastShutdown',True);app.close(wait_for_replicator=False)

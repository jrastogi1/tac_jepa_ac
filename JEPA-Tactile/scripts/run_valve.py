"""Run the valve task and save tactile/proprioceptive data and a scene snapshot."""
import argparse,json,sys
from pathlib import Path
from dataclasses import asdict
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--config',type=Path,default=root/'configs/valve-xela.json')
p.add_argument('--steps',type=int,default=30);p.add_argument('--seed',type=int,default=0)
p.add_argument('--policy',choices=['hold','random'],default='hold')
p.add_argument('--output',type=Path,default=root/'logs/valve-rollout.npz')
args=p.parse_args()
if args.steps<1:p.error('--steps must be positive')
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':False,'limit_cpu_threads':4},
    experience=str(root/'configs/physics-headless.kit'))
try:
    import numpy as np
    from jepa_tactile.valve import ValveConfig
    from jepa_tactile.valve_env import ValveEnv
    from jepa_tactile.manipulation import JOINT_NAMES
    env=ValveEnv(ValveConfig.load(args.config));obs,_=env.reset(seed=args.seed)
    print('VALVE_READY',env.valve.joint_names,flush=True)
    rng=np.random.default_rng(args.seed);records=[];actions=[];episode=0
    original=env._physics_step
    def tick():
        n=env.tactile_samples;original()
        if n!=env.tactile_samples:
            records.append((env.sample_time,env.force[0].cpu().numpy().copy(),
                env.sample_q.cpu().numpy().copy(),env.sample_dq.cpu().numpy().copy(),
                env.targets[0,env.q_indices].cpu().numpy().copy(),episode,
                env.physics_steps*env.cfg.physics_dt,env.angle(),env.evaluator.clockwise))
    env._physics_step=tick
    for i in range(args.steps):
        action=env.hold_action()
        if args.policy=='random':action=np.clip(action+rng.uniform(-.02,.02,22),-1,1).astype(np.float32)
        obs,reward,term,trunc,info=env.step(action);actions.append(action)
        assert env.observation_space.contains(obs)
        if term or trunc:episode+=1;env.reset()
    t,f,q,dq,target,ep,physical_time,angles,clockwise=zip(*records)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(args.output,time_s=t,force_xyz=f,q=q,dq=dq,joint_position_targets=target,
        actions=actions,episode_id=ep,joint_names=JOINT_NAMES,
        diagnostic_time_s=physical_time,diagnostic_joint_angle_rad=angles,diagnostic_clockwise_angle_rad=clockwise,
        sample_hz=100,action_hz=10,magnetic_calibration_available=False)
    env.export_snapshot(root/'assets/generated/valve-scene.usd')
    report={'control_steps':args.steps,'samples':len(records),'config':asdict(env.cfg),
            'policy':args.policy,'trained_policy':False,'complete_author_environment':False,
            'last_diagnostics':{k:v.tolist()if isinstance(v,np.ndarray)else v for k,v in info.items()}}
    args.output.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
finally:
    if sys.exc_info()[0] is not None:
        import traceback,os;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    if 'env'in locals():env.close()
    app.set_setting('/app/fastShutdown',True);app.close(wait_for_replicator=False)

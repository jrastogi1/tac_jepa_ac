"""Capture measured poses of one deterministic privileged-critic PPO evaluation."""
import argparse,json,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--name',default='ppo-grasp-privileged-10k-evaluation')
parser.add_argument('--checkpoint',type=Path,default=root/'runs/ppo-grasp-privileged-10k-8109370/policy.pt')
parser.add_argument('--env-config',type=Path)
parser.add_argument('--pregrasp',type=Path,help='Restore a saved evaluation pregrasp instead of home reset')
parser.add_argument('--steps',type=int,default=300)
parser.add_argument('--label',default='PPO grasp | privileged critic | tactile/proprio actor')
args=parser.parse_args()
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(root/'configs/physics-headless.kit'))
try:
    import numpy as np
    import torch
    from pxr import Usd,UsdPhysics
    from dataclasses import asdict
    from jepa_tactile.learning.experiment import create_env
    from jepa_tactile.learning.ppo import Policy,actor_observation
    torch.set_num_threads(4)
    name=args.name
    checkpoint=args.checkpoint
    ckpt=torch.load(checkpoint,map_location='cuda:0',weights_only=False)
    env=create_env('grasp',args.env_config)
    assert json.loads(json.dumps(ckpt['environment']))==json.loads(json.dumps(asdict(env.cfg))) and ckpt['critic']=='privileged'
    if ckpt.get('policy_class')=='ResidualJointPolicy':
        from jepa_tactile.learning.bc_policy import load_policy
        policy=load_policy(ckpt,'cuda:0').eval()
        env.object_contacts.cfg.track_friction_forces=False
    else:
        policy=Policy(True).cuda().eval();policy.load_state_dict(ckpt['policy'])
    if args.pregrasp:
        from jepa_tactile.pregrasp_reset import restore_pregrasp
        obs,_=restore_pregrasp(env,args.pregrasp)
    else:obs,_=env.reset(seed=10000)
    bodies={p.GetName():str(p.GetPath())for p in Usd.PrimRange(env.stage.GetPrimAtPath('/World/Robot'))if p.HasAPI(UsdPhysics.RigidBodyAPI)}
    paths=[bodies[n]for n in env.robot.body_names]+['/World/Object']
    frames=[];positions=[];times=[];count=0
    original=env._physics_step
    def tick():
        global count
        original();count+=1
        if count%5==0:
            frames.append(torch.cat((env.robot.data.body_state_w[0,:,:7],env.object.data.root_state_w[0,None,:7])).cpu().numpy().copy())
            positions.append(env.object.data.root_pos_w[0].cpu().numpy().copy());times.append(count*env.cfg.physics_dt)
    env._physics_step=tick
    total=0.;success=False
    for step in range(args.steps):
        with torch.no_grad():action,_,_=policy.act(torch.as_tensor(actor_observation(obs),device='cuda:0').unsqueeze(0),True)
        obs,reward,term,trunc,info=env.step(action[0].cpu().numpy());total+=reward;success|=bool(info.get('success',False))
        if (step+1)%20==0:print('Evaluation step',step+1,flush=True)
        if term or trunc:break
    np.savez_compressed(root/f'logs/{name}-trajectory.npz',paths=paths,poses=frames,time_s=times,object_position=positions,phase=['evaluation']*len(frames),fps=round(1/(5*env.cfg.physics_dt)))
    env.export_snapshot(root/f'assets/generated/{name}-scene.usd')
    report=dict(success=success,seed=None if args.pregrasp else 10000,pregrasp=str(args.pregrasp)if args.pregrasp else None,steps=step+1,episode_return=total,goal=env.goal.tolist(),environment_config=asdict(env.cfg),video_label=args.label,checkpoint=str(checkpoint),frames=len(frames),fps=round(1/(5*env.cfg.physics_dt)))
    (root/f'logs/{name}.json').write_text(json.dumps(report,indent=2)+'\n')
    env.close()
finally:
    if sys.exc_info()[0]is not None:
        import traceback,os;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    app.close(wait_for_replicator=False,skip_cleanup=True)

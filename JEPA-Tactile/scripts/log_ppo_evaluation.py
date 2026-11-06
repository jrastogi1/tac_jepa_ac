"""One deterministic staged PPO evaluation with per-step diagnostic traces."""
import argparse,json,csv,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--seed',type=int,default=10000)
args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
from isaacsim import SimulationApp
app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
try:
    import numpy as np
    import torch
    from dataclasses import asdict
    from jepa_tactile.learning.experiment import create_env
    from jepa_tactile.learning.ppo import Policy,actor_observation
    torch.set_num_threads(4)
    checkpoint=ROOT/'runs/ppo-grasp-privileged-staged-1k-8116471/policy.pt'
    ckpt=torch.load(checkpoint,map_location='cuda:0',weights_only=False)
    env=create_env('grasp',ROOT/'configs/grasp-ppo-staged.json')
    assert ckpt['environment']==asdict(env.cfg)
    policy=Policy(True).cuda().eval();policy.load_state_dict(ckpt['policy'])
    obs,_=env.reset(seed=args.seed);rows=[];details=[];success=False
    limits=env.robot.data.soft_joint_pos_limits[0,env.q_indices].cpu().numpy().copy()
    for step in range(300):
        with torch.no_grad():
            a,_,_=policy.act(torch.as_tensor(actor_observation(obs),device='cuda:0').unsqueeze(0),True)
        action=a[0].cpu().numpy()
        obs,reward,term,trunc,info=env.step(action)
        position=env.object.data.root_pos_w[0].cpu().numpy().copy()
        tips=env._tips_world().cpu().numpy()
        palm=env.robot.data.body_pos_w[0,env.palm_index].cpu().numpy()
        q=env.robot.data.joint_pos[0,env.q_indices].cpu().numpy().copy()
        target=env.targets[0,env.q_indices].cpu().numpy().copy()
        error=target-q;fraction=(q-limits[:,0])/(limits[:,1]-limits[:,0])
        terms=info['privileged_reward_terms']
        assert np.isclose(sum(terms.values()),reward)
        row=dict(step=step+1,time_s=(step+1)*env.cfg.control_dt,
            min_fingertip_object_distance=float(np.linalg.norm(tips-position,axis=-1).min()),
            palm_object_distance=float(np.linalg.norm(palm-position)),
            contact_count=int(info['object_contact_fingers']),
            action_mean_abs=float(np.abs(action).mean()),
            action_clipped_fraction=float(np.mean(action!=np.clip(action,-1,1))),
            joint_limit_fraction=float(np.mean((fraction<=.01)|(fraction>=.99))),
            commanded_vs_actual_joint_error=float(np.abs(error).mean()),
            reach_reward=terms['reach'],contact_reward=terms['contact'],lift_reward=terms['height'],
            velocity_penalty=terms['velocity_penalty'],
            transport_reward=terms['transport'],success_reward=terms['success'],reward=float(reward),
            action_saturated_fraction=float(np.mean(np.abs(action)>=.999)),
            mean_fingertip_object_distance=float(np.linalg.norm(tips-position,axis=-1).mean()))
        rows.append(row);details.append(dict(action=action.tolist(),commanded_joints=target.tolist(),actual_joints=q.tolist(),joint_error=error.tolist()))
        success|=bool(info['success'])
        if (step+1)%20==0:print(json.dumps(row),flush=True)
        if term or trunc:break
    definitions=dict(distances='Meters, post-transition; object center, four fingertip taxel centers, palm body origin.',
        contact_count='Number of distinct fingers contacting the object above 0.01 N; excludes palm and shelf.',
        action_clipped_fraction='Fraction of emitted normalized actions changed by environment clipping to [-1,1]. Tanh-squashed PPO normally yields zero.',
        action_saturated_fraction='Fraction of emitted normalized actions with abs(action)>=0.999; separate from clipping.',
        joint_limit_fraction='Fraction of 22 actual joints within 1% of either soft limit, or beyond it.',
        commanded_vs_actual_joint_error='Mean absolute target minus actual joint angle in radians, after the control step.',
        reward_terms='Actual weighted per-step environment terms; lift_reward maps to height term. All terms included for reconciliation.')
    with (args.output/'trace.csv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    logs={k:[r[k] for r in rows] for k in rows[0]}
    (args.output/'logs.json').write_text(json.dumps(logs,indent=2)+'\n')
    (args.output/'joint-details.json').write_text(json.dumps(details,indent=2)+'\n')
    stats={k:dict(mean=float(np.mean(v)),min=float(np.min(v)),max=float(np.max(v)),sum=float(np.sum(v)),final=float(v[-1])) for k,v in logs.items() if k not in ('step','time_s')}
    report=dict(checkpoint=str(checkpoint),seed=args.seed,steps=len(rows),success=success,terminated=bool(term),truncated=bool(trunc),definitions=definitions,statistics=stats)
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    print('Diagnostics saved:',args.output,flush=True);env.close()
finally:
    if sys.exc_info()[0]is not None:
        import traceback,os;traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    app.close(wait_for_replicator=False,skip_cleanup=True)

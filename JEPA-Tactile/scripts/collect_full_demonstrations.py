"""Continuous tactile search-to-placement collection, evaluation and DAgger."""
import argparse
import json
import hashlib
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--attempts',type=int,default=50)
    p.add_argument('--target',type=int,default=50)
    p.add_argument('--steps',type=int,default=600)
    p.add_argument('--grasp-plan',type=Path,help='Collision-aware hand preshape and grip targets')
    p.add_argument('--grasp-offset',type=float,nargs=3,help='Fixed palm offset from contact-localized can center')
    p.add_argument('--max-recoveries',type=int,default=5,help='Stop failed teacher trials after this many recovery attempts')
    p.add_argument('--seed',type=int,default=41000)
    p.add_argument('--config',type=Path,default=ROOT/'configs/full-demonstrations-pilot.json')
    p.add_argument('--policy',type=Path)
    p.add_argument('--beta',type=float,default=1.,help='Teacher execution probability; 0 is pure learner evaluation')
    p.add_argument('--split',choices=['train','validation','test'],default='train')
    a=p.parse_args()
    if not 0<=a.beta<=1 or min(a.attempts,a.target,a.steps)<1:p.error('Invalid collection budget/beta')
    if a.beta<1 and a.policy is None:p.error('A learner checkpoint is required for beta < 1')
    a.output.mkdir(parents=True,exist_ok=False)
    from isaacsim import SimulationApp
    app=SimulationApp({'headless':True,'fast_shutdown':True,'limit_cpu_threads':4},experience=str(ROOT/'configs/physics-headless.kit'))
    import numpy as np
    import torch
    from dataclasses import asdict
    from jepa_tactile.grasp_transport_env import GraspTransportEnv
    from jepa_tactile.manipulation import GraspTransportConfig
    from jepa_tactile.learning.full_teacher import FullTeacher
    from jepa_tactile.learning.recurrent_bc import observation,load
    class PlacementEnv(GraspTransportEnv):
        def _task_transition(self):
            reward,done,info=super()._task_transition()
            # Preserve original success diagnostics but allow release/retraction.
            return reward,bool(info['fallen'] or not info['finite']),info
    cfg=GraspTransportConfig.load(a.config)
    cfg.episode_seconds=max(cfg.episode_seconds,a.steps*cfg.control_dt)
    torch.set_num_threads(2)
    env=PlacementEnv(cfg);env.object_contacts.cfg.track_friction_forces=False
    bounds=env.robot.data.soft_joint_pos_limits[0,env.q_indices].cpu().numpy().copy()
    teacher=FullTeacher(bounds,cfg,env.object_metadata['half_extents_m'],grasp_offset=a.grasp_offset,grasp_plan=a.grasp_plan)
    # Fixed robot-only reset above the search edge, identical across seeds.
    # Randomized object reset remains untouched and is not read to compute it.
    from jepa_tactile.pregrasp import solve_bounded
    initial_pose=np.eye(4);initial_pose[:3,:3]=teacher.rotation;initial_pose[:3,3]=teacher.cells[0]
    initial_arm=solve_bounded(teacher.kin,initial_pose,teacher.ik_seed,bounds[:6],cfg.robot_base_height)
    initial_q=np.r_[initial_arm,teacher.open]
    env.robot.data.default_joint_pos[0,env.q_indices]=torch.as_tensor(initial_q,device=env.device,dtype=torch.float32)
    policy=load(a.policy) if a.policy else None
    config=dict(environment=asdict(cfg),arguments={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
                initial_robot_joints=initial_q.tolist(),teacher_inputs='tactile taxels, robot kinematics, declared object dimensions, workspace and goal; no object pose',
                success='original lift/transport success AND released, stable object within goal tolerance for 5 steps, palm retracted >= 8 cm',
                protocol='tabletop placement pilot; narrower search workspace than original task; no mid-episode resets or state writes')
    config['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'jepa_tactile/learning/full_teacher.py',Path(__file__).resolve(),ROOT/'jepa_tactile/learning/recurrent_bc.py')}
    if a.grasp_plan:config['grasp_plan']={'path':str(a.grasp_plan),'sha256':hashlib.sha256(a.grasp_plan.read_bytes()).hexdigest(),'parameters':teacher.grasp_plan}
    (a.output/'config.json').write_text(json.dumps(config,indent=2))
    results=[];accepted=0
    try:
        for ep in range(a.attempts):
            seed=a.seed+ep;rng=np.random.default_rng(seed)
            obs,_=env.reset(seed=seed);teacher.reset();hidden=None
            rows=[];next_rows=[];actions=[];executed=[];phases=[];rewards=[];terminals=[];timeouts=[];states=[]
            stable=0;success=False;reason='horizon';release_palm=None;ever_transport=False
            for step in range(a.steps):
                expert=teacher.act(obs,env.goal)
                phase=teacher.phase
                if policy is not None:
                    student,hidden=policy.act(obs,env.goal,hidden)
                    action=expert if rng.random()<a.beta else student
                else:action=expert
                before=observation(obs,env.goal)
                obs,reward,term,trunc,info=env.step(action)
                rows.append(before);next_rows.append(observation(obs,env.goal));actions.append(expert);executed.append(action)
                phases.append(phase);rewards.append(reward);terminals.append(term);timeouts.append(trunc)
                # Privileged state is recorded/used only by acceptance, never teacher.act.
                state=env.object.data.root_state_w[0].cpu().numpy().copy();states.append(state)
                ever_transport |= bool(info['success'])
                hand=obs['proprioception'][6:22]
                opened=min(np.max(np.abs(hand-template)) for template in (teacher.open,teacher.release_open,getattr(teacher,'pour_hand',teacher.release_open)))<.2
                released=ever_transport and opened and not info['hand_contact']
                near=np.linalg.norm(state[:3]-env.goal)<=cfg.goal_tolerance
                slow=np.linalg.norm(state[7:10])<.03
                stable=stable+1 if released and near and slow else 0
                palm=obs['proprioception'][44:47]
                if released and release_palm is None:release_palm=palm.copy()
                retracted=release_palm is not None and palm[2]-release_palm[2]>=.08
                success=bool(ever_transport and stable>=5 and retracted)
                if step%10==0:
                    diagnostic=dict(episode=ep,step=step,phase=phase,contacts=len(teacher.contacts(obs)[0]),
                        recoveries=teacher.recoveries,palm=palm.tolist(),
                        estimate=None if teacher.estimate is None else teacher.estimate.tolist(),
                        localize_stage=teacher.localize_stage,probe_index=teacher.probe_index,probe_points=len(teacher.probe_points),negative_map_points=len(teacher.negative_samples),contact_fingers=sorted(teacher.contacts(obs)[1]),
                        arm_tracking_error=(env.targets[0,env.q_indices[:6]]-env.robot.data.joint_pos[0,env.q_indices[:6]]).cpu().numpy().tolist(),
                        object_position_diagnostic=state[:3].tolist(),
                        object_speed_diagnostic=float(np.linalg.norm(state[7:10])))
                    print(json.dumps(diagnostic),flush=True)
                    with (a.output/'trace.jsonl').open('a') as f:f.write(json.dumps(diagnostic)+'\n')
                if success or term or trunc or (a.beta>0 and teacher.recoveries>=a.max_recoveries):
                    reason='success' if success else 'recovery_limit' if teacher.recoveries>=a.max_recoveries else 'environment_end';break
            # The wrapper continues past held-at-goal success. Its full released
            # placement criterion is a physical terminal; budgets are truncations.
            if success:terminals[-1]=True;timeouts[-1]=False
            elif not terminals[-1] and not timeouts[-1]:timeouts[-1]=True
            report=dict(seed=seed,split=a.split,success=success,steps=len(actions),reason=reason,
                        transport_success=ever_transport,recoveries=teacher.recoveries,
                        phase_counts={s:phases.count(s) for s in set(phases)},beta=a.beta,
                        initial_height=float(env.evaluator.initial_height),max_object_height=float(np.max(np.asarray(states)[:,2])),
                        final_object_position=states[-1][:3].tolist(),final_goal_error=float(np.linalg.norm(states[-1][:3]-env.goal)),
                        released=bool(released),stable_goal_steps=stable,palm_retraction=float(palm[2]-release_palm[2]) if release_palm is not None else 0.)
            category='accepted' if success else 'failed';destination=a.output/category;destination.mkdir(exist_ok=True)
            np.savez_compressed(destination/f'episode-{seed}.npz',observations=np.asarray(rows),next_observations=np.asarray(next_rows),
                                actions=np.asarray(actions),executed_actions=np.asarray(executed),phases=np.asarray(phases),
                                rewards=np.asarray(rewards),terminated=np.asarray(terminals),truncated=np.asarray(timeouts),
                                object_states=np.asarray(states),bounds=bounds,metadata=np.array(json.dumps(report)))
            accepted+=int(success);results.append(report)
            status=dict(attempts=results,accepted=accepted,transitions=sum(r['steps'] for r in results if r['success']),complete=False)
            (a.output/'results.json').write_text(json.dumps(status,indent=2));print(json.dumps(report),flush=True)
            if accepted>=a.target:break
        status['complete']=True;(a.output/'results.json').write_text(json.dumps(status,indent=2))
    finally:env.close()


if __name__=='__main__':
    try:main()
    except BaseException:
        import traceback
        traceback.print_exc();sys.stdout.flush();sys.stderr.flush();os._exit(1)
    sys.stdout.flush();sys.stderr.flush();os._exit(0)

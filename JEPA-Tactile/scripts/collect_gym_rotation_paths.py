"""Privileged feasibility/counterfactual collection, never tactile deployment evidence.

Each selected path has 50 physical actions, but the teacher queries a candidate
population across one or more CEM iterations at every decision. Endpoint states
of chosen branches continue the path. This
is optimistic simulator branch selection, with exact measured history restored.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--split',choices=['train','validation'],required=True)
p.add_argument('--seed',type=int,default=9200)
p.add_argument('--bank',type=Path,required=True)
p.add_argument('--protocol',type=Path,required=True)
p.add_argument('--action-scale',type=float,default=.15)
p.add_argument('--grasps',type=int,help='Bounded train-only feasibility subset')
p.add_argument('--search-iterations',type=int,default=1)
p.add_argument('--candidates',type=int,default=32)
p.add_argument('--student-checkpoint',type=Path,help='Collect corrective labels along this causal student policy instead of selecting teacher branches')
a=p.parse_args()
if a.search_iterations<1 or a.candidates<18:
    raise ValueError('Search requires at least one iteration and 18 candidates')
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'source.py').write_text(Path(__file__).read_text())
from isaacgym import gymapi  # before torch
try:
    import numpy as np
    import torch
    from jepa_tactile.reorientation.gym_env import GymReorientationEnv
    from jepa_tactile.reorientation.progress import restore_causal,relative_goal,angular_error
    torch.set_num_threads(2)
    rng=np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    protocol=json.loads(a.protocol.read_text())
    source=np.array(protocol['grasp_groups'][a.split])
    if a.grasps:
        if a.split!='train':
            raise ValueError('Feasibility subset tuning is restricted to training grasps')
        source=source[:a.grasps]
    bank=torch.load(a.bank,map_location='cpu',weights_only=False)
    B,A,T=8,a.candidates,51
    config=json.loads((ROOT/'configs/reorientation-v1.json').read_text())
    config['action_scale']=a.action_scale
    config['physics_source']='Native TacSL Isaac Gym; fixed-wrist GymReorientationEnv'
    env=GymReorientationEnv(B*A,config=config)
    student=None
    if a.student_checkpoint:
        if a.split!='train':
            raise ValueError('Corrective supervision is restricted to training grasps')
        from jepa_tactile.reorientation.tactile_ppo import load_actor
        student,student_settings=load_actor(a.student_checkpoint,'cuda:0')
        assert student_settings['action_scale']==a.action_scale
        assert student_settings.get('decision_interval',1)==5
    records=[]
    episodes=[]
    for angle in (15,-15,30,-30):
        for start in range(0,len(source),B):
            ids=np.resize(source[start:start+B],B)
            actual=min(B,len(source)-start)
            env.restore(bank,np.repeat(ids,A))
            first=torch.arange(B)*A
            initial=env.score_state()['state'][first].cpu().numpy().copy()
            goals=relative_goal(initial[:,3:7],angle)
            canonical={k:v[first].clone() for k,v in env.snapshot().items()}
            histories=np.zeros((B,T,10,16,3),np.float32)
            previous=np.zeros((B,T,4),np.float32)
            histories[:,0]=env.observe()[first].cpu().numpy()
            path_dropped=np.zeros(B,bool)
            prior_action=np.zeros((B,4),np.float32)
            for decision in range(10):
                time=decision*5
                if student is not None:
                    requested=torch.zeros(B,time+1,3,device='cuda:0')
                    requested[:,:,1]=angle/30.
                    with torch.no_grad():
                        planned,_=student(torch.as_tensor(histories[:,:time+1],device='cuda:0'),
                            torch.as_tensor(previous[:,:time+1],device='cuda:0'),requested)
                    student_action=planned[:,-1].cpu().numpy().copy()
                candidates=rng.uniform(-1,1,(B,A,4)).astype(np.float32)
                candidates[:,0]=0
                candidates[:,1]=prior_action
                for joint in range(4):
                    candidates[:,2+2*joint]=0
                    candidates[:,2+2*joint,joint]=.6
                    candidates[:,3+2*joint]=0
                    candidates[:,3+2*joint,joint]=-.6
                candidates[:,10:18]=np.clip(prior_action[:,None]+rng.normal(0,.15,(B,8,4)),-1,1)
                for search_iteration in range(a.search_iterations):
                    if search_iteration:
                        candidates=np.clip(search_mean[:,None]+search_std[:,None]*rng.normal(size=(B,A,4)),-1,1).astype(np.float32)
                        candidates[:,0]=search_best
                        candidates[:,1]=0
                        candidates[:,2]=prior_action
                    if student is not None:
                        candidates[:,-1]=student_action
                    restore_causal(env,canonical,np.repeat(np.arange(B),A))
                    expected=canonical['object_state'][:,:3].cpu().numpy()
                    restored=env.score_state()['state'][first,:3].cpu().numpy()
                    assert np.max(np.abs(expected-restored))<3e-5
                    after=np.zeros((B,1,A,3,4),np.float32)
                    retained=np.ones((B,1,A,3),bool)
                    branch_dropped=np.repeat(path_dropped,A)
                    branch_history=[]
                    for step in range(1,6):
                        observed=env.step(candidates.reshape(B*A,4))
                        state=env.score_state()['state'].cpu().numpy().copy()
                        branch_dropped|=np.linalg.norm(state[:,:3]-np.repeat(initial[:,:3],A,axis=0),axis=1)>=env.cfg['drop_distance']
                        branch_history.append(observed.cpu().numpy().reshape(B,A,10,16,3).copy())
                        if step in (1,3,5):
                            hi=(1,3,5).index(step)
                            after[:,0,:,hi]=state.reshape(B,A,13)[:,:,3:7]
                            retained[:,0,:,hi]=~branch_dropped.reshape(B,A)
                    scores=angular_error(after[:,0,:,2],np.broadcast_to(goals[:,None],(B,A,4)))
                    scores+=180*(~retained[:,0,:,2])
                    selected=scores.argmin(1)
                    search_best=candidates[np.arange(B),selected].copy()
                    elite_ids=np.argsort(scores,axis=1)[:,:8]
                    elite=candidates[np.arange(B)[:,None],elite_ids]
                    search_mean=elite.mean(1)
                    search_std=elite.std(1).clip(.03)
                for b in range(actual):
                    record=dict(prefix_observations=histories[b].copy(),prefix_actions=previous[b].copy(),
                        length=np.int64(time+1),grasp_id=ids[b],actions=np.repeat(candidates[b,:,None],5,axis=1),
                        collection_goal_degrees=np.float32(angle),
                        initial_quaternion=initial[b,3:7].copy(),
                        current_quaternion=canonical['object_state'][b,3:7].cpu().numpy().copy(),
                        after_quaternion=after[b].copy(),retained=retained[b].copy())
                    if student is not None:
                        record.update(student_action=student_action[b].copy(),teacher_action=search_best[b].copy(),
                            student_branch_cost_degrees=np.float32(scores[b,-1]),teacher_branch_cost_degrees=np.float32(scores[b,selected[b]]))
                    records.append(record)
                if student is None:
                    prior_action=candidates[np.arange(B),selected].copy()
                    for step in range(5):
                        histories[:,time+step+1]=branch_history[step][np.arange(B),selected]
                        previous[:,time+step+1]=prior_action
                    path_dropped|=~retained[np.arange(B),0,selected,2]
                    chosen=torch.as_tensor(np.arange(B)*A+selected)
                    canonical={k:v[chosen].clone() for k,v in env.snapshot().items()}
                else:
                    # The command was fixed before any privileged query. Branch
                    # outcomes label corrections but never choose the path action.
                    restore_causal(env,canonical,np.repeat(np.arange(B),A))
                    prior_action=student_action
                    for step in range(5):
                        observed=env.step(np.repeat(prior_action,A,axis=0))
                        histories[:,time+step+1]=observed[first].cpu().numpy()
                        previous[:,time+step+1]=prior_action
                        state=env.score_state()['state'][first].cpu().numpy()
                        path_dropped|=np.linalg.norm(state[:,:3]-initial[:,:3],axis=1)>=env.cfg['drop_distance']
                    canonical={k:v[first].clone() for k,v in env.snapshot().items()}
            final=canonical['object_state'].cpu().numpy()
            error=angular_error(final[:,3:7],goals)
            for b in range(actual):
                episodes.append(dict(goal_degrees=angle,grasp_id=int(ids[b]),error_degrees=float(error[b]),
                    dropped=bool(path_dropped[b]),success=bool(error[b]<=5 and not path_dropped[b])))
            print(json.dumps(dict(split=a.split,goal=angle,grasps=min(start+B,len(source)),
                success=float(((error[:actual]<=5)&~path_dropped[:actual]).mean()))),flush=True)
    arrays={key:np.stack([r[key] for r in records]) for key in records[0]}
    np.savez_compressed(a.output/'counterfactuals.npz',**arrays)
    (a.output/'results.json').write_text(json.dumps(dict(split=a.split,seed=a.seed,episodes=episodes,
        states=len(records),candidates=A,selected_path_steps=50,branches_per_decision=A*a.search_iterations,
        search_iterations=a.search_iterations,action_scale=a.action_scale,
        path_policy='student' if student is not None else 'teacher',
        student_checkpoint=str(a.student_checkpoint) if student is not None else None,
        student_sha256=hashlib.sha256(a.student_checkpoint.read_bytes()).hexdigest() if student is not None else None,
        source_sha256=hashlib.sha256((a.output/'source.py').read_bytes()).hexdigest(),
        backend='native-isaacgym',bank_sha256=hashlib.sha256(a.bank.read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256(a.protocol.read_bytes()).hexdigest(),
        observation='Genuine pre-branch measured prefixes; causal history restoration',
        privilege=('Actual future quaternion and retention label corrective actions; student path actions use only the pre-query tactile/command prefix. '
            'Queries restore simulator state/caches, so collection success is not ordinary continuous deployment evidence.' if student is not None else
            'Actual future quaternion and retention select branches. Optimistic feasibility and training data only; not deployable success.')),indent=2)+'\n')
    env.close()
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
sys.stderr.flush()
os._exit(0)

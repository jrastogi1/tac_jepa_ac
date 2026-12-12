"""Prepare actual PPO handoffs, run physical MPC, or audit the original reward."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from train_mpc_scaffold import planner_worker, start_sim

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('handoffs','oracle','audit'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--handoffs',type=Path)
    p.add_argument('--envs',type=int,default=128)
    p.add_argument('--ticks',type=int,default=600)
    p.add_argument('--seed',type=int,default=4517)
    return p.parse_args()

def run(a,config,pipe=None):
    import hashlib
    import numpy as np
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.poise import Policy
    from jepa_tactile.reorientation.rotation_skill import observe,reward,target_quaternion
    from jepa_tactile.reorientation.tactile_ppo import quaternion_error

    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    device='cuda:0'
    env=ReorientationEnv(a.envs,config=config)
    lanes=torch.arange(env.n,device=device)
    tips=[env.hand.body_names.index(f'{finger}_link_3') for finger in ('index','middle','ring','thumb')]
    main=torch.load(ROOT/'runs/reorientation-bootstrap-v2/stable-grasps.pt',map_location=device,weights_only=True)
    extra=torch.load(ROOT/'runs/mpc-scaffold-grasps-8485189/stable-grasps.pt',map_location=device,weights_only=True)
    groups=json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())['grasp_groups']
    training=groups['train'] + list(range(len(main['base']),len(main['base'])+len(extra['base'])))
    bank={key:torch.cat((v,extra[key])) for key,v in main.items()}

    def reset(ids):
        env.restore_lanes(bank,torch.as_tensor(ids,device=device),lanes)
        for _ in range(10):
            env.command(env.targets,track_tactile=False)
        return env.object_state()

    def dump(name,data):
        path=a.output/name
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
        tmp.replace(path)
        print(name,str(data)[:500],flush=True)

    with torch.no_grad():
        if a.mode=='handoffs':
            checkpoint=ROOT/'runs/rotation-skill-8530369/qualified-90.pt'
            record=torch.load(checkpoint,map_location=device,weights_only=True)
            previous=torch.zeros(env.n,16,device=device)
            state=reset([training[0]]*env.n)
            model=Policy(observe(env,tips,previous,state,state[:,3:7]).shape[-1],0).to(device)
            model.load_state_dict(record['policy'])
            for split in ('train','validation'):
                if split=='train':
                    cases=[(int(g),s) for s in (-1,1) for g in rng.choice(training,192,replace=False)]
                else:
                    cases=[(g,s) for s in (-1,1) for g in groups[split] for _ in range(2)]
                captured=[]
                counts={str(s):dict(attempts=0,reached=0) for s in (-1,1)}
                for i in range(0,len(cases),env.n):
                    real=cases[i:i+env.n]
                    ids,sign=zip(*(real+[real[-1]]*(env.n-len(real))))
                    signs=torch.tensor(sign,device=device)
                    state=reset(ids)
                    origin,initial=state[:,:3].clone(),state[:,3:7].clone()
                    target=target_quaternion(initial,90*signs)
                    done=torch.zeros(env.n,dtype=torch.bool,device=device)
                    dwell=torch.zeros_like(lanes)
                    previous.zero_()
                    for tick in range(2,a.ticks+1,2):
                        action=model.actor(observe(env,tips,previous,state,target)).tanh()
                        command=env.targets+.20*action
                        dropped=torch.zeros_like(done)
                        for _ in range(2):
                            env.command(command,track_tactile=False)
                            state=env.object_state()
                            dropped|=(state[:,:3]-origin).norm(dim=-1)>=.10
                        previous=action
                        dwell=torch.where((quaternion_error(state[:,3:7],target)<=5)&~dropped,dwell+1,0)
                        hit=(dwell>=3)&~done
                        chosen=hit[:len(real)].nonzero().flatten()
                        if len(chosen):
                            snap=env.snapshot()
                            snap.update(origin=origin,initial_quat=initial,sign=signs,previous=previous,
                                        grasp=torch.tensor(ids,device=device),first_ticks=torch.full_like(lanes,tick))
                            captured.append({k:v[chosen].cpu() for k,v in snap.items()})
                        done|=hit|dropped
                        if done[:len(real)].all():
                            break
                    for g,s in real:
                        counts[str(s)]['attempts']+=1
                if not captured:
                    raise ValueError(f'No valid {split} handoffs')
                result={name:torch.cat([x[name] for x in captured]) for name in captured[0]}
                for s in (-1,1):
                    counts[str(s)]['reached']=int((result['sign']==s).sum())
                torch.save(result,a.output/f'{split}.pt')
                dump(f'{split}.json',dict(split=split,counts=counts,checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
        elif a.mode=='oracle':
            bank=torch.load(a.handoffs/'validation.pt',map_location=device,weights_only=True)
            assert set(bank['grasp'].tolist()).issubset(groups['validation'])
            outcomes=[]
            for i in range(0,len(bank['sign']),env.n):
                n=min(env.n,len(bank['sign'])-i)
                source=(lanes+i).clamp_max(len(bank['sign'])-1)
                env.restore_lanes(bank,source,lanes)
                env.base.copy_(env.targets)
                origin=bank['origin'][source]
                target=target_quaternion(bank['initial_quat'][source],180*bank['sign'][source])
                previous=torch.zeros(env.n,16,device=device)
                warm=torch.zeros(env.n,10,16,device=device)
                dropped=torch.zeros(env.n,dtype=torch.bool,device=device)
                first=torch.zeros_like(lanes)
                dwell=torch.zeros_like(lanes)
                closest=torch.full_like(first,180,dtype=torch.float32)
                for tick in range(0,a.ticks,2):
                    active=(~dropped & (lanes<n)).nonzero().flatten()
                    if not len(active):
                        break
                    snap={k:v[active].cpu().numpy() for k,v in env.snapshot().items()}
                    steps=min(10 if tick<12 else 5,(a.ticks-tick)//2)
                    pipe.send((snap,target[active].cpu().numpy(),origin[active].cpu().numpy(),
                               previous[active].cpu().numpy(),previous[active].cpu().numpy(),
                               warm[active].cpu().numpy(),[2]*steps,a.ticks-tick))
                    plan=pipe.recv()
                    if isinstance(plan,str):
                        raise RuntimeError(plan)
                    selected=torch.as_tensor(plan,device=device)
                    previous[active]=selected[:,0]
                    shift=selected[:,1:]
                    warm[active]=torch.cat((shift,selected[:,-1:].expand(-1,10-shift.shape[1],-1)),1)
                    for _ in range(2):
                        env.step(previous,track_tactile=False)
                        state=env.object_state()
                        dropped|=(state[:,:3]-origin).norm(dim=-1)>=.10
                    error=quaternion_error(state[:,3:7],target)
                    closest=torch.where(~dropped,torch.minimum(error,closest),closest)
                    dwell=torch.where((error<=5)&~dropped,dwell+1,0)
                    first=torch.where((first==0)&(dwell>=3),tick+2,first)
                    if tick%20==0:
                        print(f'tick={tick+2} batch={i} reached={int((first[:n]>0).sum())} drops={int(dropped[:n].sum())}',flush=True)
                for lane in range(n):
                    outcomes.append(dict(grasp=int(bank['grasp'][i+lane]),sign=int(bank['sign'][i+lane]),
                        first_leg_ticks=int(bank['first_ticks'][i+lane]),reach_tick=int(first[lane]),
                        closest=float(closest[lane]),terminal_error=float(error[lane]),drop=bool(dropped[lane]),
                        terminal=bool((error[lane]<=5)&~dropped[lane])))
                dump('oracle.json',dict(ticks=a.ticks,outcomes=outcomes))
        else:
            manifest=json.loads((ROOT/'runs/lewm-train-8505508/expert-manifest.json').read_text())
            candidates=[]
            for folder in manifest:
                for path in sorted((ROOT/folder).glob('episodes-*.npz')):
                    with np.load(path) as d:
                        for row in np.flatnonzero(d['success']&(abs(d['cases'][:,1])>=120)):
                            g,goal=d['cases'][row]
                            assert g in training
                            candidates.append((path,row,int(g),float(goal)))
            selected=[candidates[k] for k in rng.choice(len(candidates),240,replace=False)]
            results=[]
            for start in range(0,len(selected),env.n):
                batch=selected[start:start+env.n]
                padded=batch+[batch[-1]]*(env.n-len(batch))
                traj,original,features=[],[],[]
                for path,row,g,angle in padded:
                    with np.load(path) as d:
                        traj.append(d['states'][row])
                        original.append(d['initial'][row])
                        features.append(d['features'][row,0])
                recorded=torch.tensor(np.stack(traj),device=device)
                initial=torch.tensor(np.stack(original),device=device)
                angles=torch.tensor([x[3] for x in padded],device=device)
                target=target_quaternion(initial[:,3:7],angles)
                ids = torch.tensor([x[2] for x in padded],device=device)
                snapshot = {key:v[ids].clone() for key,v in bank.items()}
                initial_features = torch.tensor(np.stack(features),device=device)
                snapshot['joint_pos'] = initial_features[:,19:35]
                snapshot['joint_vel'] = initial_features[:,51:67]*10
                snapshot['object_state'] = initial
                snapshot['targets'] = initial_features[:,19:35]-initial_features[:,35:51]/3
                env.restore_lanes(snapshot,lanes,lanes)
                restored=env.object_state()
                reset_position_error=float((restored[:,:3]-initial[:,:3]).norm(dim=-1).max())
                reset_angle_error=float(quaternion_error(restored[:,3:7],initial[:,3:7]).max())
                passive=[]
                for _ in range(a.ticks):
                    env.command(env.targets,track_tactile=False)
                    passive.append(env.object_state())
                def score(states,origin,goal):
                    prev=quaternion_error(origin[:,3:7],goal)
                    streak=torch.zeros_like(lanes)
                    done=torch.zeros_like(lanes,dtype=torch.bool)
                    returns=torch.zeros_like(prev)
                    reversals=torch.zeros_like(lanes)
                    hit_once=torch.zeros_like(done)
                    dropped_once=torch.zeros_like(done)
                    raw_end=quaternion_error(states[:,-1,3:7],goal)
                    for step in range(states.shape[1]//2):
                        window=states[:,2*step:2*step+2]
                        error=quaternion_error(window[:,-1,3:7],goal)
                        drop=((window[:,:,:3]-origin[:,None,:3]).norm(dim=-1)>=.10).any(1)
                        streak=torch.where((error<=8)&~drop,streak+1,0)
                        hit=streak>=3
                        reversals+=(error>prev+.05)&~done
                        returns += .99**step * reward(prev,error,hit,drop) * ~done
                        hit_once|=hit&~done
                        dropped_once|=drop&~done
                        done|=hit|drop
                        prev=error
                    return returns,reversals,raw_end,hit_once,dropped_once
                expert,reverse,end,verified,_=score(recorded,initial,target)
                passive=torch.stack(passive,dim=1)
                hold,_,hold_end,_,_=score(passive[:,:50],initial,target)
                full_hold,_,full_end,full_reach,full_drop=score(passive,initial,target)
                for lane,(path,row,g,angle) in enumerate(batch):
                    results.append(dict(grasp=g,angle=angle,expert=float(expert[lane]),hold=float(hold[lane]),
                        regressive_decisions=int(reverse[lane]),expert_error=float(end[lane]),hold_error=float(hold_end[lane]),
                        expert_verified_by_50=bool(verified[lane]),hold_full=float(full_hold[lane]),
                        full_hold_verified=bool(full_reach[lane]),full_hold_dropped=bool(full_drop[lane]),full_hold_error=float(full_end[lane]),
                        reset_position_error_max_m=reset_position_error,reset_quaternion_error_max_deg=reset_angle_error))
            paired=[x for x in results if x['expert_verified_by_50'] and not x['full_hold_dropped'] and not x['full_hold_verified']]
            dump('reward-audit.json',dict(gamma=.99,expert_ticks=50,hold_ticks=a.ticks,rows=results,
                hold_outscores_expert=sum(x['hold']>x['expert'] for x in results),
                verified_expert_vs_safe_hold_pairs=len(paired),
                safe_full_hold_outscores_verified_expert=sum(x['hold_full']>x['expert'] for x in paired)))

if __name__=='__main__':
    a=arguments()
    a.output.mkdir(parents=True,exist_ok=False)
    config=json.loads((ROOT/'configs/reorientation-v1.json').read_text())
    process=None
    try:
        pipe=None
        if a.mode=='oracle':
            config.update(action_scale=.48,joint_residual_scale=.70)
            ctx=mp.get_context('spawn')
            pipe,other=ctx.Pipe()
            process=ctx.Process(target=planner_worker,args=(other,config,8,128,a.seed,6,True,True,8,True,True,True,True))
            process.start()
            other.close()
            if pipe.recv()!='ready':
                raise RuntimeError('Physical MPC did not initialize')
        app=start_sim()
        run(a,config,pipe)
        if process:
            pipe.send(None)
            process.join(10)
            if process.is_alive():
                process.terminate()
    except Exception:
        traceback.print_exc()
        if process and process.is_alive():
            process.terminate()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    os._exit(0)

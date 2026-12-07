"""Seed a directed graph from uninterrupted replay and independently checked edges."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

from common import ROOT, contacts, load_banks
sys.path.insert(0,str(ROOT/'scripts'))
from train_mpc_scaffold import start_sim

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--envs',type=int,default=128)
p.add_argument('--episodes',type=int,default=256)
p.add_argument('--seed',type=int,default=73311)
args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=False)
app=start_sim()

try:
    import numpy as np
    import torch
    from jepa_tactile.reorientation.env import ReorientationEnv
    from jepa_tactile.reorientation.tactile_ppo import quaternion_error, relative_rotvec

    torch.set_num_threads(2)
    rng=np.random.default_rng(args.seed)
    folders=json.loads((ROOT/'runs/lewm-train-8505508/expert-manifest.json').read_text())
    physics=json.loads((ROOT/folders[0]/'collection.json').read_text())['physics']
    env=ReorientationEnv(args.envs,config=physics,track_contact_points=True)
    bank,groups=load_banks(env.device)
    lanes=torch.arange(env.n,device=env.device)
    candidates=[[] for _ in range(8)]
    for folder in folders:
        meta=json.loads((ROOT/folder/'collection.json').read_text())
        assert meta['split']=='train' and meta['physics']==physics and meta['hold']==2
        for shard in sorted((ROOT/folder).glob('episodes-*.npz')):
            with np.load(shard) as f:
                cases=f['cases']
                assert set(cases[:,0]).issubset(groups['train'])
                for i,(grasp,angle) in enumerate(cases):
                    if abs(angle)>=15:
                        band=min(3,int(abs(angle)//45))
                        bucket=band+4*(angle>=0)
                        candidates[bucket].append((shard,i,int(grasp),float(angle)))
    chosen=[]
    for i,bucket in enumerate(candidates):
        count=args.episodes//8+int(i<args.episodes%8)
        chosen.extend(bucket[k] for k in rng.choice(len(bucket),count,replace=False))
    rng.shuffle(chosen)
    snapshots=[]
    segments=[]
    meta=[]
    span=5

    def snap(previous):
        active,force,points=contacts(env)
        margin=torch.minimum(env.hand.data.joint_pos[:,env.ids]-env.bounds[:,0],
                             env.bounds[:,1]-env.hand.data.joint_pos[:,env.ids])
        return dict(**env.snapshot(),contact_mask=active,force=force,contact_points=points,
                    joint_margin=margin,previous=previous.clone())

    with torch.no_grad():
        for start in range(0,len(chosen),env.n):
            selected=chosen[start:start+env.n]
            padded=selected+[selected[-1]]*(env.n-len(selected))
            trajectories=[]
            for path,idx,_,_ in padded:
                with np.load(path) as f:
                    trajectories.append(f['actions'][idx])
            commands=torch.tensor(np.stack(trajectories),device=env.device)
            assert commands.shape[1:]==(25,16)
            env.restore(bank,[g for _,_,g,_ in padded])
            pos=env.object_state()[:,:3].clone()
            q0=env.object_state()[:,3:7].clone()
            dropped=torch.zeros(env.n,device=env.device,dtype=torch.bool)
            prior=torch.zeros_like(commands[:,0])
            begins=snap(prior)
            for i in range(25):
                prior=commands[:,i]
                for _ in range(2):
                    env.step(prior)
                    dropped|=(env.object_state()[:,:3]-pos).norm(dim=-1)>=.10
                if (i+1)%span:
                    continue
                ends=snap(prior)
                keep=(~dropped & (lanes<len(selected))).nonzero().flatten()
                index=len(snapshots)
                snapshots.append({k:v[keep].cpu() for k,v in begins.items()})
                segments.append(dict(end={k:v[keep].cpu() for k,v in ends.items()},actions=commands[keep,i-span+1:i+1].cpu(),
                                     origin=pos[keep].cpu(),initial=q0[keep].cpu()))
                for lane in keep.tolist():
                    shard,row,grasp,angle=selected[lane]
                    meta.append(dict(trajectory=start+lane,grasp=grasp,angle=angle,step=i-span+1,
                                     source=str(shard.relative_to(ROOT)),source_row=row))
                begins=ends
            print(f'Replayed {start+len(selected)}/{len(chosen)} uninterrupted trajectories',flush=True)

        starts={k:torch.cat([data[k] for data in snapshots]) for k in snapshots[0]}
        end={k:torch.cat([data['end'][k] for data in segments]) for k in starts}
        actions=torch.cat([d['actions'] for d in segments])
        origins=torch.cat([d['origin'] for d in segments])
        initial=torch.cat([d['initial'] for d in segments])
        assert len(actions)==len(meta)>0
        errors=[]
        for start in range(0,len(actions),env.n):
            count=min(env.n,len(actions)-start)
            ids=(lanes+start).clamp_max(len(actions)-1).cpu()
            batch={k:x[ids].to(env.device) for k,x in starts.items()}
            env.restore(batch,warmup=0)
            env.history.copy_(batch['history'])
            drop=torch.zeros(env.n,device=env.device,dtype=torch.bool)
            origin=origins[ids].to(env.device)
            commands=actions[ids].to(env.device)
            for t in range(span):
                for _ in range(2):
                    env.step(commands[:,t])
                    drop|=(env.object_state()[:,:3]-origin).norm(dim=-1)>=.10
            predicted=snap(commands[:,-1])
            reference={k:x[ids].to(env.device) for k,x in end.items()}
            angle=quaternion_error(predicted['object_state'][:,3:7],reference['object_state'][:,3:7])
            position=(predicted['object_state'][:,:3]-reference['object_state'][:,:3]).norm(dim=-1)
            joint=(predicted['joint_pos']-reference['joint_pos']).square().mean(-1).sqrt()
            mismatch=(predicted['contact_mask']!=reference['contact_mask']).sum(-1)
            errors.append(torch.stack((angle,position,joint,mismatch,drop),dim=-1)[:count].cpu())
        errors=torch.cat(errors)
        accepted=(errors[:,0]<=5)&(errors[:,1]<=.005)&(errors[:,2]<=.08)&(errors[:,3]==0)&(errors[:,4]==0)
        rotation=relative_rotvec(initial,end['object_state'][:,3:7]).rad2deg()
        y=rotation[:,1]
        off_axis=rotation[:,(0,2)].norm(dim=-1)
        angular_bins={}
        for i,row in enumerate(meta):
            row['accepted']=bool(accepted[i])
            row['contact_switch']=bool((starts['contact_mask'][i]!=end['contact_mask'][i]).any())
            row['world_y_projection']=float(y[i])
            row['off_axis_deg']=float(off_axis[i])
            row['replay_errors']=errors[i].tolist()
            if not row['accepted'] or row['off_axis_deg']>15:
                continue
            bucket=str(int(round(row['world_y_projection']/5)*5))
            cell=angular_bins.setdefault(bucket,dict(endpoints=0,contacts={}))
            cell['endpoints']+=1
            key=''.join('1' if b else '0' for b in end['contact_mask'][i])
            cell['contacts'][key]=cell['contacts'].get(key,0)+1
        paths={}
        for i,row in enumerate(meta):
            paths.setdefault(row['trajectory'],[]).append((i,row))
        verified_goals={str(sign*m):0 for sign in (-1,1) for m in (90,120,150,180)}
        from jepa_tactile.reorientation.rotation_skill import target_quaternion
        for entries in paths.values():
            contiguous=0
            best={k:False for k in verified_goals}
            for i,row in entries:
                if not row['accepted'] or row['step']!=contiguous:
                    break
                for angle in best:
                    q=target_quaternion(initial[i:i+1],torch.tensor([float(angle)]))
                    best[angle]|=quaternion_error(end['object_state'][i:i+1,3:7],q).item()<=5
                contiguous+=span
            for angle in best:
                verified_goals[angle]+=int(best[angle])
        report=dict(scope='training-only seed graph; edge candidates from recorded MPC command replays',
                    trajectories=len(chosen),edge_candidates=len(meta),accepted=int(accepted.sum()),
                    contact_switch_edges=sum(row['contact_switch'] for row in meta),
                    accepted_contact_switch_edges=sum(row['contact_switch'] and row['accepted'] for row in meta),
                    signed_orientation_bins=angular_bins,verified_prefix_goal_counts=verified_goals,
                    error_columns=['angle_deg','position_m','joint_rms_rad','finger_mask_mismatch','drop'],
                    source_metadata=meta)
        (args.output/'graph.json').write_text(json.dumps(report,indent=2,allow_nan=False))
        torch.save(dict(starts=starts,ends=end,commands=actions,accepted=accepted,errors=errors,
                        origins=origins,initial_quaternions=initial),args.output/'snapshots.pt')
        print({k:v for k,v in report.items() if k not in ('source_metadata','signed_orientation_bins')},flush=True)
except Exception:
    traceback.print_exc()
    sys.stderr.flush()
    os._exit(1)
sys.stdout.flush()
os._exit(0)

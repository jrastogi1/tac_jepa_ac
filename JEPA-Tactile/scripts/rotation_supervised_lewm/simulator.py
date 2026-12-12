"""Matched-prefix counterfactuals and qualified closed-loop CEM."""
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from scripts.active_tactile_stage1.model import degrees, rotation
from scripts.active_tactile_stage1.stage1_paths import TEACHER
from scripts.progressive_masking_lewm.offline import atomic, deadline, read, sha
from scripts.progressive_masking_lewm.online import Simulation, evaluation_bank, save_episode, summarize
from scripts.tactile_gawm.sim import FrozenTeacher, goal_bank, requests, reset_scene
from .collect import observations
from .planner import Planner


def initialize(sim,axes,angles,seed):
    origin,_=reset_scene(sim.env,sim.vec,axes,angles,seed)
    sim.env.scene.write_data_to_sim()
    sim.env.sim.forward()
    previous=sim.unscale(sim.env.cur_targets,sim.env.hand_dof_lower_limits,sim.env.hand_dof_upper_limits)
    return origin,previous


@torch.inference_mode()
def counterfactual(model,out,seed,planner_factory=Planner,archive=False,
                   prefixes=(0,24,90,180),duplicate_hold=False,sim=None):
    """Reconstruct each batch of states sixteen times from identical action prefixes."""
    out.mkdir(parents=True,exist_ok=True)
    result_path=out/"ranking.json"
    if result_path.exists():
        return read(result_path)
    torch.cuda.set_device(0)
    own_sim=sim is None
    sim=Simulation(16,seed) if own_sim else sim
    env,vec=sim.env,sim.vec
    teacher=FrozenTeacher(TEACHER,require_original=False).to(env.device).eval()
    rows=[]
    for group,prefix in enumerate(prefixes):
        saved=out/f"batch-{group}.json"
        labels_path=out/f"labels-{group}.npz"
        if saved.exists() and (not archive or labels_path.exists()):
            rows.extend(read(saved))
            continue
        if deadline():
            raise SystemExit(75)
        group_seed=seed+group
        rng=np.random.default_rng(group_seed)
        axes,angles=goal_bank(rng,sim.n,"mixed")
        goal=rotation(requests(axes,angles,env.device))
        prefix_actions=[]
        plans=[]
        observed=[]
        expected=[]
        rotations=[]
        physical_failures=[]
        physical_excursions=[]
        frame0=None
        expert_actions=[]
        start=time.monotonic()
        for candidate in range(16):
            origin,previous=initialize(sim,axes,angles,group_seed)
            previous_q=origin
            alive=torch.ones(sim.n,device=env.device,dtype=torch.bool)
            if candidate==0:
                planner=planner_factory(model,sim.n,group_seed)
            for t in range(prefix):
                if candidate==0:
                    frame=observations(sim,previous,origin,previous_q,t)
                    planner.observe(frame,previous)
                    previous_q=frame["world"]
                    prefix_actions.append(teacher(vec.get_observations()["policy"]).clamp(-1,1))
                previous=prefix_actions[t]
                _,_,done,_=vec.step(previous)
                alive &= ~done.bool()
            state=(env.object_rot.clone(),env.object_pos.clone(),env.hand_dof_pos.clone(),env.hand_dof_vel.clone())
            if frame0 is None:
                frame0=state
                frame=observations(sim,previous,origin,previous_q,prefix)
                planner.observe(frame,previous)
                hold=previous.clone()
                _,risk=planner.plan(hold,goal)
                cem=planner.best_sequence
            matched=(degrees(rotation(state[0]),rotation(frame0[0]))<.3)
            matched &= (state[1]-frame0[1]).norm(dim=-1)<.001
            matched &= (state[2]-frame0[2]).abs().amax(-1)<.01
            matched &= (state[3]-frame0[3]).abs().amax(-1)<.2
            matched &= alive
            errors=[]
            excursions=[]
            failures=[]
            poses=[]
            def capture(err,award,saturation,tracking):
                errors.append(err.clone()/torch.pi)
                excursions.append((env.object_pos-env.start_pos).norm(dim=-1)/.1)
                failures.append(env.reset_terminated.clone())
                if archive:
                    poses.append(env.object_rot.clone())
            env.capture=capture
            commands=[]
            perturb=torch.as_tensor(rng.normal(0,.10 if candidate<9 else .25,(sim.n,4,16)),
                                     device=env.device,dtype=torch.float32).repeat_interleave(2,1)
            for t in range(8):
                if candidate==0 or (candidate==15 and duplicate_hold):
                    action=hold
                elif candidate==1:
                    action=teacher(vec.get_observations()["policy"]).clamp(-1,1)
                    expert_actions.append(action.clone())
                elif candidate==2:
                    action=cem[:,t]
                elif candidate<9:
                    action=expert_actions[t]+perturb[:,t]
                else:
                    action=hold+perturb[:,t]
                commands.append(action.clamp(-1,1))
                vec.step(commands[-1])
            env.capture=None
            sequence=torch.stack(commands,1)
            pred,_=planner.score(sequence[:,None],hold,goal)
            err=torch.stack(errors,1)
            exc=torch.stack(excursions,1)
            fail=torch.stack(failures,1)
            # Retain the last physical outcome after a lane terminates.
            active=~torch.cat((torch.zeros_like(fail[:,:1]),fail[:,:-1]),1).cummax(1).values
            last=active.sum(1).clamp_min(1)-1
            terminal=err.gather(1,last[:,None])[:,0]
            smooth=torch.diff(torch.cat((hold[:,None],sequence),1),dim=1).square().mean((1,2))
            true=terminal+.25*(err*active).sum(1)/active.sum(1).clamp_min(1)+4*fail.any(1)
            true+=2*((exc-.7)/.3).clamp_min(0).square().masked_fill(~active,0.).amax(1)+.02*smooth
            observed.append(torch.stack((true,matched.float(),fail.any(1).float(),terminal),1).cpu().numpy())
            expected.append(pred[:,0].cpu().numpy())
            plans.append(sequence.cpu().numpy())
            if archive:
                rotations.append(torch.stack(poses,1).cpu().numpy())
                physical_failures.append(fail.cpu().numpy())
                physical_excursions.append(exc.cpu().numpy())
        o=np.stack(observed,axis=1)
        if duplicate_hold:
            # A same-action repeat must agree on outcome as well as the
            # starting state. The duplicate does not participate in ranking.
            replayable=(o[:,0,1]>0)&(o[:,-1,1]>0)&(o[:,0,2]==o[:,-1,2])
            replayable &= abs(o[:,0,3]-o[:,-1,3])<1./180
            o[~replayable,:,1]=0
            o[:,-1,1]=0
        p=np.stack(expected,axis=1)
        commands=np.stack(plans,axis=1)
        batch=[]
        for i in range(sim.n):
            keep=o[i,:,1].astype(bool)
            if keep.sum()<4:
                continue
            ids=np.flatnonzero(keep)
            real=o[i,keep,0]
            predicted=p[i,keep]
            rho=spearmanr(real,predicted)[0] if np.ptp(real)>0 and np.ptp(predicted)>0 else 0.
            batch.append(dict(seed=group_seed,lane=i,prefix=prefix,spearman=float(rho),candidates=ids.tolist(),
                              actual_cost=real.tolist(),predicted_cost=predicted.tolist(),failure=o[i,keep,2].tolist(),
                              commands=commands[i,keep].tolist(),
                              selected=float(real[predicted.argmin()]),random=float(real.mean()),oracle=float(real.min()),
                              cem_risk=bool(risk[i]),elapsed=time.monotonic()-start))
        if archive:
            tmp=labels_path.with_suffix(".pending")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream,latent=planner.z.cpu().numpy(),prior=planner.prior.cpu().numpy(),
                    valid=planner.valid.cpu().numpy(),action=commands,orientation=np.stack(rotations,axis=1),
                    failure=np.stack(physical_failures,axis=1),excursion=np.stack(physical_excursions,axis=1),
                    matched=o[...,1].astype(bool),
                    cost=o[...,0],predicted=p,goal=goal.cpu().numpy(),
                    estimated_reset=planner.initial_pose.cpu().numpy())
            tmp.replace(labels_path)
        atomic(saved,batch)
        rows.extend(batch)
    report=dict(n=len(rows),attempted=16*len(prefixes),duplicate_hold=duplicate_hold,matched_candidates=sum(len(r["candidates"]) for r in rows),
                median_spearman=float(np.median([r["spearman"] for r in rows])) if rows else None,
                selected=float(np.mean([r["selected"] for r in rows])) if rows else None,
                random=float(np.mean([r["random"] for r in rows])) if rows else None,
                oracle=float(np.mean([r["oracle"] for r in rows])) if rows else None,rows=rows)
    atomic(result_path,report)
    if own_sim:
        sim.env.close()
    return report


@torch.inference_mode()
def closed_loop(model,out,bank,seed,*,ticks=600,record=False,population=256,iterations=4,planner_factory=Planner,sim=None):
    result=out/"summary.json"
    if result.exists():
        return read(result)
    out.mkdir(parents=True,exist_ok=True)
    own_sim=sim is None
    sim=Simulation(8,seed) if own_sim else sim
    env,vec=sim.env,sim.vec
    rows,replay=[],[]
    for start in range(0,len(bank),sim.n):
        if deadline():
            raise SystemExit(75)
        marker=out/f"batch-{start:05}.json"
        if marker.exists():
            old=read(marker)
            rows.extend(old["rows"])
            replay.extend(old["replay"])
            continue
        group=bank[start:start+sim.n]
        padded=group+[group[-1]]*(sim.n-len(group))
        axes,angles=zip(*[(r["axis"],r["angle"]) for r in padded])
        origin,previous=initialize(sim,np.array(axes),np.array(angles),seed+start)
        goal=rotation(requests(axes,angles,env.device))
        previous_q=origin
        planner=planner_factory(model,sim.n,seed+start,population,min(32,population//2),iterations)
        active=torch.arange(sim.n,device=env.device)<len(group)
        frames=[]
        videos=[]
        saved=[{} for _ in group]
        begin=time.monotonic()
        def capture(error,award,saturation,tracking):
            limit=(env.object_pos-env.start_pos).norm(dim=-1)
            frames.append(torch.stack((error,award,env.reset_terminated,limit>=.1,active),1))
        env.capture=capture
        risk_events=0
        for tick in range(ticks):
            frame=observations(sim,previous,origin,previous_q,tick)
            planner.observe(frame,previous)
            action,risk=planner.plan(previous,goal)
            risk_events+=int((risk & active).sum())
            if start==0 and tick%3==0 and bool(active[0]):
                videos.append(torch.cat((frame["rgb"][0,0],frame["rgb"][0,1]),1).cpu().numpy())
            previous_q=frame["world"]
            keep=active.cpu().numpy()
            _,_,done,_=vec.step(action)
            if record:
                frame.update(action=action,terminal=done.bool(),drop=env.reset_terminated.clone(),
                             reset=torch.full_like(active,tick==0))
                for key,value in frame.items():
                    x=value.cpu().numpy()
                    for i in np.flatnonzero(keep):
                        saved[i].setdefault(key,[]).append(x[i].copy())
            previous=action
            active &= ~done.bool()
            if not active.any():
                break
        env.capture=None
        data=torch.stack(frames).cpu().numpy()
        batch_rows,batch_replay=[],[]
        for i,spec in enumerate(group):
            hist=data[:,i][data[:,i,4].astype(bool)]
            error=np.rad2deg(hist[:,0])
            hit=(error<=5)&~hist[:,2].astype(bool)
            strict=len(hit)>=3 and bool(np.convolve(hit,np.ones(3),"valid").max()>=3)
            batch_rows.append(dict(**spec,seed=seed+start,lane=i,decisions=len(hist),
                                   terminal=bool(len(hist)==600 and hit[-1]),strict=strict,verified=bool(hist[:,1].any()),
                                   drop=bool(hist[-1,2]),excursion=bool(hist[:,3].any()),final_error=float(error[-1]),
                                   minimum_error=float(error.min()),risk_events=risk_events,seconds=time.monotonic()-begin))
            if record:
                path=out/f"episode-{start+i:05}.npz"
                size=save_episode(path,saved[i])
                batch_replay.append(dict(path=str(path),frames=len(hist),bytes=size,sha256=sha(path),episode=start+i,
                                         reset_seed=seed+start,drop=bool(hist[-1,2])))
        if videos:
            from PIL import Image
            first,*rest=[Image.fromarray(v) for v in videos]
            first.save(out/"trajectory.gif",save_all=True,append_images=rest,duration=100,loop=0)
        atomic(marker,dict(rows=batch_rows,replay=batch_replay))
        rows.extend(batch_rows)
        replay.extend(batch_replay)
    summary=summarize(rows)
    atomic(out/"replay.json",replay)
    atomic(result,summary)
    if own_sim:
        sim.env.close()
    return summary


def development_bank():
    return evaluation_bank(833120001,64)


def locked_bank():
    rng=np.random.default_rng(839960000)
    return [dict(axis=a.tolist(),angle=float(x),kind=kind)
            for kind,n in (("mixed",512),("half-turn",256)) for a,x in zip(*goal_bank(rng,n,kind))]

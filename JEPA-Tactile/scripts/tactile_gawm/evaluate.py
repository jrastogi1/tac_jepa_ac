"""Matched deterministic tactile proposal and single-decision MPC evaluation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sim import TICKS, Contact, atomic, goal_bank, launch, labels, permitted_diagnostics, requests, reset_scene, sim
from jepa_tactile.tactile_gawm.model import Proposal,quaternion_matrix,distance,matrix
from jepa_tactile.tactile_gawm.planning import Search,optimize
from scripts.tactile_gawm.train import load_world

THRESHOLDS=(45.,30.,20.,15.,10.,7.5,5.)


def bank(a):
    rng=np.random.default_rng(a.seed)
    if a.cohort=="world-y":
        degrees=np.repeat(np.arange(-175,181,5),a.trials//72)
        axis=np.tile([0.,1.,0.],(len(degrees),1))
        return axis,degrees
    return goal_bank(rng,a.trials,a.cohort)


def run(a):
    torch.set_num_threads(2)
    world=load_world(a.world,"cuda")
    ensemble=[load_world(path,"cuda") for path in a.ensemble]
    for member in ensemble:
        for name,param in world.state_dict().items():
            if name.startswith(("link.","sensor.","global_touch.","command.","gru.","belief.")):
                torch.testing.assert_close(param,member.state_dict()[name],rtol=0,atol=0)
    proposal=Proposal().cuda().eval()
    payload=torch.load(a.proposal,map_location="cuda",weights_only=True)
    if Path(payload["source_world"]).resolve()!=a.world.resolve():
        raise ValueError("Motor proposal is fitted to a different world model")
    proposal.load_state_dict(payload["model"])
    residual=None
    if a.residual:
        from residual_ppo import actor_features
        from jepa_tactile.tactile_gawm.model import mlp
        saved=torch.load(a.residual,map_location="cuda",weights_only=True)
        if Path(saved["world"]).resolve()!=a.world.resolve() or Path(saved["proposal"]).resolve()!=a.proposal.resolve():
            raise ValueError("Residual checkpoint has different frozen proposal provenance")
        residual=mlp(243,128,128,16,activation=torch.nn.ELU).cuda().eval()
        residual.load_state_dict(saved["motor"])
    axes,degrees=bank(a)
    if len(degrees)!=a.trials:
        raise ValueError("Invalid trial count")
    n=min(a.lanes,a.trials)
    env,vec=sim(n,a.seed,True,TICKS,geometry=a.geometry)
    sensor=Contact(env,{"F6"},corrected_centroid=True)
    setting=Search(a.horizon,a.candidates,a.iterations,kind=a.variant)
    rows=[]
    a.output.mkdir(parents=True,exist_ok=True)
    histories=[]
    stage_config=dict(world=str(a.world),proposal=str(a.proposal),residual=str(a.residual),
         cohort=a.cohort, seed=a.seed, trials=a.trials, shift=a.shift, lanes=n, geometry=a.geometry,
         search=dict(kind=a.variant,horizon=a.horizon,candidates=a.candidates,iterations=a.iterations),
         ensemble=list(map(str,a.ensemble)))
    config_file=a.output/"manifest.json"
    if config_file.exists() and json.loads(config_file.read_text())!=stage_config:
        raise ValueError("Evaluation resume differs from its existing manifest")
    atomic(config_file,stage_config)
    shifted=False
    for start in range(0,len(degrees),n):
        row_file=a.output/f"episodes-{start:05d}.json"
        if row_file.is_file():
            completed=json.loads(row_file.read_text())
            if len(completed["episodes"])!=min(n,len(degrees)-start):
                raise ValueError(f"Wrong completed rollout count in {row_file}")
            rows.extend(completed["episodes"])
            continue
        count=min(n,len(degrees)-start)
        axis=axes[start:start+count]
        deg=degrees[start:start+count]
        if count<n:
            axis=np.concatenate((axis,np.repeat(axis[-1:],n-count,0)))
            deg=np.concatenate((deg,np.repeat(deg[-1:],n-count)))
        physical_seed=a.seed+start
        origin,position=reset_scene(env,vec,axis,deg,physical_seed)
        physics=env.object.root_physx_view
        if a.shift in ("mass","friction"):
            if not shifted:
                shifted=True
                ids=torch.arange(n,device="cpu")
                if a.shift=="mass":
                    physics.set_masses(physics.get_masses()*1.10,ids)
                    physics.set_inertias(physics.get_inertias()*1.10,ids)
                else:
                    material=physics.get_material_properties()
                    material[...,:2] *= .85
                    physics.set_material_properties(material,ids)
        goal=quaternion_matrix(requests(axis,deg,env.device))
        device=env.device
        alive=torch.arange(n,device=device)<count
        previous=torch.zeros(n,16,device=device)
        h,z_ctx,warm=None,None,None
        delayed=None
        applied=previous.clone()
        old=previous[:,None].expand(-1,3,-1).clone()
        rng=torch.Generator(device=device).manual_seed(180000+physical_seed)
        frames=[]
        commands=[]
        predicted=[]
        selected=getattr(a,"video_lane",None)
        video=None
        if selected is not None and start<=selected<start+count:
            from scripts.tactile_gawm.rollout_video import PoseCapture
            video=PoseCapture(env,selected-start)
        def capture(error,award,_,__):
            if video is not None:
                video.frame(error,alive)
            excursion=(env.object_pos-position).norm(dim=-1)
            frames.append(torch.cat((error[:,None],excursion[:,None],alive[:,None],
                          env.reset_terminated[:,None],labels(env,origin,position)[:,:6],
                          env.object_angvel),-1).detach().cpu().numpy())
        env.capture=capture
        with torch.inference_mode():
            for t in range(TICKS):
                if not bool(alive.any()):
                    break
                touch=sensor.sample()["F6"]
                if t==0:
                    touch.zero_()
                spatial=touch.reshape(n,16,9,4)
                if a.shift=="gain":
                    spatial[...,:3]*=1.15
                elif a.shift=="dropout":
                    spatial[:,4:8]=0
                elif a.shift=="noise":
                    noise=torch.randn((n,16,9,3),device=device,generator=rng)*.003
                    spatial[...,:3]+=noise*spatial[...,3:4]
                elif a.shift=="delay":
                    new=touch
                    touch=torch.zeros_like(touch) if delayed is None else delayed
                    delayed=new
                extra=(permitted_diagnostics(env,origin)[:,None] if world.information not in ("strict","slots-zero") else None)
                z,h=world.observe(touch[:,None],previous[:,None],h,extra=extra)
                z_ctx=z.expand(-1,3,-1) if z_ctx is None else torch.cat((z_ctx[:,1:],z),1)
                state=world.physical(z_ctx[:,-2],z_ctx[:,-1])
                elapsed=previous.new_full((n,1),t/TICKS)
                if a.variant=="P0":
                    action=proposal(z[:,0],state,goal,previous,elapsed)
                else:
                    action,warm,_=optimize(world,proposal,z_ctx,old,goal,elapsed,rng,setting,warm,ensemble=ensemble)
                if residual is not None:
                    if a.variant!="P0":
                        raise ValueError("Residual plus MPC requires a validated residual proposal planner")
                    correction=residual(actor_features(z[:,0],state,goal,previous,elapsed,action))
                    action=(action+saved["bound"]*correction.tanh()).clamp(-1,1)
                commands.append(action.cpu().numpy())
                predicted.append(state[:,:6].cpu().numpy())
                applied=(.85*action+.15*applied) if a.shift=="actuator" else action
                _,_,done,_=vec.step(applied)
                alive=alive&~done.bool()
                previous=action
                old=torch.cat((old[:,1:],previous[:,None]),1)
        env.capture=None
        trace=np.stack(frames)
        for i in range(count):
            valid=trace[:,i,2].astype(bool)
            e=np.rad2deg(trace[valid,i,0])
            fell=bool(trace[valid,i,3].any())
            stay=not fell and len(e)==TICKS
            scores={}
            for angle in THRESHOLDS:
                good=(e<=angle)&~trace[valid,i,3].astype(bool)
                ix=np.flatnonzero(good)
                runs=np.split(ix,np.flatnonzero(np.diff(ix)!=1)+1)
                longest=max(map(len,runs))
                first=next((int(seg[2])+1 for seg in runs if len(seg)>=3),None)
                scores[str(angle)]=dict(terminal=bool(stay and good[-1]),strict=longest>=3,
                                        dwell=longest,first_strict=first)
            rr=matrix(torch.from_numpy(trace[valid,i,4:10]))
            identity=torch.eye(3).view(1,3,3)
            full=torch.cat((identity,rr),0)
            increments=distance(full[1:], full[:-1])
            path=float(increments.sum().rad2deg())
            d=full[1:]@full[:-1].transpose(-2,-1)
            vectors=torch.stack((d[:,2,1]-d[:,1,2], d[:,0,2]-d[:,2,0], d[:,1,0]-d[:,0,1]),-1)
            signed=float((torch.nn.functional.normalize(vectors,dim=-1)@torch.as_tensor(axis[i],dtype=torch.float)
                          *increments).sum().rad2deg())
            entered=np.flatnonzero(e<=5)
            drift=float(e[entered[0]:].max()-e[entered[0]]) if len(entered) else None
            rows.append(dict(reset_seed=physical_seed,lane=i,axis=axis[i].tolist(),target_angle_deg=float(deg[i]),
                            terminal=scores["5.0"]["terminal"],strict=scores["5.0"]["strict"],drop=fell,
                            dwell=scores["5.0"]["dwell"],thresholds=scores,retained=stay,
                            final_deg=float(e[-1]),min_deg=float(e.min()),path_deg=path,
                            net_deg=float(distance(identity,rr[-1:])[0].rad2deg()),
                            final_progress=float(1-e[-1]/abs(deg[i])) if abs(deg[i])>=5 else None,
                            excursion=float(trace[valid,i,1].max()),signed_axis_deg=signed,post_acquisition_drift_deg=drift))
        tmp=a.output/f"rollout-{start:05d}.pending"
        with tmp.open("wb") as stream:
            np.savez_compressed(stream,trace=trace[:,:count],actions=np.asarray(commands)[:,:count],
                                belief_rotation=np.asarray(predicted)[:,:count],axis=axis[:count],angle=deg[:count])
        tmp.replace(tmp.with_suffix(".npz"))
        if video is not None:
            video.save(a.output/"video-poses.npz",rows[len(rows)-count+selected-start])
        atomic(row_file,dict(episodes=rows[-count:]))
    atomic(a.output/"complete.json",dict(n=len(rows),checkpoint=str(a.proposal),world=str(a.world),seed=a.seed,
          cohort=a.cohort,variant=a.variant,shift=a.shift,geometry=a.geometry,information=world.information,terminal=sum(r["terminal"] for r in rows),
          strict=sum(r["strict"] for r in rows),drops=sum(r["drop"] for r in rows),episodes=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world",required=True,type=Path)
    p.add_argument("--proposal",required=True,type=Path)
    p.add_argument("--residual",type=Path)
    p.add_argument("--ensemble",type=Path,nargs="*",default=[])
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--cohort",default="mixed")
    p.add_argument("--geometry",default="stock")
    p.add_argument("--shift",choices=("clean","gain","dropout","noise","delay","mass","friction","actuator"),default="clean")
    p.add_argument("--variant",choices=("P0","P1","P2","P3"),default="P0")
    p.add_argument("--trials",type=int,required=True)
    p.add_argument("--seed",type=int,default=369100)
    p.add_argument("--video-lane",type=int)
    p.add_argument("--lanes",type=int,default=16)
    p.add_argument("--horizon",type=int,default=10)
    p.add_argument("--candidates",type=int,default=128)
    p.add_argument("--iterations",type=int,default=4)
    launch(run,p.parse_args())

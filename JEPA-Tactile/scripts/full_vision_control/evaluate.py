"""Matched fixed-goal evaluation, delegated to independent simulator jobs."""
from pathlib import Path
import numpy as np
import torch

from scripts.active_tactile_stage1.model import degrees,rotation
from scripts.progressive_masking_lewm.offline import atomic,read
from scripts.progressive_masking_lewm.online import summarize
from .live import Live
from .ppo import Policy


def bank(seed,counts):
    from scripts.tactile_gawm.sim import goal_bank
    rng=np.random.default_rng(seed)
    result=[]
    for kind,n in zip(("mixed","half-turn","haar","hold"),counts):
        axes,angles=goal_bank(rng,n,kind)
        result.extend(dict(kind=kind,axis=a.tolist(),angle=float(x)) for a,x in zip(axes,angles))
    return result


@torch.no_grad()
def evaluate_bank(live,policy,goals,seed,ticks=600,privileged=False,video=None):
    from scripts.tactile_gawm.sim import requests
    rows=[]
    for offset in range(0,len(goals),live.n):
        g=goals[offset:offset+live.n]
        n=len(g)
        gs=g+[g[-1]]*(live.n-n)
        axes=np.array([a["axis"] for a in gs])
        angles=np.array([a["angle"] for a in gs])
        request=(torch.tensor(axes,device="cuda",dtype=torch.float32),torch.tensor(angles,device="cuda",dtype=torch.float32).deg2rad())
        obs=live.reset(seed+offset,request)
        q0=rotation(live.env.object_rot.clone())
        before=q0.clone()
        current=q0.clone()
        g_rot=rotation(requests(axes, angles, "cuda"))
        active=torch.arange(live.n,device="cuda")<n
        frames=[]
        errors=[]
        active_errors=[]
        contact_errors=[]
        last_contact=None
        initial=[]
        frames_video=[]
        if not privileged:
            swapped=live.goal.roll(1,0)
            a=policy.distribution(obs[0]).loc
            b=policy.distribution(live.actor(obs[0][:,:176],swapped,obs[0][:,-1:])).loc
            goal_response=(a-b).square().mean(-1).sqrt().cpu().tolist()
        else:
            goal_response=[None]*live.n
        goal_table=None
        if not privileged and getattr(live,"objective",None) is not None and offset==0:
            from scripts.reorientation_diagnostics.probe import columns
            h_axes=np.array([[1,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],[1,0,0]],float)
            h_angles=[0,90,90,90,90,90,90,180]
            goals6=columns(rotation(requests(h_axes,h_angles,"cuda")))
            diffs=[]
            base=policy.distribution(obs[0])
            for goal6 in goals6:
                alt=policy.distribution(live.actor(obs[0][:,:176],goal6.expand(live.n,-1),obs[0][:,-1:]))
                diffs.append(dict(mean_action_rms=float((alt.loc-base.loc).square().mean().sqrt()),
                                  mean_log_probability_change=float((alt.log_prob(base.loc)-base.log_prob(base.loc)).sum(-1).mean())))
            goal_table=diffs
        def capture(error,award,saturation,tracking):
            nonlocal before,current
            current=rotation(live.env.object_rot)
            frames.append(torch.stack((error.rad2deg(),award,live.env.reset_terminated,
                       (live.env.object_pos-live.env.start_pos).norm(dim=-1),active,
                       degrees(current,before),degrees(current,q0),action.clamp(-1,1).abs().mean(-1)),-1)[:n])
            if getattr(live,"objective",None) is not None:
                frames[-1]=torch.cat((frames[-1],live.objective.parts[:n]),-1)
            before=current
        live.env.capture=capture
        for t in range(ticks):
            touch_change=None
            if getattr(live,"objective",None) is not None:
                contacts=(live.raw_tactile!=0).reshape(live.n,-1,6).any(-1)
                if last_contact is not None:
                    touch_change=(contacts!=last_contact).any(-1)
                last_contact=contacts
            if not privileged and (t<=16 or t%32==0):
                current_errors=live.diagnostic()[:n]
                errors.append(current_errors[active[:n]])
                if touch_change is not None:
                    contact_errors.append(current_errors[(active&touch_change)[:n]])
                    delta=degrees(rotation(live.env.object_rot),rotation(live.previous_world))
                    active_errors.append(current_errors[(active&(delta>3))[:n]])
            if video and offset==0 and t%5==0:
                frames_video.append(torch.cat((live.rgb[0,0],live.rgb[0,1]),1).cpu().numpy())
            action=policy(live.native) if privileged else policy.distribution(obs[0]).loc
            if t==0:
                initial=degrees(g_rot,torch.eye(3,device="cuda")).cpu().tolist()
            obs,_,done=live.advance(action)
            active &= ~done
            if not active.any():
                break
        live.env.capture=None
        data=torch.stack(frames).cpu().numpy()
        for lane,spec in enumerate(g):
            d=data[:,lane][data[:,lane,4].astype(bool)]
            err,award,drop,excursion,_,path,accum,actions=d[:,:8].T
            reached=(err<=5.00001)&~drop.astype(bool)
            timing=np.flatnonzero(reached)
            rows.append(dict(**spec,reset_seed=seed+offset,lane=lane,ticks=len(d),
                        terminal=bool(len(d)==600 and reached[-1]),strict=bool(reached.any()),
                        verified=bool(award.any()),drop=bool(drop[-1]),excursion=bool((excursion>=.1).any()),
                        final_error=float(err[-1]),minimum_error=float(err.min()),progress=float(initial[lane]-err[-1]),
                        first_reach=int(timing[0]+1) if len(timing) else None,actual_rotation=float(accum[-1]),
                        path_length=float(path.sum()),mean_action=float(actions.mean()),goal_response=goal_response[lane]))
            if d.shape[1]>8:
                acq=np.flatnonzero((err<np.rad2deg(.4))&~drop.astype(bool))
                rows[-1].update(reward_components=d[:,8:].sum(0).tolist(),acquisition=bool(len(acq)),
                                first_acquisition=int(acq[0]+1) if len(acq) else None,
                                bonus_events=int((d[:,9]>0).sum()))
        if goal_table is not None and video:
            atomic(video.with_suffix(".goals.json"),dict(goals=["hold","+X90","-X90","+Y90","-Y90","+Z90","-Z90","X180"],
                                                        differences=goal_table))
        if frames_video:
            from PIL import Image
            images=[Image.fromarray(x) for x in frames_video]
            images[0].save(video,save_all=True,append_images=images[1:],loop=0,duration=167)
        if offset==0 and errors and video:
            x=torch.cat(errors)
            fields=["absolute_deg","geometry_deg","accumulated_deg","position_mm"]
            if x.shape[-1]==5:
                fields.append("incremental_deg")
            report=dict(n=len(x),fields=fields,median=x.median(0).values.tolist(),rmse=x.square().mean(0).sqrt().tolist())
            for name,subset in (("active_motion",active_errors),("contact_transition",contact_errors)):
                if subset:
                    values=torch.cat(subset)
                    report[name]=dict(n=len(values),median=values.median(0).values.tolist()) if len(values) else dict(n=0,median=None)
            atomic(video.with_suffix(".physical.json"),report)
    return dict(rows=rows,summary=summarize(rows),ticks=ticks)


def quick(live,policy,seed,n):
    return evaluate_bank(live,policy,bank(seed,(n//2,n//4,n//4,0)),seed,ticks=96)


def run(args,encoder):
    from scripts.tactile_gawm.sim import FrozenTeacher, TEACHER
    out=args.output
    n=32
    live=Live(n,39047,encoder)
    if args.mode=="development":
        dest=out/"development"
        dest.mkdir(exist_ok=True)
        goals=bank(821931,(128,64,64,32))
        for step in [0,*range(20,args.end+1,20)]:
            temp=dest/f"update-{step:04}.json"
            if temp.exists():
                continue
            torch.manual_seed(381984)
            policy=Policy().cuda().eval()
            path=out/"checkpoints"/f"update-{step:04}.pt"
            if step:
                policy.load_state_dict(torch.load(path,map_location="cuda",weights_only=True)["policy"])
            result=evaluate_bank(live,policy,goals,821931,video=dest/f"update-{step:04}.gif")
            atomic(temp,result)
            print(f"development update {step}",flush=True)
        atomic(out/f"stage-{args.end}-evaluated.json",dict(end=args.end))
        return
    dest=out/"locked"
    dest.mkdir(exist_ok=True)
    goals=bank(911780,(512,256,512,128))
    if args.mode=="privileged":
        policy=FrozenTeacher(TEACHER,require_original=False).cuda().eval()
        assert policy.metadata["completed"]==20250
        name="privileged"
    else:
        selected=read(out/"selected.json")["update"]
        path=out/"checkpoints"/f"update-{selected:04}.pt"
        policy=Policy().cuda().eval()
        policy.load_state_dict(torch.load(path,map_location="cuda",weights_only=True)["policy"])
        name="selected"
    result=evaluate_bank(live,policy,goals,911780,privileged=args.mode=="privileged",video=dest/f"{name}.gif")
    atomic(dest/f"{name}.json",result)

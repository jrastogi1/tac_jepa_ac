"""Record complete stock-cube trajectories and separate actual from expert commands."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sim import TEACHER, TICKS, Contact, FrozenTeacher, atomic, goal_bank, labels, launch, multiply, quat_conj, reset_scene, sim

QUOTAS={"general":3500,"large":2000,"small":1500,"successive":1000,"perturbed":1500,"probe":500}


def collect(a):
    torch.set_num_threads(2)
    teacher=FrozenTeacher(a.teacher,require_original=False).cuda().eval()
    assert teacher.metadata["completed"]==20250
    world=proposal=None
    if a.online_world:
        from train import load_world
        from jepa_tactile.tactile_gawm.model import Proposal, quaternion_matrix
        from jepa_tactile.tactile_gawm.planning import Search, optimize
        world=load_world(a.online_world,"cuda")
        if world.information!="strict":
            raise ValueError("Online learning requires a strict world model")
        proposal=Proposal().cuda().eval()
        payload=torch.load(a.online_proposal,map_location="cuda",weights_only=True)
        if Path(payload["source_world"]).resolve()!=a.online_world.resolve():
            raise ValueError("Online proposal and model disagree")
        proposal.load_state_dict(payload["model"])
        search=Search(candidates=32,iterations=2)
    n=a.envs
    env,vec=sim(n,a.seed,True,TICKS)
    sensor=Contact(env,{"F6"},corrected_centroid=True)
    output=a.output
    output.mkdir(parents=True,exist_ok=True)
    cursor=0
    summary=[]
    quotas={"general":n*200} if world else QUOTAS
    collected=0
    for condition,quota in quotas.items():
        if a.smoke:
            quota=min(quota,n)
        for start in range(0,quota,n):
            if world and collected>=a.online_decisions:
                break
            count=min(quota-start,n)
            seed=a.seed+cursor
            path=output/f"{condition}-{seed}.npz"
            meta=path.with_suffix(".json")
            cursor+=1
            if path.is_file() and meta.is_file():
                saved=json.loads(meta.read_text())
                if (saved["episodes"],saved["seed"],saved["condition"])!=(count,seed,condition):
                    raise ValueError(f"Incompatible existing shard {path}")
                summary.append(saved)
                collected+=saved["transitions"]
                continue
            rng=np.random.default_rng(seed)
            axes,angles=goal_bank(rng,n,condition)
            origin,position=reset_scene(env,vec,axes,angles,seed,condition=="successive")
            alive=torch.arange(n,device=env.device)<count
            previous=torch.zeros(n,16,device=env.device)
            noise=torch.as_tensor(rng.choice([-1,1],size=(n,16))
                                  *rng.choice([.025,.05,.10,.20],size=(n,1)),device=env.device,dtype=torch.float)
            onset=torch.as_tensor(rng.integers(15,500,size=n),device=env.device)
            end=onset+torch.as_tensor(rng.choice([1,3,5,10],size=n),device=env.device)
            h=z_ctx=warm=None
            policy_rng=torch.Generator(device=env.device).manual_seed(seed+10013)
            plans=learner_count=teacher_count=0
            if world:
                goal=quaternion_matrix(multiply(env.goal_rot,quat_conj(origin)))
                prev_hist=previous[:,None].expand(-1,3,-1).clone()
                mix=torch.rand(n,device=env.device,generator=policy_rng)
                use_planner=(mix<.60)&(torch.arange(n,device=env.device)%16==0)
                planner_lanes=torch.nonzero(use_planner).flatten()
            channels={"touch":np.empty((TICKS,n,576),np.float16),
                      "previous":np.empty((TICKS,n,16),np.float16),"teacher":np.empty((TICKS,n,16),np.float16),
                      "action":np.empty((TICKS,n,16),np.float16),"goal":np.empty((TICKS,n,4),np.float32),
                      "state":np.empty((TICKS,n,47),np.float32),"privileged":np.empty((TICKS,n,146),np.float32),
                      "alive":np.empty((TICKS,n),bool),"termination":np.empty((TICKS,n),bool),
                      "truncation":np.empty((TICKS,n),bool),"after":np.empty((TICKS,n,47),np.float32),
                      "reward":np.empty((TICKS,n,6),np.float32)}
            initial_q=origin[:count].cpu().numpy()
            initial_pos=position[:count].cpu().numpy()
            initial_joint=env.hand_dof_pos[:count].cpu().numpy()
            quantization=0.
            from task_math import reward_parts
            def capture(error,award,_,__):
                channels["after"][tick]=labels(env,origin,position).cpu().numpy()
                channels["termination"][tick]=env.reset_terminated.cpu().numpy()
                channels["truncation"][tick]=env.reset_time_outs.cpu().numpy()
                dist=(env.object_pos-env.in_hand_pos).norm(dim=-1)
                channels["reward"][tick]=reward_parts(error,dist,env.actions,env.object_angvel,env.tolerance,award).cpu().numpy()
            env.capture=capture
            with torch.inference_mode():
                for tick in range(TICKS):
                    obs=vec.get_observations()["policy"]
                    touch=sensor.sample()["F6"]
                    if tick==0:
                        touch.zero_()
                    action=teacher(obs)
                    actual=action.clamp(-1,1)
                    if world:
                        z,h=world.observe(touch[:,None],previous[:,None],h)
                        z_ctx=z.expand(-1,3,-1) if z_ctx is None else torch.cat((z_ctx[:,1:],z),1)
                        estimated=world.physical(z_ctx[:,-2],z_ctx[:,-1])
                        elapsed=previous.new_full((n,1),tick/TICKS)
                        learner=proposal(z[:,0],estimated,goal,previous,elapsed)
                        if len(planner_lanes):
                            take=planner_lanes
                            choice,warm,_=optimize(world,proposal,z_ctx[take],prev_hist[take],
                                                    goal[take],elapsed[take],policy_rng,search,warm)
                            learner[take]=choice
                        if a.online_phase=="dagger":
                            fraction=collected/max(a.online_decisions,1)
                            prob=.5 if fraction<.25 else .25 if fraction<.5 else .10 if fraction<.75 else 0.
                            intervene=torch.rand(n,device=env.device,generator=policy_rng)<prob
                            if tick>=30 and prob:
                                intervene|=(mix>=.60)&(mix<.85)&((env.object_pos-position).norm(dim=-1)>.055)
                        else:
                            intervene=(mix>=.85)|((mix>=.60)&((env.object_pos-position).norm(dim=-1)>.055))
                        teacher_count+=int((alive&intervene).sum())
                        plans+=int((alive&~intervene&use_planner).sum())
                        learner_count+=int((alive&~intervene&~use_planner).sum())
                        action=torch.where(intervene[:,None],action,learner)
                        if a.online_phase=="adapt" and tick<120 and tick%10<3:
                            action=torch.where((mix>=.85)[:,None],(actual+noise).clamp(-1,1),action)
                    if condition=="perturbed":
                        perturb=(tick>=onset)&(tick<end)
                        action=torch.where(perturb[:,None],(actual+noise).clamp(-1,1),action)
                    if condition=="probe" and 2<=tick<26:
                        finger=(tick-2)//6
                        delta=torch.zeros_like(action)
                        delta[:,4*finger:4*finger+4]=.04
                        action=(actual+delta).clamp(-1,1)
                    values=dict(touch=touch,previous=previous,teacher=actual,action=action.clamp(-1,1),
                                goal=multiply(env.goal_rot,quat_conj(origin)),state=labels(env,origin,position),
                                privileged=obs,alive=alive)
                    for key,value in values.items():
                        channels[key][tick]=value.cpu().numpy()
                    if tick in (1,20,100,599):
                        quantization=max(quantization,float((touch-touch.half().float()).abs().max()))
                    _,_,done,_=vec.step(action)
                    previous=action.clamp(-1,1)
                    if world:
                        prev_hist=torch.cat((prev_hist[:,1:],previous[:,None]),1)
                    alive=alive&~done.bool()
            env.capture=None
            arrays={key:value[:,:count] for key,value in channels.items()}
            inactive=~arrays["alive"]
            for key,value in arrays.items():
                if key!="alive":
                    value[inactive]=0
            # Next F6 is the following row only within the same physical episode.
            # At a physical termination or timeout the corresponding label is invalid.
            arrays["next_touch_valid"]=arrays["alive"] & ~arrays["termination"] & ~arrays["truncation"]
            arrays["next_touch_valid"][-1]=False
            arrays.update(initial_object_quaternion=initial_q,initial_object_position=initial_pos,
                          initial_joint_position=initial_joint,axes=axes[:count],requested_angle=angles[:count],
                          reset_id=np.arange(seed*10000,seed*10000+count))
            temp=path.with_suffix(".pending")
            with temp.open("wb") as handle:
                np.savez_compressed(handle,**arrays)
            temp.replace(path)
            data=dict(seed=seed,condition=condition,episodes=count,transitions=int(arrays["alive"].sum()),
                      drops=int((arrays["alive"]&arrays["termination"]).sum()),path=str(path),
                      quantization_max_abs=quantization,planner_executed=plans,
                      proposal_executed=learner_count,teacher_executed=teacher_count)
            atomic(meta,data)
            summary.append(data)
            collected+=data["transitions"]
            print(data,flush=True)
    atomic(output/"complete.json",dict(episodes=sum(x["episodes"] for x in summary),
         transitions=sum(x["transitions"] for x in summary),teacher=str(a.teacher),shards=summary,
         next_touch="next chronological row where next_touch_valid is true",
         frame="F6 link-local; simulator link transforms instantiate local sensor physics",
         smoke=a.smoke,online_phase=a.online_phase,
         intervention_counts={key:sum(x[key] for x in summary) for key in
                              ("planner_executed","proposal_executed","teacher_executed")} if world else None))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--teacher",type=Path,default=TEACHER)
    p.add_argument("--envs",type=int,default=256)
    p.add_argument("--seed",type=int,default=317602)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--online-world",type=Path)
    p.add_argument("--online-proposal",type=Path)
    p.add_argument("--online-phase",choices=("adapt","dagger"),default="adapt")
    p.add_argument("--online-decisions",type=int,default=1048576)
    launch(collect,p.parse_args())

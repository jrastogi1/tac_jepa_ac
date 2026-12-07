"""Frozen E3-to-B2 controller transfer on a continuous stock Allegro episode."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"active_exploration_e3"))
from estimator import Estimator, atomic, read
from online import Simulation, ActorCritic, actuator, components, labels, observations
from model import degrees, rotation
from scripts.tactile_gawm.sim import Contact, FrozenTeacher, TEACHER, goal_bank, launch, multiply, quat_conj, requests, reset_scene, sim
from scripts.progressive_masking_lewm.online import evaluation_bank, summarize
from scripts.tactile_control_diagnostics.common import SCHEMA

ROOT=Path("runs/active-tactile-distillation/e4-explore-then-manipulate")
E3=ROOT.parent/"active-exploration-e3/production/inference.pt"
G0=Path("runs/tactile-gawm/G0/teacher_qualification.json")
ARMS=("O","R","F","H")
LIMIT=600
HORIZONS=(0,1,2,4,8,16,32,64,128,256,512)


def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def fingerprint(*models):
    h=hashlib.sha256()
    for model in models:
        for p in model.state_dict().values(): h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def estimated_observation(condition,native,pose,previous,goal,initial_hypothesis,palm_position,palm_rotation,
                          elapsed,dwell,verified,convert):
    if condition=="O": return native
    relative=convert(pose["accum"] @ rotation(goal).transpose(-1,-2))
    if condition=="R":
        updated=native.clone()
        updated[:,52:56]=relative
        updated[:,142]=dwell
        updated[:,143]=verified
        return updated
    # Read only the allowlisted measured and fixed-environment features.
    n=len(native)
    const=lambda x:native.new_full((n,1),x)
    position=palm_position+(palm_rotation@pose["position"][...,None]).squeeze(-1)
    object_rotation=convert(pose["accum"]@initial_hypothesis)
    absolute_goal=convert(rotation(goal)@initial_hypothesis)
    return torch.cat((native[:,:32],position,object_rotation,pose["linear"],.2*pose["angular"],
                      native[:,45:48],absolute_goal,relative,native[:,56:108],previous,previous,
                      const(1),const(1-elapsed/LIMIT),dwell[:,None],verified[:,None].float(),
                      const(np.deg2rad(5)),const(1)),-1)


def tests(estimator,actor,controller,convert,device):
    torch.manual_seed(591)
    q=torch.tensor([[1.,0,0,0],[0.,1.,0,0],[.5,.5,.5,.5]],device=device)
    d=rotation(q)
    torch.testing.assert_close(rotation(convert(d)),d,atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(d[1]@d[2],rotation(multiply(q[1],q[2])))
    assert not torch.allclose(d[1]@d[2],d[2]@d[1])
    pose=dict(accum=d,position=torch.randn(3,3,device=device),angular=torch.zeros(3,3,device=device),linear=torch.zeros(3,3,device=device))
    native=torch.randn(3,146,device=device)
    changed=native.clone()
    changed[:,32:45]+=7
    changed[:,48:56]+=.4
    changed[:,108:146]-=9
    cmd=torch.zeros(3,16,device=device)
    p=torch.zeros(3,3,device=device)
    dwell=torch.zeros(3,device=device)
    flag=dwell.bool()
    for arm in ("F","H"):
        a=estimated_observation(arm,native,pose,cmd,q,d,p,d,32,dwell,flag,convert)
        b=estimated_observation(arm,changed,pose,cmd,q,d,p,d,32,dwell,flag,convert)
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        torch.testing.assert_close(controller(a),controller(b),rtol=0,atol=0)
        torch.testing.assert_close(rotation(a[:,52:56]),d@d.transpose(-1,-2),atol=2e-6,rtol=1e-5)
    example={k:torch.randn(3,33,n,device=device) for k,n in (("f6",576),("joint_pos",16),("joint_vel",16),("previous",16))}
    ref=estimator.initialize_reference({k:v[:,0] for k,v in example.items()})
    result,_=estimator(example,ref)
    _,h=estimator({k:v[:,:32] for k,v in example.items()},ref)
    last,_=estimator({k:v[:,32:] for k,v in example.items()},ref,h)
    torch.testing.assert_close(last,result[:,32:],atol=2e-4,rtol=2e-4)
    reset=torch.zeros((3,33),device=device,dtype=torch.bool); reset[:,0]=True
    torch.testing.assert_close(estimator.predictions(result,reset)["accum"][:,0],d[0].expand(3,3,3),atol=0,rtol=0)
    torch.testing.assert_close(actuator(torch.ones_like(cmd),cmd),.1*cmd.new_ones(cmd.shape).tanh())
    assert all(not p.requires_grad for m in (estimator,actor,controller) for p in m.parameters())
    return dict(passed=True,rotation=True,reset_identity=True,recurrent_continuity=True,
                continuity_max_abs=float((last-result[:,32:]).abs().max()),privileged_isolation=True,estimated_goal=True,actuator=True,weights_frozen=True)


class Task(Simulation):
    def __init__(self,n,seed):
        from isaaclab.utils.math import quat_apply_inverse
        self.env,self.vec=sim(n,seed,True,LIMIT)
        e=self.env
        assert (e.cfg.sim.dt,e.cfg.decimation,e.max_episode_length,e.cfg.act_moving_average)==(1/120,4,LIMIT,1.)
        self.n=n
        self.inverse=quat_apply_inverse
        self.palm=e.hand.body_names.index("palm_link")
        self.sensor=Contact(e,{"F6"},corrected_centroid=True)
        self.applied=torch.zeros(n,16,device=e.device)
        self.last=None
        original=e._get_rewards
        def capture():
            values=original()
            self.refresh_command()
            d=(e.object_pos-e.in_hand_pos).norm(dim=-1)>=e.cfg.fall_dist
            excursion=(e.object_pos-e.start_pos).norm(dim=-1)>=.1
            self.last=(self.sense(),self.geometry(),d,excursion)
            return values
        e._get_rewards=capture

    def refresh_command(self):
        e=self.env
        self.applied.copy_((2*(e.cur_targets-e.hand_dof_lower_limits)/
                            (e.hand_dof_upper_limits-e.hand_dof_lower_limits)-1).clamp(-1,1))

    def start(self,bank,seed):
        axes=np.array([x["axis"] for x in bank])
        angles=np.array([x["angle"] for x in bank])
        reset_scene(self.env,self.vec,axes,angles,seed)
        e=self.env
        e.scene.write_data_to_sim()
        e.sim.forward()
        self.refresh_command()
        obs=self.sense()
        obs["f6"].zero_()
        initial=self.geometry()
        goal=requests(axes,angles,e.device)
        torch.testing.assert_close(rotation(e.goal_rot),rotation(goal)@rotation(initial["world"]),atol=2e-5,rtol=2e-5)
        return obs,initial,goal

    def palm_pose(self):
        e=self.env
        return (e.hand.data.body_link_pos_w[:,self.palm]-e.scene.env_origins,
                rotation(e.hand.data.body_link_quat_w[:,self.palm]))


def metrics(x):
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),p90=float(np.quantile(x,.9)),
                rmse=float(np.sqrt(np.mean(x*x))),within={str(v):float(np.mean(x<=v)) for v in (5,10,20)}) if len(x) else {"n":0}


@torch.no_grad()
def rollout(task,est,actor,controller,bank,seed,arm,duration,convert,trace_path):
    obs,initial,goal=task.start(bank,seed)
    current=previous=initial
    e=task.env
    initial_palm=task.palm_pose()[1]
    hold=obs["previous"].clone()
    ref=est.initialize_reference(obs)
    h=None
    allowed=obs["f6"].device
    alive=torch.ones(task.n,device=allowed,dtype=torch.bool)
    reset=alive[:,None]
    dwell=torch.zeros(task.n,device=allowed)
    estimated_verified=dwell.bool()
    records=defaultdict(list)
    exploration=[]
    last_contact=None
    for t in range(LIMIT+1):
        z,h=est({k:v[:,None] for k,v in obs.items()},ref,h)
        pred=est.predictions(z,reset,physical=True)
        if t:
            hit=degrees(pred["accum"][:,0],rotation(goal))<=5.
            dwell=torch.where(alive & hit,dwell+1,0)
            estimated_verified|=dwell>=30
        if t==duration:
            initial_hypothesis=initial_palm@pred["initial_orientation"][:,0]
        pose={k:v[:,0] for k,v in pred.items()}
        truth=labels(current,initial,previous)
        err=components(est,pred,truth)
        current_rotation=rotation(truth["accum"])
        err["goal"]=degrees(current_rotation,rotation(goal))
        err["true_motion"]=degrees(torch.eye(3,device=allowed),rotation(truth["increment"]))
        contact=obs["f6"].reshape(task.n,144,4)[...,3]>.5
        err.update(valid=valid if t else alive,alive=alive,
            drop=drop & valid if t else ~alive,excursion=excursion & valid if t else ~alive,
            true_accum=current_rotation,estimated_accum=pose["accum"],
            true_increment=rotation(truth["increment"]),estimated_increment=pose["increment"],
            true_position=current["position"],estimated_position=pose["position"],
            contact=contact.sum(-1),contact_change=(contact!=last_contact).any(-1) if t else torch.zeros_like(alive),
            hand=obs["joint_pos"] if t in (0,duration) else torch.zeros_like(obs["joint_pos"]))
        for k,v in err.items(): records[k].append(v.clone())
        last_contact=contact
        if t==LIMIT or not alive.any(): break
        if t<duration:
            action=hold if arm=="H" else actuator(actor.actor(observations(est,z[:,0],obs,t)),obs["previous"])
            exploration.append(action.clone())
        else:
            native=e._get_observations()["policy"]
            pp,pq=task.palm_pose()
            native=estimated_observation(arm,native,pose,obs["previous"],goal,initial_hypothesis,
                                        pp,pq,t,(dwell/30).clamp_max(1),estimated_verified,convert)
            action=controller(native)
        if not torch.isfinite(action).all(): raise RuntimeError("Nonfinite E4 action")
        if t<duration and (action-obs["previous"]).abs().max()>.10001 and arm!="H" and alive.all():
            raise RuntimeError("Exploration action exceeds the E3 limit")
        valid=alive.clone()
        previous=current
        obs,current,drop,excursion=task.step(action)
        if valid.any() and not torch.isfinite(obs["f6"][valid]).all(): raise RuntimeError("Nonfinite tactile frame")
        alive=valid & ~(drop|excursion)
        expected=action.clamp(-1,1)
        torch.testing.assert_close(obs["previous"][valid],expected[valid],atol=5e-5,rtol=1e-5)
        reset=torch.zeros_like(reset)
    data={k:torch.stack(v).cpu().numpy() for k,v in records.items()}
    true=torch.stack(records["true_accum"])
    estimate=torch.stack(records["estimated_accum"])
    for k in (4,8,16):
        if len(true)<=k: continue
        g=true[k:]@true[:-k].transpose(-1,-2)
        d=estimate[k:]@estimate[:-k].transpose(-1,-2)
        data[f"relative_{k}"]=degrees(d,g).cpu().numpy()
        data[f"relative_zero_{k}"]=degrees(torch.eye(3,device=allowed),g).cpu().numpy()
    data["exploration_actions"]=torch.stack(exploration).cpu().numpy() if exploration else np.zeros((0,task.n,16))
    data["initial_world_orientation"]=initial["world"].cpu().numpy()
    data["goal_quaternion"]=goal.cpu().numpy()
    trace_path.parent.mkdir(parents=True,exist_ok=True)
    pending=trace_path.with_suffix(".pending")
    compact={k:(v[:,:3].astype(np.float16) if v.ndim>=3 and trace_path.parent.parent.name!="pilot"
                 else v) for k,v in data.items()}
    if trace_path.parent.parent.name!="pilot":
        for k,v in list(compact.items()):
            if v.ndim==2 and v.dtype==np.float32: compact[k]=v.astype(np.float16)
    with pending.open("wb") as f: np.savez_compressed(f,**compact)
    pending.replace(trace_path)
    rows=[]
    for i,b in enumerate(bank):
        end=np.flatnonzero(data["valid"][:,i])[-1]
        x=data["goal"][1:end+1,i]
        good=(x<=5.00001)&data["alive"][1:end+1,i]
        reaches=np.flatnonzero(good)
        streak=0; best_streak=0
        for hit in good:
            streak=streak+1 if hit else 0
            best_streak=max(best_streak,streak)
        rows.append(dict(**b,seed=seed,lane=i,ticks=int(end),terminal=bool(end==LIMIT and good[-1]),
                         drop=bool(data["drop"][end,i]),excursion=bool(data["excursion"][end,i]),
                         strict=best_streak>=3,verified=best_streak>=30,final_error=float(x[-1]),
                         minimum_error=float(x.min()),first_reach=int(reaches[0]+1) if len(reaches) else None,
                         terminal_after_reach=bool(end==LIMIT and good[-1]) if len(reaches) else None,
                         exploration_commands=int(min(end,duration)),manipulation_commands=int(max(0,end-duration)),
                         handoff_accum_error=float(data["accum"][duration,i]) if end>=duration else None))
    return rows


def protocol(output):
    rows=[]
    for name,start,end,units in SCHEMA:
        if 32<=start<45:
            source={"object_position":"E3 palm-relative position transformed by measured palm pose",
                    "object_orientation":"E3 accumulated rotation composed with the handoff initial orientation hypothesis",
                    "object_linear_velocity":"E3 world linear velocity",
                    "object_angular_velocity":"E3 world angular velocity × 0.2"}[name]
        elif name=="goal_orientation":
            source="original relative goal composed with estimated initial world orientation"
        elif name=="relative_orientation":
            source="estimated accumulated rotation composed with inverse original relative goal"
        elif name in ("dwell","verified"):
            source="estimated 5-degree dwell and its one-time flag"
        elif name in ("previous_raw_action","commanded_joint_targets"):
            source="actual previously applied normalized command"
        elif name in ("fixed_mode","remaining","tolerance","dwell_requirement"):
            source="task constants or decision clock"
        else:
            source="measured hand kinematics or fixed nominal in-hand position"
        rows.append(dict(field=name,start=start,end=end,units=units,full_source=source))
    atomic(output/"observation-mapping.json",rows)
    lines=["# Native PPO observation mapping","","| Indices | Feature | Native convention | E4-F and E4-H source |","|---|---|---|---|"]
    lines.extend(f"| {x['start']}:{x['end']} | {x['field']} | {x['units']} | {x['full_source']} |" for x in rows)
    lines+=["","E4-O keeps native observations. E4-R replaces only the goal-relative quaternion and the derived dwell "
             "and verification features. It retains true absolute object orientation and true absolute goal. "
             "For E4-F/H, the first palm pose composes with the E3 retrospective initial orientation at handoff "
             "to set one estimated initial world orientation for the remainder of the episode. The native network’s "
             "invariance to cube symmetry is unverified. The estimate picks the canonical quaternion sign and uses "
             "the E3 symmetry representative without privileged alignment. The native previous raw-action channel "
             "receives the executed bounded command in those arms.", "",
             "B2-native is a feed-forward MLP. At handoff it receives the current observation with the real episode clock."]
    (output/"observation-mapping.md").write_text("\n".join(lines)+"\n")


def evaluate(task,est,actor,controller,bank,seed,output,duration,convert):
    output.mkdir(parents=True,exist_ok=True)
    for arm in ARMS:
        directory=output/arm
        directory.mkdir(exist_ok=True)
        all_rows=[]
        for start in range(0,len(bank),task.n):
            path=directory/f"batch-{start:04}.json"
            if not path.exists():
                records=bank[start:start+task.n]
                padded=records+[records[-1]]*(task.n-len(records))
                rows=rollout(task,est,actor,controller,padded,seed+start,arm,duration,convert,path.with_suffix(".npz"))
                atomic(path,rows[:len(records)])
            all_rows+=read(path)
            print(output.name,arm,len(all_rows),"/",len(bank),flush=True)
        result=summarize(all_rows)
        result["counters"]={k:sum(bool(row[k]) for row in all_rows) for k in ("terminal","drop","excursion","verified","strict")}
        result["best_error_median"]=float(np.median([p["minimum_error"] for p in all_rows]))
        reached=[p for p in all_rows if p["first_reach"] is not None]
        result["reached"]=len(reached)
        result["terminal_after_reach"] = sum(bool(p["terminal_after_reach"]) for p in reached)
        result["first_reach_median"]=float(np.median([p["first_reach"] for p in reached])) if reached else None
        result["retained"]=sum(not p["drop"] and not p["excursion"] for p in all_rows)
        atomic(directory/"summary.json",result)
    return {arm:read(output/arm/"summary.json") for arm in ARMS}


def pilot_gate(output,duration):
    source=output/"pilot"
    diffs={}
    with np.load(source/"O/batch-0000.npz") as oracle:
        for arm in ("R","F"):
            with np.load(source/arm/"batch-0000.npz") as test:
                fields={"commands":("exploration_actions",duration),"rotation":("true_accum",duration+1),
                        "position":("true_position",duration+1),"hand":("hand",duration+1)}
                both=oracle["alive"][:duration+1]&test["alive"][:duration+1]
                pair={}
                for key,(field,t) in fields.items():
                    diff=np.abs(oracle[field][:t]-test[field][:t])
                    pair[key]=float(diff[both[:t]].max()) if diff.size and both[:t].any() else 0.
                np.testing.assert_array_equal(oracle["goal_quaternion"],test["goal_quaternion"])
                np.testing.assert_allclose(oracle["initial_world_orientation"],test["initial_world_orientation"],atol=2e-5)
                for field in ("hand","true_position","true_accum","exploration_actions"):
                    np.testing.assert_allclose(oracle[field][0],test[field][0],atol=2e-5,rtol=1e-5)
                pair["first_step_rotation_difference"]=float(np.abs(oracle["true_accum"][1]-test["true_accum"][1]).max())
                diffs[arm]=pair
    for arm in ARMS:
        episodes=read(source/arm/"batch-0000.json")
        assert len(episodes)==32
        assert all(x["exploration_commands"]==min(x["ticks"],duration) and
                   x["manipulation_commands"]==max(0,x["ticks"]-duration) and x["ticks"]<=LIMIT for x in episodes)
    # The independent PhysX resets match at t=0, including the actual first
    # E3 command, but contact dynamics can diverge at the first physics step.
    # Retain the differences rather than conditioning on their size.
    atomic(output/"pilot-checks.json",dict(passed=True,matched_max_absolute_differences=diffs,episode_budget=LIMIT,
                                          matched_reset_and_first_command=True,physx_prefix_repeatability="measured, not exact",
                                          exploration_commands=duration,manipulation_commands=LIMIT-duration))


def run(args):
    from isaaclab.utils.math import quat_from_matrix
    torch.set_num_threads(2)
    assert torch.cuda.device_count()==1
    def convert(m):
        q=quat_from_matrix(m)
        return torch.where(q[...,:1]<0,-q,q)
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    assert read(G0)["qualified"]
    state=torch.load(E3,map_location="cuda",weights_only=True)
    assert state["horizon"]==128 and state["delta"]==.1 and tuple(state["input_order"])==("f6","joint_pos","joint_vel","previous")
    est=Estimator(state["stats"]).cuda().eval().requires_grad_(False)
    est.load_state_dict(state["estimator"])
    actor=ActorCritic().cuda().eval().requires_grad_(False)
    actor.actor.load_state_dict(state["actor"])
    controller=FrozenTeacher(TEACHER,require_original=False).cuda().eval()
    assert controller.metadata["completed"]==20250
    checkpoint_hashes={str(p):digest(p) for p in (E3,TEACHER)}
    protocol(output)
    model_hash=fingerprint(est,actor,controller)
    atomic(output/"numerical-tests.json",tests(est,actor,controller,convert,"cuda"))
    config=dict(exploration=32,horizon=LIMIT,physics_hz=120,decision_hz=30,
                checkpoints=checkpoint_hashes,development_seed=505876001,locked_seed=879022301,
                pilot_seed=879020001,locked_counts={"mixed":512,"half-turn":256},models_frozen=True)
    atomic(output/"resolved-config.json",config)
    task=Task(32,config["pilot_seed"])
    # Registered PM-LeWM development groups and reset convention. Use a
    # separate seed for pilot and a newly registered final bank.
    pilot=evaluation_bank(config["pilot_seed"],7)[:32]
    evaluate(task,est,actor,controller,pilot,config["pilot_seed"],output/"pilot",32,convert)
    pilot_gate(output,32)
    with np.load(output/"pilot/F/batch-0000.npz") as trace:
        eligible=trace["alive"][32]
        useful=eligible.any() and np.median(trace["accum"][32,eligible])<=20 and np.median(trace["geometric"][32,eligible])<=15
    if not useful:
        evaluate(task,est,actor,controller,pilot,config["pilot_seed"],output/"pilot-128",128,convert)
    print("E4 pilot passed",flush=True)
    development=evaluation_bank(config["development_seed"],64)
    evaluate(task,est,actor,controller,development,config["development_seed"],output/"development",32,convert)
    frozen=dict(**config)
    atomic(output/"frozen-config.json",frozen)
    locked=[]
    rng=np.random.default_rng(config["locked_seed"])
    for group,count in config["locked_counts"].items():
        axes,angles=goal_bank(rng,count,group)
        locked.extend(dict(axis=a.tolist(),angle=float(g),kind=group) for a,g in zip(axes,angles))
    atomic(output/"locked-bank.json",locked)
    evaluate(task,est,actor,controller,locked,config["locked_seed"]+5000,output/"locked",32,convert)
    from e4_report import report
    report(output)
    assert fingerprint(est,actor,controller)==model_hash
    assert {str(p):digest(p) for p in (E3,TEACHER)}==checkpoint_hashes
    atomic(output/"complete.json",dict(completed=True,frozen=True,conditions=list(ARMS),locked_per_condition=len(locked)))
    task.env.close()

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT)
    launch(run,p.parse_args())

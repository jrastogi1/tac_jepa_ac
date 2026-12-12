"""E3 information-reward PPO and supervised adaptation on a single Allegro GPU."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import os

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from estimator import (DATA, HORIZON, INPUTS, ROOT, Estimator, atomic, batch, initial_labels,
                       load_episode, read, train_step, write_pt)
from model import degrees, rotation

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO))
from jepa_tactile.learning.ppo import advantages
from scripts.tactile_gawm.sim import Contact, launch, multiply, quat_conj, sim

MILESTONES=(1,2,4,8,12,16)
MEASURE=(0,8,16,32,64,96,128)


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        def network(out):
            return nn.Sequential(nn.Linear(177,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,out))
        self.actor=network(16)
        self.critic=network(1)
        self.log_std=nn.Parameter(torch.full((16,),-1.))
        nn.init.orthogonal_(self.actor[-1].weight,gain=.01)
        nn.init.zeros_(self.actor[-1].bias)

    def distribution(self,observations):
        return Normal(self.actor(observations),self.log_std.clamp(-5,1).exp())

    def value(self,observations):
        return self.critic(observations).squeeze(-1)


def actuator(sample,previous):
    return (previous+.1*sample.tanh()).clamp(-1,1)


def observations(model,latent,obs,tick):
    handed=[model.normalize(k,obs[k]) for k in ("joint_pos","joint_vel")]
    return torch.cat((latent.detach(),*handed,obs["previous"],latent.new_full((len(latent),1),tick/HORIZON)),-1)


def components(model,p,truth):
    result={}
    for k in ("initial_orientation","geometric","accum","increment"):
        eq=model.symmetry if k in ("initial_orientation","geometric") else None
        result[k]=degrees(p[k][:,0],rotation(truth[k]),eq)
    for k in ("initial_position","position","angular","linear"):
        result[k]=(p[k][:,0]-truth[k]).norm(dim=-1)
    return result


def error(parts):
    return sum(w*(parts[k]/scale).clamp(0,1) for k,w,scale in
               (("initial_orientation",.45,90),("initial_position",.15,.05),
                ("geometric",.25,90),("position",.15,.05)))


def reward(previous,next_error,failure):
    return previous-torch.where(failure,torch.ones_like(next_error),next_error)-failure.float()


class Simulation:
    def __init__(self,n,seed):
        from isaaclab.utils.math import quat_apply_inverse
        self.env,self.vec=sim(n,seed,True,HORIZON)
        e=self.env
        assert (e.cfg.sim.dt,e.cfg.decimation,e.max_episode_length,e.cfg.act_moving_average)==(1/120,4,HORIZON,1.)
        self.n=n
        self.inverse=quat_apply_inverse
        self.palm=e.hand.body_names.index("palm_link")
        self.sensor=Contact(e,{"F6"},corrected_centroid=True)
        e.excursion_limit=.1
        self.applied=torch.zeros(n,16,device=e.device)
        self.last=None
        # Isaac calls the reward hook after simulation and before resetting done
        # lanes. Capture the terminal observations and skip the stock goal reward.
        e._get_rewards=self.capture

    def capture(self):
        e=self.env
        pos=e.object_pos.clone()
        in_hand=(pos-e.in_hand_pos).norm(dim=-1)
        excursion=(pos-e.start_pos).norm(dim=-1)
        self.last=(self.sense(),self.geometry(),in_hand>=e.cfg.fall_dist,excursion>=.1)
        return torch.zeros(self.n,device=e.device)

    def sense(self):
        e=self.env
        return dict(f6=self.sensor.sample()["F6"],joint_pos=e.hand_dof_pos.clone(),
                    joint_vel=e.hand_dof_vel.clone(),previous=self.applied.clone())

    def geometry(self):
        e=self.env
        p=e.hand.data.body_link_pos_w[:,self.palm]-e.scene.env_origins
        q=e.hand.data.body_link_quat_w[:,self.palm]
        world=e.object_rot.clone()
        return dict(world=world,geometric=multiply(quat_conj(q),world),
                    position=self.inverse(q,e.object_pos-p),angular=e.object_angvel.clone(),linear=e.object_linvel.clone())

    def reset(self,seed):
        self.vec.seed(seed)
        self.vec.reset()
        e=self.env
        e.scene.write_data_to_sim()
        e.sim.forward()
        self.applied.copy_((2*(e.cur_targets-e.hand_dof_lower_limits)/
                            (e.hand_dof_upper_limits-e.hand_dof_lower_limits)-1).clamp(-1,1))
        obs=self.sense()
        obs["f6"].zero_()
        return obs,self.geometry()

    def step(self,executed):
        self.applied.copy_(executed)
        self.last=None
        self.vec.step(executed)
        if self.last is None: raise RuntimeError("Missing pre-reset simulator snapshot")
        return self.last


def labels(current,initial,previous):
    return dict(initial_orientation=initial["geometric"],initial_position=initial["position"],
                geometric=current["geometric"],position=current["position"], accum=multiply(current["world"],quat_conj(initial["world"])),
                increment=multiply(current["world"],quat_conj(previous["world"])),angular=current["angular"],linear=current["linear"])


@torch.no_grad()
def rollout(world,model,policy,seed,deterministic=False,perturb=False,tactile_mode="clean"):
    obs,initial=world.reset(seed)
    previous=initial
    current=initial
    reset=torch.ones(world.n,device=obs["f6"].device,dtype=torch.bool)
    live=reset.clone()
    reference=model.initialize_reference(obs)
    h=None
    trace,ppo,sequences=[],[],[]
    error_start=None
    for tick in range(HORIZON+1):
        allowed={k:v[:,None] for k,v in obs.items()}
        if tactile_mode=="zero":
            allowed["f6"]=torch.zeros_like(allowed["f6"])
        elif tactile_mode=="shuffle":
            allowed["f6"]=allowed["f6"].roll(1,0)
        z,h=model(allowed,reference,h)
        truth=labels(current,initial,previous)
        if tick==0:
            truth["accum"].zero_()
            truth["accum"][:,0]=1.
        p=model.predictions(z,reset[:,None],physical=True)
        parts=components(model,p,truth)
        e=error(parts)
        if tick:
            failure=(drop|excursion)&was_live
            r=reward(prior,e,failure)
            ppo[-1].update(reward=r,terminal=failure | (tick==HORIZON),valid=was_live)
            live=was_live & ~failure
        else:
            drop=excursion=torch.zeros_like(live)
            error_start=e
        trace.append(dict(**parts,error=e,alive=live.clone(),drop=drop & (was_live if tick else live),
                          excursion=excursion & (was_live if tick else live),object_position=current["position"],
                          orientation=current["geometric"],angular_step=degrees(torch.eye(3,device=e.device),rotation(truth["increment"])),
                          predicted_accum=p["accum"][:,0],true_accum=truth["accum"],
                          predicted_geometric=p["geometric"][:,0],
                          predicted_initial_orientation=p["initial_orientation"][:,0],
                          predicted_initial_position=p["initial_position"][:,0],
                          predicted_position=p["position"][:,0],
                          object_velocity=current["linear"],hand_position=obs["joint_pos"],
                          tactile_rms=obs["f6"].square().mean(-1).sqrt(),
                          contact=(obs["f6"].reshape(world.n,144,4)[...,3]>.5)))
        if tick==HORIZON: break
        x=observations(model,z[:,0],obs,tick)
        dist=policy.distribution(x)
        raw=dist.mean if deterministic else dist.sample()
        if perturb:
            raw=torch.randn_like(raw)*.15
        action=actuator(raw,obs["previous"])
        ppo.append(dict(actor=x,raw=raw,logp=dist.log_prob(raw).sum(-1),value=policy.value(x)))
        sequences.append(dict(**{k:(v.half() if k=="f6" else v.clone()) for k,v in obs.items()},**truth,
                              action=action,sampled=raw,reset=reset.clone(),valid=live.clone()))
        was_live=live.clone()
        prior=e
        previous=current
        obs,current,drop,excursion=world.step(action)
        reset=torch.zeros_like(reset)
    stack=lambda rows:{k:torch.stack([r[k] for r in rows]) for k in rows[0]}
    rollout_data=stack(ppo)
    replay=stack(sequences)
    replay.update(drop=torch.stack([r["drop"] for r in trace[1:]]),
                  excursion=torch.stack([r["excursion"] for r in trace[1:]]),terminal=rollout_data["terminal"])
    diagnostics=stack(trace)
    diagnostics["total_reward"]=(rollout_data["reward"]*rollout_data["valid"]).sum(0)
    diagnostics["joint_path"]=(torch.stack([(r["action"]-r["previous"]).abs().sum(-1) for r in sequences])
                                *rollout_data["valid"]).sum(0)
    diagnostics["saturation"]=(replay["action"].abs()>.999).float().mean((0,2))
    diagnostics["positive_reward"]=(rollout_data["valid"] & (rollout_data["reward"]>0)).sum(0)
    diagnostics["negative_reward"]=(rollout_data["valid"] & (rollout_data["reward"]<0)).sum(0)
    expected=torch.where(live,error_start-e,error_start-2.)
    torch.testing.assert_close(diagnostics["total_reward"],expected,atol=2e-5,rtol=1e-5)
    return rollout_data,replay,diagnostics


def optimize(policy,opt,data):
    with torch.no_grad():
        value=data["value"]
        next_value=torch.cat((value[1:],torch.zeros_like(value[:1])))
        terminal=data["terminal"]|~data["valid"]
        a,r=advantages(data["reward"],value,next_value,terminal,terminal,gamma=1.,lam=.95)
        valid=data["valid"]
        x,u,old,a,r=(v[valid] for v in (data["actor"],data["raw"],data["logp"],a,r))
        torch.testing.assert_close(policy.distribution(x).log_prob(u).sum(-1),old,atol=5e-4,rtol=1e-5)
        a=(a-a.mean())/a.std(unbiased=False).clamp_min(1e-8)
    means=[]
    for _ in range(4):
        for ids in torch.randperm(len(a),device=a.device).split(2048):
            d=policy.distribution(x[ids])
            ratio=(d.log_prob(u[ids]).sum(-1)-old[ids]).exp()
            pg=-torch.minimum(ratio*a[ids],ratio.clamp(.8,1.2)*a[ids]).mean()
            vf=(policy.value(x[ids])-r[ids]).square().mean()
            entropy=d.entropy().sum(-1).mean()
            objective=pg+.5*vf-.005*entropy
            opt.zero_grad(set_to_none=True)
            objective.backward()
            nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            means.append(torch.stack((pg.detach(),vf.detach(),entropy.detach())))
    return dict(zip(("policy","value","entropy"),torch.stack(means).mean(0).tolist()))


def summarize(d):
    alive=d["alive"]
    final=alive[-1]
    result=dict(episodes=len(final),retention=float(final.float().mean()),mean_reward=float(d["total_reward"].mean()),
                drop=float(d["drop"].any(0).float().mean()),excursion=float(d["excursion"].any(0).float().mean()),
                contact_changes=float(((d["contact"][1:]!=d["contact"][:-1]).any(-1)&alive[1:]).sum(0).float().mean()),
                angular_path_deg=float((d["angular_step"]*alive).sum(0).mean()),
                joint_path=float(d["joint_path"].mean()), saturation=float(d["saturation"].mean()),
                positive_reward_fraction=float(d["positive_reward"].sum()/alive[:-1].sum().clamp_min(1)),
                negative_reward_fraction=float(d["negative_reward"].sum()/alive[:-1].sum().clamp_min(1)),
                initial_object_position_std=d["object_position"][0].std(0,unbiased=False).tolist(),
                initial_hand_position_std=d["hand_position"][0].std(0,unbiased=False).tolist(),
                initial_speed_mean=float(d["object_velocity"][0].norm(dim=-1).mean()),horizons={})
    if final.any():
        for tag,i in (("initial",0),("final",-1)):
            pos=d["object_position"][i,final]
            orientations=rotation(d["orientation"][i,final])
            prior=orientations[0].expand_as(orientations)
            # The first retained pose serves as a representative fixed orientation.
            result[tag+"_retained_position_std"]=pos.std(0,unbiased=False).tolist()
            result[tag+"_retained_orientation_spread_deg"]=float(degrees(prior,orientations).median())
    for t in MEASURE:
        use=alive[t]
        row=dict(eligible=int(use.sum()))
        if use.any():
            for k in ("initial_orientation","geometric","initial_position","position","accum","increment","angular","linear"):
                x=d[k][t,use]
                row[k]=dict(mean=float(x.mean()),median=float(x.median()),p90=float(x.quantile(.9)),
                            rmse=float(x.square().mean().sqrt()))
                if k in ("initial_orientation","geometric","accum","increment"):
                    row[k]["within_deg"]={str(b):float((x<=b).float().mean()) for b in (5,10,20)}
            row["paired_initial_orientation_improvement"]=float((d["initial_orientation"][0,use]-d["initial_orientation"][t,use]).mean())
            row["paired_initial_position_improvement"]=float((d["initial_position"][0,use]-d["initial_position"][t,use]).mean())
        result["horizons"][str(t)]=row
    return result


def save_replay(path,raw,seed,block,update):
    valid=raw["valid"]
    ids=torch.as_tensor(np.random.default_rng(seed+2).choice(valid.shape[1],min(valid.shape[1],6),replace=False),device=valid.device)
    cpu={k:x[:,ids].cpu().numpy() for k,x in raw.items()}
    pending=path.with_suffix(".pending")
    with pending.open("wb") as fp:
        np.savez_compressed(fp,**cpu,lane_ids=ids.cpu().numpy(),reset_seed=seed,block=block,update=update,
                            actor_version=f"{block}:{update-1}",estimator_version=block-1)
    pending.replace(path)


def replay_episodes(paths):
    items=[]
    for path in paths:
        with np.load(path) as f:
            for i in range(f["valid"].shape[1]):
                n=int(f["valid"][:,i].sum())
                if n:
                    items.append({k:f[k][:n,i] for k in (*INPUTS,"valid","reset","initial_orientation","initial_position",
                                                         "geometric","position","accum","increment","angular","linear")})
    return items


def measure(world,est,policy,seeds,path,deterministic=True,perturb=False,tactile_mode="clean"):
    all_traces=[]
    path.mkdir(parents=True,exist_ok=True)
    for i,seed in enumerate(seeds):
        _,raw,d=rollout(world,est,policy,seed,deterministic,perturb,tactile_mode)
        all_traces.append({k:v.cpu() for k,v in d.items()})
        if i==0:
            gains=d["initial_orientation"][0]-d["initial_orientation"][-1]
            surviving=torch.where(d["alive"][-1],gains,torch.full_like(gains,-torch.inf))
            failed=torch.where(~d["alive"][-1],d["total_reward"],torch.full_like(gains,torch.inf))
            ids=torch.stack((surviving.argmax(),surviving.abs().masked_fill(~d["alive"][-1],torch.inf).argmin(),
                             d["total_reward"].argmax(),d["total_reward"].argmin(),d["joint_path"].argmax(),failed.argmin())).unique()
            selected={k:(v[:,ids].cpu().numpy() if v.ndim>1 else v[ids].cpu().numpy()) for k,v in d.items()}
            selected["lanes"]=ids.cpu().numpy()
            with (path/"trajectories.npz").open("wb") as f: np.savez_compressed(f,**selected)
        print("evaluation",path.name,seed,summarize(d)["retention"],flush=True)
    combined={k:torch.cat([d[k] for d in all_traces],dim=0 if all_traces[0][k].ndim==1 else 1)
              for k in all_traces[0]}
    result=summarize(combined)
    result["seeds"]=seeds
    result["decisions"]=int(combined["alive"][:-1].sum())
    atomic(path/"metrics.json",result)
    if perturb:
        np.savez_compressed(path/"reset-distribution.npz",
            **{k:combined[k][0].numpy() for k in ("object_position","orientation","hand_position","object_velocity","contact","error")})
    return result


def run(args):
    from verify import verify
    torch.set_num_threads(2)
    if torch.cuda.device_count()!=1: raise RuntimeError("E3 requires exactly one GPU")
    torch.manual_seed(672191)
    verify()
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    if (output/"complete.json").exists():
        return
    if not args.pilot:
        pilot=read(ROOT/"pilot/complete.json")
        if pilot["blocks"]!=2 or not pilot["pilot"] or pilot["transitions"]!=13*HORIZON*args.envs:
            raise RuntimeError("Production requires the completed matched simulator pilot")
    replay_dir=output/"replay"
    replay_dir.mkdir(exist_ok=True)
    checkpoint=torch.load(ROOT/"bootstrap/best.pt",map_location="cuda",weights_only=True)
    model=Estimator(checkpoint["stats"]).cuda().eval().requires_grad_(False)
    policy=ActorCritic().cuda()
    opt=torch.optim.Adam(policy.parameters(),lr=.0003)
    world=Simulation(args.envs,673210)
    dataset=read(DATA/"train-split.json")
    base=[load_episode(row["path"]) for row in dataset]
    latest=output/"latest.pt"
    block,update,adapt,transitions=1,0,0,0
    estimator_opt=None
    if latest.exists():
        s=torch.load(latest,map_location="cuda",weights_only=True)
        assert s["envs"]==args.envs and s["pilot"]==args.pilot
        model.load_state_dict(s["model"])
        policy.load_state_dict(s["policy"])
        opt.load_state_dict(s["optimizer"])
        block,update,adapt,transitions=(s[k] for k in ("block","update","adapt","transitions"))
        estimator_opt=s["estimator_optimizer"]
        torch.set_rng_state(s["rng"].cpu())
        torch.cuda.set_rng_state(s["cuda_rng"].cpu())
        inflight=output/"inflight-rollout.json"
        if inflight.exists():
            interrupted=read(inflight)
            if (interrupted["block"],interrupted["update"])==(block,update):
                with (output/"restart-events.jsonl").open("a") as f:
                    f.write(json.dumps(dict(**interrupted,repeated_at_most=HORIZON*args.envs))+"\n")
    else:
        measured=measure(world,model,policy,[910318],output/"pretrained",perturb=True)
        preview=output/"pretrained/reset-distribution.npz"
        with np.load(preview) as d:
            spread=np.std(d["object_position"],axis=0)
            variation=float(np.std(d["error"]))
        boot_orient=rotation(torch.as_tensor(np.stack([x["geometric"][0] for x in base]),device="cuda"))
        candidates=boot_orient[::max(1,len(boot_orient)//64)][:64]
        errors=[float(degrees(q,boot_orient,model.symmetry).mean()) for q in candidates]
        prior=candidates[int(np.argmin(errors))]
        boot_pos=np.stack([x["position"][0] for x in base]).mean(0)
        with np.load(preview) as d:
            test_rot=rotation(torch.as_tensor(d["orientation"],device="cuda"))
            prior_deg=float(degrees(prior,test_rot,model.symmetry).mean())
            prior_cm=100*float(np.sqrt(np.mean(np.sum((d["object_position"]-boot_pos)**2,axis=-1))))
        atomic(output/"reset-check.json",dict(position_std_m=spread.tolist(),error_std=variation,
                    retention=measured["retention"],geometry="stock native randomized reset",
                    reset_position_noise=world.env.cfg.reset_position_noise,
                    bootstrap_position_prior_rmse_cm=prior_cm,bootstrap_orientation_prior_deg=prior_deg,
                    initial_hand_position_std=measured["initial_hand_position_std"],
                    initial_speed_mean=measured["initial_speed_mean"]))
        if variation<=1e-5: raise RuntimeError("Initial-state estimation error has no observable variation")
        end=measured["horizons"]["128"]
        informative=(not end["eligible"] or end["initial_orientation"]["mean"]<=1.1*prior_deg
                     or end["paired_initial_orientation_improvement"]>0)
        if not informative:
            fallback=output/"nonprivileged-bootstrap.pt"
            if fallback.exists():
                adjusted=torch.load(fallback,map_location="cuda",weights_only=True)
                model.load_state_dict(adjusted["model"])
            else:
                _,raw,_=rollout(world,model,policy,930103,perturb=True)
                streams=[]
                raw={k:v.cpu().numpy() for k,v in raw.items()}
                for lane in range(args.envs):
                    length=int(raw["valid"][:,lane].sum())
                    if length:
                        streams.append({k:v[:length,lane] for k,v in raw.items()})
                np.savez_compressed(output/"nonprivileged-bootstrap.npz",**raw,seed=930103)
                model.train().requires_grad_(True)
                tune=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001,fused=True)
                rng=np.random.default_rng(930104)
                for _ in range(500):
                    items=[streams[i] for i in rng.integers(len(streams),12)]
                    items.extend(base[i] for i in rng.integers(len(base),4))
                    train_step(model,tune,batch(items,"cuda"))
                write_pt(fallback,dict(model=model.state_dict(),stats=model.stats,updates=500,seed=930103))
    def save(path,estimator_optimizer=None):
        write_pt(path,dict(model=model.state_dict(),policy=policy.state_dict(),optimizer=opt.state_dict(),
            estimator_optimizer=estimator_optimizer,stats=model.stats,block=block,update=update,adapt=adapt,
            transitions=transitions,envs=args.envs,pilot=args.pilot,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
    def deadline():
        end=os.environ.get("SLURM_JOB_END_TIME")
        if end and int(end)-time.time()<180: raise SystemExit(75)
    blocks=2 if args.pilot else 16
    while block<=blocks:
        updates=(10 if block==1 else 3) if args.pilot else 20
        adaptations=250 if args.pilot else 500
        model.eval().requires_grad_(False)
        while update<updates:
            deadline()
            seed=710000+100*block+update
            inflight=output/"inflight-rollout.json"
            atomic(inflight,dict(block=block,update=update,seed=seed))
            raw,replay,d=rollout(world,model,policy,seed)
            metrics=optimize(policy,opt,raw)
            update+=1
            transitions+=HORIZON*args.envs
            save_replay(replay_dir/f"block-{block:02}-{update:02}.npz",replay,seed,block,update)
            save(latest)
            inflight.unlink(missing_ok=True)
            row=dict(block=block,update=update,transitions=transitions,valid=int(raw["valid"].sum()),
                     peak_gpu_bytes=torch.cuda.max_memory_allocated(),**metrics,**summarize(d))
            with (output/"ppo.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
            print("PPO",block,update,transitions,row["retention"],row["mean_reward"],flush=True)
        model.requires_grad_(True).train()
        optim=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001,fused=True)
        if adapt and estimator_opt: optim.load_state_dict(estimator_opt)
        recent=replay_episodes(sorted(replay_dir.glob(f"block-{block:02}-*.npz")))
        older=replay_episodes([p for p in sorted(replay_dir.glob("block-*.npz")) if int(p.name.split("-")[1])<block])
        assert recent
        while adapt<adaptations:
            deadline()
            rng=np.random.default_rng(900000+block*1000+adapt)
            source=[recent] * 8 + [older or recent]*5 + [base]*3
            loss,grad=train_step(model,optim,batch([rows[int(rng.integers(len(rows)))] for rows in source],"cuda"))
            adapt+=1
            if adapt%25==0 or adapt==adaptations:
                with (output/"adaptation.jsonl").open("a") as f:
                    f.write(json.dumps(dict(block=block,step=adapt,loss=loss,grad=grad),allow_nan=False)+"\n")
                save(latest,optim.state_dict())
        model.eval().requires_grad_(False)
        if args.pilot or block in MILESTONES:
            seeds=[920301] if args.pilot else list(range(920301,920301+math.ceil(256/args.envs)))
            measure(world,model,policy,seeds,output/f"development-{block:02}")
        save(output/f"block-{block:02}.pt",optim.state_dict())
        block+=1
        update=adapt=0
        estimator_opt=None
        save(latest)
    if args.pilot:
        pilot=read(output/"development-02/metrics.json")
        if pilot["retention"]<.1 or pilot["positive_reward_fraction"]+pilot["negative_reward_fraction"]<.01:
            raise RuntimeError("E3 pilot did not produce stable or informative rollouts")
    else:
        seeds=list(range(941301,941301+math.ceil(512/args.envs)))
        best=max(MILESTONES,key=lambda k:read(output/f"development-{k:02}/metrics.json")["mean_reward"])
        atomic(output/"selection.json",dict(best_development_block=best,locked_checkpoint=16,
                                              criterion="highest deterministic development return"))
        final=measure(world,model,policy,seeds,output/"locked-final")
        measure(world,model,policy,seeds,output/"locked-tactile-zero",tactile_mode="zero")
        measure(world,model,policy,seeds,output/"locked-tactile-shuffle",tactile_mode="shuffle")
        measure(world,model,policy,seeds,output/"locked-stochastic",deterministic=False)
        atomic(output/"qualification.json",dict(retention=final["retention"]>=.9,horizon_128=final["horizons"]["128"]))
    write_pt(output/"inference.pt",dict(estimator=model.state_dict(),actor=policy.actor.state_dict(),
             log_std=policy.log_std.detach(),stats=model.stats,horizon=HORIZON,delta=.1,input_order=INPUTS))
    atomic(output/"complete.json",dict(blocks=blocks,transitions=transitions,pilot=args.pilot,
                                      checkpoint=str(output/f"block-{blocks:02}.pt")))
    world.env.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--envs",type=int,default=256)
    parser.add_argument("--output",type=Path,default=ROOT/"production")
    args=parser.parse_args()
    launch(run,args)

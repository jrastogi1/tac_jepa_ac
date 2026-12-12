"""Initialize stock simulator ranks and run the bounded frozen-control campaign."""
import argparse
import copy
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import distributed as dist

from scripts.progressive_masking_lewm.offline import atomic,log,read,write_pt,sha
from .ppo import ENVS,SEED,STEPS,Policy,reduce,rank,world,fingerprint,gae,global_advantages,minibatch
from .live import Live

SOURCE=Path("/fs/nexus-scratch/shane10j/multimodal-representation-qualification")


def synthetic():
    torch.manual_seed(SEED)
    p=Policy().cuda()
    ref=copy.deepcopy(p)
    optimizer=torch.optim.Adam(p.parameters(),lr=.0005)
    ref_opt=torch.optim.Adam(ref.parameters(),lr=.0005)
    x=torch.randn(128,183,device="cuda")
    c=torch.randn(128,146,device="cuda")
    with torch.no_grad():
        d=p.distribution(x)
        action=d.sample()
        val=p.value(c)
        a=torch.randn_like(val)
        obs=(x,c,action,d.log_prob(action).sum(-1),d.loc.clone(),d.scale.clone(),val,val+a,a)
    local=tuple(v.chunk(world())[rank()].contiguous() for v in obs)
    m,_=minibatch(p,optimizer,local,False)
    target,_=minibatch(ref,ref_opt,obs,False,False)
    torch.testing.assert_close(m,target,atol=2e-5,rtol=2e-5)
    differences=torch.cat([(a-b).detach().flatten() for a,b in zip(p.parameters(),ref.parameters())])
    assert float(differences.abs().max())<5e-5
    assert float(differences.square().mean().sqrt())<1e-6
    if world()>1:
        hashes=[None]*world()
        dist.all_gather_object(hashes,fingerprint(p))
        assert len(set(hashes))==1
    print(f"Synthetic PPO passed rank={rank()} max_parameter_delta={float(differences.abs().max()):.3g}",flush=True)
    torch.testing.assert_close(global_advantages(local[-1]),((obs[-1]-obs[-1].mean())/(obs[-1].std()+1e-8)).chunk(world())[rank()])


@torch.no_grad()
def audit(live,out):
    from scripts.tactile_gawm.sim import FrozenTeacher, TEACHER, goal_bank
    from scripts.active_tactile_stage1.collect import EYES,FOCUS
    assert read(Path("runs/tactile-gawm/G0/teacher_qualification.json"))["qualified"]
    expert=FrozenTeacher(TEACHER,require_original=False).cuda().eval()
    assert expert.metadata["completed"]==20250
    rng=np.random.default_rng(32901)
    records=[]
    for kind in ("mixed","half-turn","haar"):
        axes,angles=goal_bank(rng,live.n,kind)
        live.reset(32901,(torch.tensor(axes,device="cuda",dtype=torch.float32),
                          torch.tensor(angles,device="cuda",dtype=torch.float32).deg2rad()))
        alive=torch.ones(live.n,device="cuda",dtype=torch.bool)
        for _ in range(64):
            records.append(live.diagnostic()[alive][:8])
            _,_,done=live.advance(expert(live.native).clamp(-1,1))
            alive &= ~done
    e=torch.cat(records)
    assert torch.isfinite(e).all()
    med=e.median(0).values.tolist()
    arm=out.name.split("_")[0]
    reference=read(SOURCE/"corrected"/"reliability"/arm/"5000-0"/"native.json")["final"]["all"]
    recorded=[reference[k]["median"] for k in ("absolute","geometry","accumulated","position")]
    print(f"Live expert audit rank={rank()} median={med} recorded={recorded}",flush=True)
    assert med[0]<=max(35.,3*recorded[0]) and med[1]<=max(35.,3*recorded[1])
    assert med[2]<=max(45.,3*recorded[2]) and med[3]<=max(30.,3*recorded[3])
    atomic(out/f"live-audit-rank-{rank()}.json",dict(n=len(e),median=med,recorded=recorded,
           metrics=["absolute_deg","geometry_deg","accumulated_deg","position_mm"],eyes=EYES,focus=FOCUS,
           resolution=[128,128],camera_order=[0,1],intrinsics=[28,21],rgb="uint8 RGB",tactile="F6 half",
           previous="clipped applied command; reset uses normalized actuator target",timing="pre-action"))


def train(args,live):
    root=args.output
    ck=root/"checkpoints"
    ck.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    policy=Policy().cuda()
    opt=torch.optim.Adam(policy.parameters(),lr=.0005)
    begin=0
    latest=ck/"latest.txt"
    if latest.exists():
        state=torch.load(ck/latest.read_text().strip(),weights_only=True,map_location="cuda")
        assert state["encoder_sha"]==live.hash and state["world"]==world()
        begin=state["update"]
        policy.load_state_dict(state["policy"])
        opt.load_state_dict(state["optimizer"])
        torch.cuda.set_rng_state(state["rng"][rank()].cpu())
    else:
        torch.manual_seed(SEED+rank()+1)
    # Simulator process restarts reset active episodes. Within each session
    # histories and the cached next observation span every rollout boundary.
    obs=live.reset(SEED+begin+997*rank())
    wall=time.monotonic()
    n=live.n
    for update in range(begin+1,args.end+1):
        buf=[]
        last_times=live.times.copy()
        t=time.monotonic()
        with torch.no_grad():
            for _ in range(STEPS):
                x,c=obs
                d=policy.distribution(x)
                action=d.sample()
                value=policy.value(c)
                lp=d.log_prob(action).sum(-1)
                obs,reward,done=live.advance(action)
                buf.append((x,c,action,lp,d.loc,d.scale,value,reward,done))
            x,c,actions,old,means,std,val,reward,done=map(torch.stack,zip(*buf))
            adv=gae(reward,done,val,policy.value(obs[1]))
            target=adv+val
            adv=global_advantages(adv)
            recomputed=policy.distribution(x.flatten(0,1)).log_prob(actions.flatten(0,1)).sum(-1)
            torch.testing.assert_close(recomputed,old.flatten(),atol=3e-4,rtol=1e-5)
        collection=time.monotonic()-t
        flat=[v.flatten(0,1) for v in (x,c,actions,old,means,std,val,target,adv)]
        totals=[]
        sync=0.
        t=time.monotonic()
        for _ in range(5):
            ids=torch.randperm(n*STEPS,device="cuda").chunk(4)
            for ix in ids:
                m,dt=minibatch(policy,opt,[v[ix] for v in flat])
                totals.append(m)
                sync+=dt
        with torch.no_grad():
            pred=policy.value(flat[1])
            target=flat[7]
            ev_stats=reduce(torch.stack((target.sum(),target.square().sum(),(target-pred).sum(),(target-pred).square().sum())))
            count=n*STEPS*world()
            explained=1-(ev_stats[3]/count-(ev_stats[2]/count)**2)/(ev_stats[1]/count-(ev_stats[0]/count)**2).clamp_min(1e-8)
            policy.actor_norm.update(flat[0])
            policy.critic_norm.update(flat[1])
            assert int(policy.actor_norm.count)==update*ENVS*STEPS
            behavior=reduce(torch.stack((reward.mean(),done.float().mean(),(actions.abs()>=1).float().mean())))/world()
            environment=reduce(live.env.metrics.clone())
            live.env.metrics.zero_()
        if rank()==0:
            metrics=dict(zip(("policy_loss","value_loss","entropy","kl","clip_fraction","actor_grad","critic_grad"),
                             torch.stack(totals).mean(0).tolist()))
            log(root/"training.jsonl",dict(update=update,interactions=update*count,seconds=time.monotonic()-wall,
                collection_seconds=collection,optimization_seconds=time.monotonic()-t,sync_host_seconds=sync,
                timing_host_seconds=dict(zip(("render","tactile_and_hand","encoding","simulation"),(live.times-last_times).tolist())),
                transitions_per_second=count/max(collection+time.monotonic()-t,.001),optimizer_lr=opt.param_groups[0]["lr"],
                reward=float(behavior[0]),done_fraction=float(behavior[1]),action_saturation=float(behavior[2]),
                native_episode_metrics=environment.tolist(),action_std=float(policy.std.mean().detach()),
                explained_variance=float(explained),peak_cuda_bytes=torch.cuda.max_memory_allocated(),**metrics))
            print(f"update {update}/{args.end} interactions={update*count}",flush=True)
        if update in (1,10,args.end) or update%20==0:
            assert fingerprint(live.model)==live.hash
            if world()>1:
                hashes=[None]*world()
                dist.all_gather_object(hashes,fingerprint(policy))
                assert len(set(hashes))==1
                states=[None]*world()
                dist.all_gather_object(states,torch.cuda.get_rng_state())
            else:
                states=[torch.cuda.get_rng_state()]
            if rank()==0:
                filename=f"update-{update:04}.pt"
                write_pt(ck/filename,dict(update=update,world=world(),encoder_sha=live.hash,policy=policy.state_dict(),
                             optimizer=opt.state_dict(),rng=states,interactions=update*count))
                tmp=latest.with_suffix(".pending")
                tmp.write_text(filename)
                tmp.replace(latest)
                if update==11 or update==20 and not (root/"production-started.json").exists():
                    atomic(root/"production-started.json",dict(update=update,interactions=update*count))
        if update==10:
            from .evaluate import quick
            summary=quick(live,policy,31002,32)
            if rank()==0:
                atomic(root/"smoke-complete.json",dict(updated=summary,updates=10,interactions=10*count,
                       frozen=True,distributed_replicas_synchronized=True))
            wait=time.monotonic()+3600
            peer=root.parent/("J1_PPO_DDP2" if args.arm=="S0" else "S0_PPO_SINGLE")
            while not (peer/"smoke-complete.json").exists():
                if time.monotonic()>wait:
                    raise TimeoutError("The peer arm did not pass its smoke tests")
                time.sleep(5)
            obs=live.reset(SEED+10+rank()*997)
            wall=time.monotonic()
        if update==11 and rank()==0:
            atomic(root/"production-started.json",dict(update=update,interactions=update*count))
    if rank()==0:
        atomic(root/f"stage-{args.end}-trained.json",dict(update=args.end,encoder_sha=live.hash,interactions=args.end*ENVS*STEPS))


def main(args):
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    size=int(os.getenv("CONTROL_WORLD","1"))
    if size>1:
        dist.init_process_group("nccl",device_id=torch.device("cuda:0"))
    root=args.output
    root.mkdir(parents=True,exist_ok=True)
    path=SOURCE/args.arm/"step-05000.pt"
    if args.mode!="train":
        from .evaluate import run
        run(args,path)
    else:
        synthetic()
        live=Live(ENVS//world(),SEED+rank()*997,path)
        if not (root/"smoke-complete.json").exists():
            from .evaluate import quick
            audit(live,root)
            torch.manual_seed(SEED)
            initial=quick(live,Policy().cuda(),31002,32)
            if rank()==0:
                atomic(root/"smoke-initial.json",initial)
        if rank()==0:
            atomic(root/"config.json",dict(arm=args.arm,job=os.getenv("SLURM_JOB_ID"),encoder=str(path),checkpoint_sha256=sha(path),
                 encoder_sha=live.hash,gpu=torch.cuda.get_device_name(),world=world(),envs=ENVS,steps=STEPS,epochs=5,
                 global_minibatch=8192,gamma=.99,lam=.95,clip=.2,value=1.,entropy=.005,lr=.0005,desired_kl=.016,
                 finite_horizon=True,seed=SEED,actor=[183,256,256,16],critic=[146,1024,512,256,128,1],mask_quarters=0))
        train(args,live)
    if world()>1:
        dist.destroy_process_group()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("arm",choices=("S0","J1"))
    parser.add_argument("output",type=Path)
    parser.add_argument("mode",choices=("train","development","locked","privileged"))
    parser.add_argument("--end",type=int,default=160)
    a=parser.parse_args()
    from scripts.tactile_gawm.sim import launch
    launch(main,a)

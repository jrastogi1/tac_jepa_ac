"""Recurrent joint PPO and representation optimization with bounded raw rollouts."""
import math
from pathlib import Path
import time

import numpy as np
import torch

from scripts.active_tactile_stage1.model import chord, degrees, matrix, mlp, rotation
from scripts.full_vision_control.live import Live
from scripts.full_vision_control.ppo import ENVS,SEED,STEPS,Policy,gae,global_advantages,fingerprint
from scripts.progressive_masking_lewm.offline import atomic,log,read,write_pt
from scripts.representation_qualification.data import episode,pools,tensor_batch,labels
from scripts.representation_qualification.model import jepa,losses,masks
from .cleanup import SOURCE,PROTECTED,DIGEST
from .reward import Reward

SEQ=16
MICRO=16
AUX_STEPS=48
FIELDS=("rgb","touch","kin","reset","hidden","goal","time","critic","actor","action","applied",
        "logp","mean","std","value","reward","done","timeout","parts","world","geom","position","increment","accum")


class Online(Live):
    def __init__(self,n,seed,source,train_reward=True):
        super().__init__(n,seed,source)
        self.model.requires_grad_(True).train()
        self.head.requires_grad_(True).train()
        self.objective=Reward(self.env) if train_reward else None
        if train_reward:
            self.env._get_rewards=self.objective.step
        state=torch.load(source,weights_only=True,map_location="cpu")
        self.ema=self.predictor=None
        if state["ema"] is not None:
            import copy
            self.ema=copy.deepcopy(self.model).eval().requires_grad_(False)
            self.ema.load_state_dict(state["ema"])
            self.predictor=mlp(128,256,256,128).cuda()
            self.predictor.load_state_dict(state["predictor"])

    def reset(self,seed,bank=None):
        obs=super().reset(seed,bank)
        self.previous_world=self.env.object_rot.clone()
        return obs

    @torch.no_grad()
    def raw(self):
        e=self.env
        q=rotation(e.object_rot)
        palm_q=e.hand.data.body_link_quat_w[:,self.palm]
        palm_x=e.hand.data.body_link_pos_w[:,self.palm]-e.scene.env_origins
        prev=rotation(self.previous_world)
        inc=q@prev.transpose(-1,-2)
        inc[self.first]=torch.eye(3,device=q.device)
        h=self.hidden_before
        if h is None:
            h=torch.zeros_like(self.hidden)
        return (self.rgb,self.raw_tactile,self.raw_kin,self.first.clone(),h[0],self.goal,
                (e.episode_length_buf/600.).clamp(0,1)[:,None],self.native,
                q,rotation(palm_q).transpose(-1,-2)@q,self.inverse(palm_q,e.object_pos-palm_x),inc,
                q@rotation(self.reset_world).transpose(-1,-2))

    @torch.no_grad()
    def diagnostic(self):
        common=super().diagnostic()
        estimated=matrix(self.head(self.z)["incremental"])
        q=rotation(self.env.object_rot)
        true=q@rotation(self.previous_world).transpose(-1,-2)
        true[self.first]=torch.eye(3,device=q.device)
        return torch.cat((common,degrees(estimated,true)[:,None]),-1)

    def advance(self,action):
        self.previous_world=self.env.object_rot.clone()
        if self.objective is not None:
            self.objective.prepare(self.first)
        result=super().advance(action)
        if self.objective is not None:
            torch.testing.assert_close(result[1],self.objective.parts.sum(-1),atol=1e-6,rtol=0)
        return result


def recurrent(model,rgb,touch,kin,reset,h,mask=None):
    if mask is None:
        mask=torch.zeros((len(rgb),2,128,128),device=rgb.device,dtype=torch.bool)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        fused=model.features(rgb,touch,kin,mask).float()
        if not bool(reset[:,1:].any()):
            return run_gru(model,fused,h.masked_fill(reset[:,0][None,:,None],0))
        outputs=[]
        # Reset each lane before consuming its reset observation.
        for t in range(fused.shape[1]):
            z,h=run_gru(model,fused[:,t:t+1],h.masked_fill(reset[:,t][None,:,None],0))
            outputs.append(z)
        return torch.cat(outputs,1),h


def run_gru(model,fused,h):
    out,h=model.gru(fused,h)
    return model.latent(out).float(),h


def fetch(buf,starts,lanes,fields,length=SEQ):
    time_idx=starts[:,None]+torch.arange(length,device=starts.device)
    return {k:buf[k][time_idx.to(buf[k].device),lanes[:,None].to(buf[k].device)].cuda()
            for k in fields}


def encode_rollout(live,buf,starts,lanes):
    h=buf["hidden"][starts,lanes].unsqueeze(0)
    raw=("rgb","touch","kin","reset")
    if int(starts[0]) and bool((starts>0).all()):
        previous=(starts-SEQ).clamp_min(0)
        with torch.no_grad():
            warm=fetch(buf,previous,lanes,raw)
            _,h=recurrent(live.model,*(warm[k] for k in raw),buf["hidden"][previous,lanes].unsqueeze(0))
    chunk=fetch(buf,starts,lanes,raw)
    return recurrent(live.model,*(chunk[k] for k in raw),h)[0]


def collect(live,policy,obs):
    buffer={}
    if not hasattr(live,"rewards_by_episode"):
        live.rewards_by_episode=torch.zeros(live.n,3,device="cuda")
    episode_returns=live.rewards_by_episode
    returns=[]
    for t in range(STEPS):
        raw=live.raw()
        x,c=obs
        dist=policy.distribution(x)
        a=dist.sample()
        val=policy.value(c)
        lp=dist.log_prob(a).sum(-1)
        obs,r,done=live.advance(a)
        parts=live.objective.parts
        episode_returns+=parts
        if done.any():
            returns.extend(episode_returns[done].tolist())
            episode_returns[done]=0
        values=(*raw[:8],x,a,a.clamp(-1,1),lp,dist.loc,dist.scale,val,r,done,
                torch.zeros_like(done),parts,*raw[8:])
        for k,v in zip(FIELDS,values):
            if t==0:
                buffer[k]=torch.empty((STEPS,*v.shape),dtype=v.dtype,device="cpu" if k=="rgb" else v.device)
            buffer[k][t].copy_(v)
    adv=gae(buffer["reward"],buffer["done"],buffer["value"],policy.value(obs[1]))
    buffer["bootstrap"]=policy.value(obs[1])
    buffer["target"]=adv+buffer["value"]
    buffer["adv"]=global_advantages(adv)
    return buffer,obs,returns


def groups(live,policy):
    return {"actor":list(policy.actor.parameters()),"visual":list(live.model.visual.parameters()),
            "tactile":list(live.model.touch.parameters()),"hand":list(live.model.hand.parameters()),
            "fusion":list(live.model.fuse.parameters()),"gru":list(live.model.gru.parameters()),
            "latent":list(live.model.latent.parameters())}


def norms(loss,parameters):
    vals={}
    for key,p in parameters.items():
        grad=torch.autograd.grad(loss,p,retain_graph=True,allow_unused=True)
        vals[key]=math.sqrt(sum(float(g.detach().float().square().sum()) for g in grad if g is not None))
    return vals


def ppo_loss(live,policy,buf,starts,lanes):
    z=encode_rollout(live,buf,starts,lanes)
    rows=fetch(buf,starts,lanes,("goal","time","kin","critic","action","logp","mean","std","value","adv","target"))
    d=policy.distribution(live.actor(torch.cat((z,rows["kin"]),-1),rows["goal"],rows["time"]))
    delta=d.log_prob(rows["action"]).sum(-1)-rows["logp"]
    ratio=delta.exp()
    val=policy.value(rows["critic"])
    pl=torch.maximum(-rows["adv"]*ratio,-rows["adv"]*ratio.clamp(.8,1.2)).mean()
    vl=torch.maximum((val-rows["target"]).square(),
                     (rows["value"]+(val-rows["value"]).clamp(-.2,.2)-rows["target"]).square()).mean()
    entropy=d.entropy().sum(-1).mean()
    kl=(torch.log(d.scale/rows["std"]+1e-5)+(rows["std"].square()+(rows["mean"]-d.loc).square())/
        (2*d.scale.square())-.5).sum(-1).mean()
    return pl,vl,entropy,kl,((ratio-1).abs()>.2).float().mean(),delta


class Auxiliary:
    def __init__(self):
        self.pools=pools("train")
        self.rng=np.random.default_rng(SEED+15)
        self.recent=[]

    def sample(self,buf):
        rows=[episode(p[int(self.rng.integers(len(p)))]["path"]) for p in self.pools]
        offline,valid=tensor_batch(rows,[0]*len(rows),AUX_STEPS,"cuda")
        physical=labels(offline)
        reset=torch.zeros_like(valid)
        reset[:,0]=True
        yield (offline["rgb"],offline["f6"],torch.cat([offline[k] for k in ("joint_pos","joint_vel","previous")],-1),
               reset,valid,physical,rotation(offline["accum"]))
        available=buf["reset"][:STEPS-AUX_STEPS+1].nonzero()
        if len(available):
            ids=torch.randint(len(available),(4,),device="cuda")
            starts,lanes=available[ids].T
            d=fetch(buf,starts,lanes,("rgb","touch","kin","reset","world","geom","position","increment","accum"),AUX_STEPS)
            self.recent=(self.recent+[d])[-3:]
        else:
            assert self.recent,"No reset-aligned on-policy replay available"
            d=self.recent[int(self.rng.integers(len(self.recent)))]
        v=d["reset"].long().cumsum(1)==1
        yield (d["rgb"],d["touch"],d["kin"],d["reset"],v,
               dict(absolute=d["world"],geometry=d["geom"],position=d["position"],incremental=d["increment"]),d["accum"])

    def objective(self,live,buf):
        physical={}
        loss_jepa=0
        for rgb,touch,kin,reset,valid,target,accum in self.sample(buf):
            h=torch.zeros(1,len(rgb),256,device=rgb.device)
            z,_=recurrent(live.model,rgb,touch,kin,reset,h)
            pred=live.head(z)
            p=losses(pred,target,valid,live.stats,live.sym)
            r=matrix(pred["absolute"])
            explicit=r@r[:,:1].transpose(-1,-2)
            p["accumulated"]=chord(explicit,accum)[valid].mean()
            for k,v in p.items():
                physical[k]=physical.get(k,0)+.5*v
            if live.ema is not None:
                levels=self.rng.integers(0,5,len(rgb)).tolist()
                masked=masks(self.rng.integers(2**31,size=len(rgb)).tolist(),levels,"cuda")
                ctx,_=recurrent(live.model,rgb,touch,kin,reset,h,masked)
                with torch.no_grad():
                    full,_=recurrent(live.ema,rgb,touch,kin,reset,h)
                loss_jepa+=.5*jepa(live.predictor(ctx),full,valid)[0]
        return physical,loss_jepa


def optimize(live,policy,opt,buf,aux,update,weights):
    grid=torch.arange(STEPS//SEQ*live.n,device="cuda")
    elapsed=time.monotonic()
    logs=[]
    grad=None
    ratio_check=None
    for epoch in range(5):
        for mb,ids in enumerate(grid[torch.randperm(len(grid),device="cuda")].chunk(4)):
            opt.zero_grad(set_to_none=True)
            sums=torch.zeros(5,device="cuda")
            for i,index in enumerate(ids.split(MICRO)):
                # Group by block to apply the burn-in only where real history exists.
                for selection in (index[index<live.n],index[index>=live.n]):
                    if not len(selection):
                        continue
                    pl,vl,en,kl,clip,delta=ppo_loss(live,policy,buf,selection//live.n*SEQ,selection%live.n)
                    if update in (1,11) and epoch==0 and mb==0:
                        q=float(delta.detach().abs().max())
                        assert q<.025,("Old likelihood mismatch",q)
                        ratio_check=max(ratio_check or 0,q)
                    if (update==1 or update%20==0) and epoch==0 and mb==0 and grad is None:
                        grad={"ppo":norms(pl,groups(live,policy))}
                        if update==1:
                            assert all(v>0 for v in grad["ppo"].values()),grad
                    weight=len(selection)/len(ids)
                    ((pl+vl-.005*en)*weight).backward()
                    sums+=torch.stack((pl,vl,en,kl,clip)).detach()*weight
            terms,je=aux.objective(live,buf)
            phys=sum(terms.values())
            if (update==1 or update%20==0) and epoch==0 and mb==0:
                shared={k:v for k,v in groups(live,policy).items() if k!="actor"}
                grad["physical"]=norms(phys,shared)
                if live.ema is not None:
                    grad["jepa"]=norms(je,shared)
                def RMS(it): return sum(v*v for v in it)**.5
                pnorm=RMS(grad["ppo"][k] for k in shared)
                for j,key in enumerate(("physical","jepa")):
                    if key in grad:
                        magnitude=RMS(grad[key].values())
                        if update==1 and weights[j]*magnitude>4*pnorm:
                            weights[j]=4*pnorm/max(magnitude,1e-12)
                        grad[f"weighted_{key}_to_ppo"]=weights[j]*magnitude/max(pnorm,1e-12)
            (weights[0]*phys+weights[1]*je).backward()
            k=float(sums[3])
            old=opt.param_groups[0]["lr"]
            lr=max(1e-5,old/1.5) if k>.032 else min(.01,old*1.5) if 0<k<.008 else old
            opt.param_groups[0]["lr"]=lr
            opt.param_groups[1]["lr"]=lr*.1
            torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]],1,error_if_nonfinite=True)
            opt.step()
            if live.ema is not None:
                assert all(p.grad is None for p in live.ema.parameters())
                with torch.no_grad():
                    torch._foreach_lerp_(list(live.ema.parameters()),list(live.model.parameters()),.0005)
            logs.append([*sums.cpu().tolist(),float(phys.detach()),float(je.detach()) if live.ema is not None else 0.,
                         {k:float(v.detach()) for k,v in terms.items()}])
    avg=np.asarray([row[:-1] for row in logs]).mean(0)
    metrics=dict(zip(("policy_loss","value_loss","entropy","kl","clip_fraction","physical","jepa"),avg.tolist()))
    metrics["physical_heads"]={k:float(np.mean([x[-1][k] for x in logs])) for k in logs[0][-1]}
    return metrics,grad,ratio_check,time.monotonic()-elapsed


def modules(live,policy):
    return dict(policy=policy,encoder=live.model,physical=live.head,
                **({"ema":live.ema,"predictor":live.predictor} if live.ema is not None else {}))


def load_state(path,live,policy):
    saved=torch.load(path,map_location="cuda",weights_only=True)
    for name,model in modules(live,policy).items():
        model.load_state_dict(saved[name])
    return saved


def save(path,update,live,policy,opt,weights,aux):
    temp=path.with_suffix(".pending")
    torch.save(dict(update=update,interactions=update*ENVS*STEPS,
                    optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),cpu_rng=torch.get_rng_state(),
                    numpy=aux.rng.bit_generator.state,weights=weights,
                    lr=[g["lr"] for g in opt.param_groups],
                    **{k:v.state_dict() for k,v in modules(live,policy).items()}),temp)
    check=torch.load(temp,map_location="cpu",weights_only=True)
    assert check["update"]==update and check["optimizer"]["state"] and check["encoder"]
    temp.replace(path)


@torch.no_grad()
def refresh(live,policy,buf,obs):
    fields=("rgb","touch","kin","reset")
    starts=torch.full((live.n,),STEPS-SEQ,device="cuda",dtype=torch.long)
    refreshed_before=torch.empty_like(live.hidden)
    for lanes in torch.arange(live.n,device="cuda").split(16):
        history=fetch(buf,starts[lanes],lanes,fields)
        _,h=recurrent(live.model,*(history[k] for k in fields),buf["hidden"][-SEQ,lanes].unsqueeze(0))
        refreshed_before[:,lanes]=h
        z,h=recurrent(live.model,live.rgb[lanes,None],live.raw_tactile[lanes,None],
                     live.raw_kin[lanes,None],live.first[lanes,None],h)
        live.hidden[:,lanes]=h
        live.z[lanes]=z[:,0]
    live.hidden_before=refreshed_before
    return live.actor(torch.cat((live.z,live.raw_kin),-1),live.goal,obs[0][:,-1:]),obs[1]


def train(args,source):
    root=args.output
    live=Online(ENVS,SEED,source)
    torch.manual_seed(SEED)
    policy=Policy().cuda()
    aux_params=list(live.head.parameters())
    if live.predictor is not None:
        aux_params+=list(live.predictor.parameters())
    optimizer=torch.optim.AdamW([
        dict(params=policy.parameters(),lr=.0005,weight_decay=0),
        dict(params=live.model.parameters(),lr=.00005,weight_decay=.0001),
        dict(params=aux_params,lr=.0001,weight_decay=.0001),
    ])
    auxiliary=Auxiliary()
    checkpoint=root/"latest.pt"
    weights=[.1,.1 if live.ema is not None else 0.]
    begin=0
    if checkpoint.exists():
        saved=load_state(checkpoint,live,policy)
        optimizer.load_state_dict(saved["optimizer"])
        auxiliary.rng.bit_generator.state=saved["numpy"]
        weights=saved["weights"]
        begin=saved["update"]
        assert [g["lr"] for g in optimizer.param_groups]==saved["lr"]
        assert math.isclose(saved["lr"][1]*10,saved["lr"][0],rel_tol=1e-6)
        assert all(s["step"]>0 for s in optimizer.state.values())
        pretrained=torch.load(source,map_location="cuda",weights_only=True)["model"]
        for name,value in live.model.named_buffers():
            if name in pretrained:
                torch.testing.assert_close(value,pretrained[name],atol=0,rtol=0)
        atomic(root/f"restored-{begin}.json",dict(update=begin,optimizer_present=True,normalization_unchanged=True,lrs=saved["lr"]))
    assert args.end>=begin
    atomic(root/"config.json",dict(arm=args.arm,encoder=str(source),global_envs=ENVS,rollout=STEPS,
           sequence=SEQ,burn_in=SEQ,microbatch=MICRO,epochs=5,minibatches=4,seed=SEED,
           lr=[.0005,.00005,.0001],gamma=.99,lam=.95,clip=.2,entropy=.005,
           goal_tolerance=.4,evaluation_tolerance_degrees=5,job=args.job,device=torch.cuda.get_device_name(),
           initial_encoder_hash=live.hash))
    obs=live.reset(SEED+begin)
    if begin:
        torch.cuda.set_rng_state(saved["rng"].cpu())
        if "cpu_rng" in saved:
            torch.set_rng_state(saved["cpu_rng"].cpu())
    timer=time.monotonic()
    ref_hash=fingerprint(live.model)
    for update in range(begin+1,args.end+1):
        started=time.monotonic()
        with torch.no_grad():
            buf,obs,episodes=collect(live,policy,obs)
        rollout_sec=time.monotonic()-started
        metrics,grad,ratio,opt_sec=optimize(live,policy,optimizer,buf,auxiliary,update,weights)
        with torch.no_grad():
            x=fetch(buf,torch.zeros(16,dtype=torch.long,device="cuda"),
                    torch.arange(16,device="cuda"),("rgb","touch","kin","reset","goal","time"))
            z,_=recurrent(live.model,x["rgb"],x["touch"],x["kin"],x["reset"],buf["hidden"][0,:16].unsqueeze(0))
            policy.actor_norm.update(buf["actor"].flatten(0,1))
            policy.critic_norm.update(buf["critic"].flatten(0,1))
            obs=refresh(live,policy,buf,obs)
            parts=buf["parts"]
            signed=parts[...,0]
            goal_matrix=matrix(buf["goal"])
            goal_deg=torch.acos(((goal_matrix.diagonal(dim1=-1,dim2=-2).sum(-1)-1)/2).clamp(-1,1)).rad2deg()
            by_angle={}
            for low,high in ((0,1),(1,45),(45,90),(90,135),(135,179.9),(179.9,181)):
                keep=(goal_deg>=low)&(goal_deg<high)
                by_angle[f"{low:g}-{high:g}"]=dict(n=int(keep.sum()),sum=parts[keep].sum(0).tolist())
            if update%5==0 or update==1:
                distance=math.sqrt(sum(float((x-y).float().square().sum())
                                             for x,y in zip(live.model.parameters(),live.ema.parameters()))) if live.ema is not None else None
                eig=torch.linalg.eigvalsh(torch.cov(z.flatten(0,1).T)).clamp_min(0)
                pr=eig/eig.sum().clamp_min(1e-12)
                rank=float((-pr*pr.clamp_min(1e-12).log()).sum().exp()) if eig.sum()>0 else 0.
            else:
                distance=rank=None
        row=dict(update=update,interactions=update*ENVS*STEPS,seconds=time.monotonic()-timer,
                 collection_seconds=rollout_sec,optimization_seconds=opt_sec,
                 transitions_per_second=ENVS*STEPS/(time.monotonic()-started),
                 peak_cuda_bytes=torch.cuda.max_memory_allocated(),lr=[g["lr"] for g in optimizer.param_groups],
                 weights=weights,reward_mean=float(buf["reward"].mean()),
                 reward_components=parts.mean((0,1)).tolist(),completed_episode_components=episodes,
                 fraction_positive=float((signed>0).float().mean()),fraction_negative=float((signed<0).float().mean()),
                 mean_positive=float(signed.clamp_min(0).sum()/(signed>0).sum().clamp_min(1)),
                 mean_negative=float(signed.clamp_max(0).sum()/(signed<0).sum().clamp_min(1)),
                 acquisitions=int((parts[...,1]>0).sum()),drop_failures=int((parts[...,2]<0).sum()),
                 ema_distance=distance,effective_rank=rank,latent_variance=float(z.var(dim=(0,1)).mean()),
                 gradients=grad,old_log_probability_delta=ratio,reward_by_angle=by_angle,**metrics)
        log(root/"training.jsonl",row)
        print(f"{args.arm} recurrent PPO update {update}/{args.end}  {row['transitions_per_second']:.1f} transitions/s",flush=True)
        save(checkpoint,update,live,policy,optimizer,weights,auxiliary)
        if update==1:
            assert fingerprint(live.model)!=ref_hash
            assert grad is not None
            atomic(root/"gradient-check.json",dict(gradients=grad,ratio=ratio,weights=weights))
        if update==11:
            atomic(root/"production-started.json",dict(update=11,interactions=update*ENVS*STEPS))
    if args.end==10:
        saved=load_state(checkpoint,live,policy)
        optimizer.load_state_dict(saved["optimizer"])
        assert saved["update"]==10 and all(s["step"]>0 for s in optimizer.state.values())
        initial=torch.load(source,map_location="cuda",weights_only=True)["model"]
        for name,value in live.model.named_buffers():
            if name in initial:
                torch.testing.assert_close(value,initial[name],rtol=0,atol=0)
        atomic(root/"smoke-restore.json",dict(optimizer_restored=True,encoder_normalizers_identical=True,
                                              gradient_check=read(root/"gradient-check.json")))
    original=torch.load(source,map_location="cpu",weights_only=True)["model"]
    change=math.sqrt(sum(float((v.detach().cpu()-original[k]).float().square().sum())
                         for k,v in live.model.named_parameters()))
    atomic(root/f"trained-{args.end}.json",dict(update=args.end,interactions=args.end*ENVS*STEPS,
                                              encoder_sha=fingerprint(live.model),encoder_l2_change=change))

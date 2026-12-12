"""Bounded matched-state action-supervision pilot with an independent test bank."""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

from scripts.active_tactile_stage1.model import chord, degrees, rotation
from scripts.progressive_masking_lewm.offline import DATA, atomic, log, read, write_pt
from scripts.rotation_supervised_lewm.evaluate import stats
from scripts.rotation_supervised_lewm.train import masked
from scripts.tactile_gawm.sim import launch
from .grounded import Grounded
from .ranking import ResetReferencePlanner


def read_bank(path,device):
    banks=[]
    for f in sorted(path.glob("labels-*.npz")):
        with np.load(f) as data:
            banks.append({k:torch.as_tensor(data[k],device=device) for k in data.files})
    common=set.intersection(*(set(entry) for entry in banks))
    return {k:torch.cat([entry[k] for entry in banks]) for k in sorted(common)}


def decode(model,d):
    n,k=d["action"].shape[:2]
    expand=lambda x:x[:,None].expand(n,k,*x.shape[1:])
    z=model.imagine(expand(d["latent"]),expand(d["prior"]),expand(d["valid"]),d["action"])
    return model.decode(z)


def valid_steps(d):
    fail=d["failure"]
    prior=torch.cat((torch.zeros_like(fail[...,:1]),fail[...,:-1]),-1).cummax(-1).values
    matched=d["matched"][...,None]
    return matched & ~prior & ~fail,matched & ~prior


def objective(model,d,effect_scale=8.):
    p=decode(model,d)
    valid,failure_valid=valid_steps(d)
    truth=rotation(d["orientation"])
    # The candidate-invariant starting-state error cancels in this comparison.
    same=valid & valid[:,:1]
    effect=p["accum"] @ p["accum"][:,:1].transpose(-1,-2)
    true_effect=truth @ truth[:,:1].transpose(-1,-2)
    delta=masked(chord(effect,true_effect)/effect_scale,same)
    accuracy=masked(chord(p["accum"],truth)/8,valid)
    risk=masked(torch.nn.functional.binary_cross_entropy_with_logits(
         p["fail"],d["failure"].float(),reduction="none"),failure_valid)
    boundary=masked((p["excursion"]-d["excursion"]).square(),valid) if "excursion" in d else delta.new_zeros(())
    return 5*delta+accuracy+risk+boundary,dict(action_effect=delta,rotation=accuracy,failure=risk,excursion=boundary)


@torch.no_grad()
def assess(model,bank):
    model.eval()
    summaries=[]
    effects=[]
    for i in range(len(bank["latent"])):
        d={k:v[i:i+1] for k,v in bank.items()}
        if d["matched"].sum()<4:
            continue
        p=decode(model,d)
        wrong=dict(d,action=d["action"].roll(1,1))
        p_wrong=decode(model,wrong)
        truth=rotation(d["orientation"])
        keep,_=valid_steps(d)
        use=keep & keep[:,:1]
        if use.any():
            actual=truth @ truth[:,:1].transpose(-1,-2)
            measured=p["accum"] @ p["accum"][:,:1].transpose(-1,-2)
            shuffled=p_wrong["accum"] @ p_wrong["accum"][:,:1].transpose(-1,-2)
            errors=[degrees(x,actual)[use] for x in (measured,shuffled,torch.eye(3,device=truth.device))]
            effects.extend(torch.stack(errors,-1).cpu().tolist())
        planner=ResetReferencePlanner(model,1)
        planner.z,planner.prior,planner.valid=d["latent"],d["prior"],d["valid"]
        planner.initial_pose=d["estimated_reset"]
        predicted,_=planner.score(d["action"],d["prior"][:,-1],d["goal"])
        bits=d["matched"][0]
        x=predicted[0,bits].cpu().numpy()
        y=d["cost"][0,bits].cpu().numpy()
        rho=float(spearmanr(x,y)[0]) if np.ptp(x)>0 and np.ptp(y)>0 else 0.
        summaries.append([rho,float(y[x.argmin()]),float(y.mean()),float(y.min())])
    if not summaries or not effects:
        return dict(states=len(summaries),enough_matched=False)
    ensemble=np.asarray(summaries)
    errors=np.asarray(effects)
    return dict(states=len(ensemble),enough_matched=len(ensemble)>=24,
        median_spearman=float(np.median(ensemble[:,0])),
        selected_cost=float(ensemble[:,1].mean()),random_cost=float(ensemble[:,2].mean()),
        oracle_cost=float(ensemble[:,3].mean()),
        effect={k:stats(errors[:,i]) for i,k in enumerate(("recorded","shuffled","zero"))})


def run(args):
    from scripts.rotation_supervised_lewm.simulator import counterfactual
    torch.set_num_threads(2)
    torch.manual_seed(34882)
    torch.cuda.set_device(0)
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/"complete.json").exists():
        return
    root=args.output.parent
    model=Grounded(read(DATA/"stats.json"),root/"absolute"/"best.pt").cuda(0).eval()
    # The joint pilot regressed measured pose. Keep its pretraining anchor
    # intact while isolating supervision for the effect of candidate actions.
    from scripts.progressive_masking_lewm.online import Simulation
    sim=Simulation(16,935723100)
    options=dict(archive=True,sim=sim)
    if args.early_only:
        options.update(prefixes=(0,0,0,8),duplicate_hold=True)
    counterfactual(model,args.output/"training-bank",935729100 if args.early_only else 935723100,
                   ResetReferencePlanner,**options)
    counterfactual(model,args.output/"held-out-bank",935730200 if args.early_only else 935724200,
                   ResetReferencePlanner,**options)
    train=read_bank(args.output/"training-bank","cuda:0")
    test=read_bank(args.output/"held-out-bank","cuda:0")
    baseline=assess(model,test)
    atomic(args.output/"baseline.json",baseline)
    if not baseline["enough_matched"]:
        atomic(args.output/"complete.json",dict(state="insufficient reproducible states",baseline=baseline))
        return
    model.encoder.requires_grad_(False)
    model.heads.requires_grad_(False)
    model.heads["fail"].requires_grad_(True)
    if "excursion" in train:
        model.heads["position"].requires_grad_(True)
    parameters=list(model.dynamics.parameters())+[p for p in model.heads.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(parameters,lr=8e-5,fused=True)
    before=copy.deepcopy(model.dynamics.state_dict())
    for step in range(1,301):
        model.dynamics.train()
        idx=torch.randint(len(train["latent"]),(4,),device="cuda:0")
        d={k:v[idx,:8] if k in {"action","orientation","failure","matched","cost","predicted","excursion"} else v[idx]
           for k,v in train.items()}
        total,parts=objective(model,d,effect_scale=.24 if args.early_only else 8.)
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        optimizer.step()
        if step==1 or step%50==0:
            log(args.output/"loss.jsonl",dict(update=step,total=float(total.detach()),
                 **{k:float(v.detach()) for k,v in parts.items()}))
    after=assess(model,test)
    write_pt(args.output/"diagnostic.pt",dict(model=model.state_dict(),updates=300,
             base="frozen pretrained sensory pose anchor",optimizer=optimizer.state_dict(),baseline_dynamics=before))
    passed=(after["enough_matched"] and after["median_spearman"]>=.4
            and after["selected_cost"]<after["random_cost"]
            and after["effect"]["recorded"]["mean"]<min(after["effect"]["zero"]["mean"],after["effect"]["shuffled"]["mean"]))
    result=dict(state="bounded action-supervision pilot complete",baseline=baseline,after=after,gate_passed=passed)
    atomic(args.output/"decision.json",result)
    if passed and "excursion" in train:
        from scripts.rotation_supervised_lewm.simulator import closed_loop
        from scripts.tactile_gawm.sim import goal_bank
        seed=935749100
        axes,angles=goal_bank(np.random.default_rng(seed),8,"mixed")
        angles[4:]=180
        bank=[dict(axis=axis.tolist(),angle=float(angle),kind="mixed" if i<4 else "half-turn")
              for i,(axis,angle) in enumerate(zip(axes,angles))]
        result["controller"]=closed_loop(model,args.output/"controller",bank,seed,
                                        planner_factory=ResetReferencePlanner,sim=sim)
    atomic(args.output/"complete.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--early-only",action="store_true")
    launch(run,p.parse_args())

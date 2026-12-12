"""Physically repeat reset-anchored histories before comparing candidate actions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from sim import TEACHER,Contact,FrozenTeacher,atomic,goal_bank,labels,launch,requests,reset_scene,sim
from jepa_tactile.tactile_gawm.model import Proposal,quaternion_matrix
from jepa_tactile.tactile_gawm.planning import costs,proposal_roll
from scripts.tactile_gawm.train import load_world


@torch.no_grad()
def run(a):
    from scipy.stats import rankdata
    torch.set_num_threads(2)
    world=load_world(a.world,"cuda")
    motor=Proposal().cuda().eval()
    ckpt=torch.load(a.proposal,map_location="cuda",weights_only=True)
    if Path(ckpt["source_world"]).resolve()!=a.world.resolve():
        raise ValueError("Different proposal encoder")
    motor.load_state_dict(ckpt["model"])
    teacher=FrozenTeacher(TEACHER,require_original=False).cuda().eval()
    n=160
    seed=a.seed
    env,vec=sim(n,seed,True,600)
    sensor=Contact(env,{"F6"},corrected_centroid=True)
    device=env.device
    axes,degrees=goal_bank(np.random.default_rng(seed),n,"mixed")
    goal=quaternion_matrix(requests(axes,degrees,device))
    terminal,score,drop,excursion=[],[],[],[]
    first=None
    recorded=[]
    # Repeat the same physical reset and deterministic prefix. Recompute all
    # sensor and recurrent history on each branch and reject divergent replay.
    for k in range(33):
        origin,position=reset_scene(env,vec,axes,degrees,seed)
        previous=torch.zeros(n,16,device=device)
        old=previous[:,None].expand(-1,3,-1).clone()
        hidden=context=None
        active=torch.ones(n,dtype=torch.bool,device=device)
        sequence=None
        prefix=[]
        last_error=torch.zeros(n,device=device)
        max_exc=torch.zeros_like(last_error)
        fell=torch.zeros_like(active)
        def capture(error,_,__,___):
            last_error.copy_(error)
            fell.logical_or_(env.reset_terminated)
            d=(env.object_pos-position).norm(dim=-1)
            max_exc.copy_(torch.maximum(max_exc,d))
        env.capture=capture
        rng=torch.Generator(device=device).manual_seed(578801+k)
        for t in range(a.prefix+10):
            obs=vec.get_observations()["policy"]
            tactile=sensor.sample()["F6"]
            if not t:
                tactile.zero_()
            z,hidden=world.observe(tactile[:,None],previous[:,None],hidden)
            context=z.expand(-1,3,-1) if context is None else torch.cat((context[:,1:],z),1)
            native=teacher(obs)
            if t<=a.prefix:
                prefix.append(torch.cat((obs[:, :45], tactile, previous),-1).cpu().numpy())
            if t==a.prefix:
                full=np.stack(prefix)
                if first is None:
                    first=full
                else:
                    if not np.allclose(full[:,active.cpu().numpy()],first[:,active.cpu().numpy()],atol=1e-4,rtol=1e-4):
                        raise RuntimeError("Reset and sensor prefix failed physical parity")
                elapsed=previous.new_full((n,1),t/600)
                reference=proposal_roll(world,motor,context,old,goal,elapsed,10)
                if k in (0,32):
                    sequence=reference
                elif k==1:
                    sequence=native.clamp(-1,1)[:,None].expand(-1,10,-1)
                else:
                    width=(.025,.05,.10,.20)[k%4]
                    dims=4 if k%3==0 else 16
                    perturb=torch.randn(n,10,dims,device=device,generator=rng)*width
                    if dims==4:
                        perturb=perturb.repeat_interleave(4,-1)
                    sequence=(reference+perturb).clamp(-1,1)
                prediction,_=costs(world,context,old,sequence,reference,goal)
                score.append(prediction.cpu().numpy())
            command=native if sequence is None else sequence[:,t-a.prefix]
            _,_,done,_=vec.step(command)
            active&=~done.bool()
            previous=command.clamp(-1,1)
            old=torch.cat((old[:,1:],previous[:,None]),1)
            if t==a.prefix-1:
                fell.zero_()
                max_exc.zero_()
                recorded.append(active.cpu().numpy().copy())
        env.capture=None
        terminal.append(last_error.cpu().numpy().copy())
        drop.append(fell.cpu().numpy().copy())
        excursion.append(max_exc.cpu().numpy().copy())
    errors,falls,dx,pred=map(np.stack,(terminal,drop,excursion,score))
    if not np.array_equal(falls[0],falls[-1]) or not np.allclose(errors[0],errors[-1],atol=.001) or not np.allclose(dx[0],dx[-1],atol=.0002):
        raise RuntimeError("Duplicate candidate failed physical repeatability")
    valid=np.stack(recorded).all(0) if recorded else np.ones(n,bool)
    actual=(errors[:32]/np.pi)**2+falls[:32]*2+dx[:32]
    rho=[]
    regret=[]
    recall=[]
    anchors=np.flatnonzero(valid)[:128]
    if len(anchors)!=128:
        raise RuntimeError(f"Only {len(anchors)} physically valid anchors")
    for i in anchors:
        x,y=rankdata(pred[:32,i]),rankdata(actual[:,i])
        if x.std()>0 and y.std()>0:
            rho.append(float(np.corrcoef(x,y)[0,1]))
        selected=int(pred[:32,i].argmin())
        regret.append(float(actual[selected,i]-actual[:,i].min()))
        recall.append(bool(selected in np.argsort(actual[:,i])[:5]))
    a.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output/"candidates.npz", terminal_rad=errors,drop=falls,excursion=dx,prediction=pred,valid=valid,selected=anchors)
    atomic(a.output/"complete.json",dict(n=len(anchors),valid_anchors=int(valid.sum()),anchor_candidates=n,pitch="reset-replayed fixed native prefix",
           candidates=32,prefix=a.prefix,duplicate_validated=True,mean_spearman=float(np.mean(rho)) if rho else None,
           mean_regret=float(np.mean(regret)) if regret else None,top5=float(np.mean(recall)) if recall else None))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world",type=Path,required=True)
    p.add_argument("--proposal",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--prefix",type=int,default=30)
    p.add_argument("--seed",type=int,default=577223)
    launch(run,p.parse_args())

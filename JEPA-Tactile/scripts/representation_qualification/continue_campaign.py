"""Evaluate existing checkpoints under the corrected protocol."""
import argparse
from pathlib import Path
import shutil
import os

import numpy as np
import torch

from scripts.progressive_masking_lewm.offline import DATA, atomic, read
from scripts.ap_teacher.runtime import PRIOR
from scripts.active_tactile_stage1.model import mlp, symmetry
from .data import AP, COHORTS, banks, episode, held_episode, pools, labels, tensor_batch
from .model import Encoder, Heads, masks, jepa, losses
from .evaluate import evaluate, errors, score, summary
from . import diagnostics as diag

ARMS=("S0","J0","J1")
STEPS=(0,500,1000,2000,3000,4000,5000)


def holdout():
    rows=[]
    for i,c in enumerate(COHORTS):
        meta=read(AP/"offline"/f"{i}-01.json")
        rows.extend((c,p,None) for p in meta["paths"])
    return rows


def models(source,arm,step,stats,prior):
    checkpoint=torch.load(source/arm/f"step-{step:05}.pt",map_location="cpu",weights_only=True)
    model=Encoder(stats,prior).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    native=predictor=ema=None
    if checkpoint["physical"] is not None:
        native=Heads(True).cuda().eval()
        native.load_state_dict(checkpoint["physical"])
    if checkpoint["ema"] is not None:
        ema=Encoder(stats,prior).cuda().eval().requires_grad_(False)
        ema.load_state_dict(checkpoint["ema"])
        predictor=mlp(128,256,256,128).cuda().eval()
        predictor.load_state_dict(checkpoint["predictor"])
    return model,native,predictor,ema


def gradient(model,native,predictor,ema,train,stats):
    model.gru.train()
    print("Gradient diagnostic using train-mode single-layer GRU",flush=True)
    totals={}
    syms=symmetry().cuda()
    groups={"visual":list(model.visual.parameters()),"fuse":list(model.fuse.parameters()),
            "tactile":list(model.touch.parameters()),"hand":list(model.hand.parameters()),
            "gru_latent":list(model.gru.parameters())+list(model.latent.parameters())}
    parameters=sum(groups.values(),[])
    for i,(_,path,_) in enumerate(train[:]):
        raw=episode(path)
        n=min(64,len(raw["world"]))
        batch,valid=tensor_batch([raw],[0],n,"cuda")
        kin=torch.cat([batch[k] for k in ("joint_pos","joint_vel","previous")],-1)
        args=(batch["rgb"],batch["f6"],kin)
        clean=masks([i],[0],"cuda")
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z,_=model(*args,clean)
            physical=sum(losses(native(z),labels(batch),valid,stats,syms).values())
            ctx,_=model(*args,masks([i],[i%5],"cuda"))
            with torch.no_grad():
                target,_=ema(*args,clean)
            je,_=jepa(predictor(ctx),target,valid)
        a=torch.autograd.grad(physical,parameters)
        b=torch.autograd.grad(je*.5,parameters)
        offset=0
        for group,params in groups.items():
            stop=offset+len(params)
            x,y=(torch.cat([t.float().flatten() for t in s[offset:stop]]) for s in (a,b))
            totals.setdefault(group,[]).append(dict(physical=float(x.norm()),weighted_jepa=float(y.norm()),
                       ratio=float(y.norm()/x.norm().clamp_min(1e-12)),cosine=float(torch.nn.functional.cosine_similarity(x,y,dim=0))))
            offset=stop
    return totals


def paired(x,y):
    rng=np.random.default_rng(7741)
    d=np.asarray(x)-np.asarray(y)
    sample=d[rng.integers(0,len(d),(10000,len(d)))].mean(1)
    return dict(n=len(d),difference=float(d.mean()),ci=np.quantile(sample,[.025,.975]).tolist())


def main(source,root,role):
    torch.set_num_threads(2)
    stats=read(DATA/"stats.json")
    diag.STATS=stats
    prior=torch.load(PRIOR,map_location="cpu",weights_only=True)["model"]
    train,dev=banks()
    final=holdout()
    assert len({x[1] for x in train+dev+final})==len(train+dev+final)
    train_manifest={r["path"]:r["reset_seed"] for cohort in pools("train") for r in cohort}
    held_seeds={read(AP/"offline"/f"{i}-{j:02}.json")["seed"] for i in range(4) for j in (0,1)}
    assert not held_seeds.intersection(train_manifest.values())
    root.mkdir(parents=True,exist_ok=True)
    atomic(root/f"role-{role}-config.json",dict(job=os.getenv("SLURM_JOB_ID"),gpu=torch.cuda.get_device_name(),train=train,dev=dev,holdout=final,seed=23871))
    if role==0:
        import unittest
        from .test_protocol import Protocol
        suite=unittest.defaultTestLoader.loadTestsFromTestCase(Protocol)
        tested=unittest.TextTestRunner(verbosity=2).run(suite)
        atomic(root/"numerical-tests.json",dict(tests=tested.testsRun,passed=tested.wasSuccessful(),
                                                failures=len(tested.failures),errors=len(tested.errors)))
        if not tested.wasSuccessful():
            raise RuntimeError("Masking and rotation protocol tests failed")
        archive=root/"invalid-mask-evaluations"
        archive.mkdir(exist_ok=True)
        for a in ARMS:
            (archive/a).mkdir(exist_ok=True)
            for p in (source/a).glob("probes-*.json"):
                if read(p).get("mask_protocol")!="integer-quarters-v2":
                    shutil.copy2(p,archive/a/p.name)
        for name in ("report.md","early-assessment.md","comparison.png","training-curves.png"):
            if (source/name).exists():
                shutil.copy2(source/name,archive/name)
        (archive/"INVALID.md").write_text("Legacy probe labels used 0, 6.25, 12.5, 18.75 and 25 percent masks. Historical blind claims from these files are invalid.\n")
    values={}
    for arm in ("J1","S0","J0"):
        assert read(source/arm/"complete.json")["steps"]==5000
        if role==0:
            destination=root/arm
            destination.mkdir(exist_ok=True)
            for step in STEPS:
                path=destination/f"probes-{step:05}.json"
                if path.exists() and len(read(path)["conditions"])==5:
                    continue
                model,native,predictor,ema=models(source,arm,step,stats,prior)
                evaluate(destination,step,model,predictor,ema,stats)
        model,native,predictor,ema=models(source,arm,5000,stats,prior)
        final_arm={}
        for level in range(5) if role==0 else (0,4):
            x=diag.collect(model,train,episode,level)
            test=diag.collect(model,dev,held_episode,level,predictor,ema)
            extra=diag.collect(model,final,held_episode,level,predictor,ema)
            result={}
            fields=("absolute","geometry","position","incremental","angular","linear")
            if role==0:
                @torch.no_grad()
                def heads_eval(head,items):
                    return [(c,raw,errors(head(z["context"]),y,y["accumulated"],stats)) for c,raw,z,y in items]
                if native is not None:
                    result["native"]={"dev":score(heads_eval(native,test)),"holdout":score(heads_eval(native,extra))}
                if level in (0,4):
                    subset=[row for i,row in enumerate(x) if i%12<6]
                    half=list(diag.fit(subset,fields))[-1][1]
                    result["24_episode_training_subset"]=score(heads_eval(half,extra))
                for budget,head in diag.fit(x,fields,(200,800) if level in (0,4) else (200,)):
                    d,h=heads_eval(head,test),heads_eval(head,extra)
                    result[str(budget)]={"dev":score(d),"holdout":score(h)}
                    if budget==200:
                        for bank,rows in (("dev",d),("holdout",h)):
                            result[str(budget)][bank+"_episode_means"]={
                                k:[float(row[2][k].mean()) for row in rows] for k in ("accumulated","geometry","position")}
                            result[str(budget)][bank+"_episode_means"]["position_rmse"]=[
                                float(row[2]["position"].square().mean().sqrt()) for row in rows]
            if role==1:
                head=list(diag.fit(x,fields))[-1][1]
                direct=list(diag.fit(x,("accumulated",)))[-1][1]
                for bank,items in (("dev",test),("holdout",extra)):
                    rows=diag.rotation_rows(head,items,direct)
                    result[bank]=diag.episode_details(rows)
                    result[bank]["active_motion"]={
                        k:summary(torch.cat([e[k][e["true_step"]>3] for _,_,e in rows]))
                        for k in ("R0","R1","R2","R3","identity","incremental_error","incremental_magnitude")}
                    result[bank]["R0_histogram_10deg"]=torch.histc(torch.cat([e["R0"] for _,_,e in rows]),18,0,180).cpu().tolist()
            if role==2:
                head=list(diag.fit(x,("geometry","position","initial_geometry","initial_position")))[-1][1]
                result["dev"]=diag.retrospective(head,test)
                result["holdout"]=diag.retrospective(head,extra)
                if level==4:
                    result["ablations"]={kind:diag.retrospective(head,diag.ablated(model,test,kind))
                                         for kind in ("removed","shuffled","no_previous","proprio_only")}
                    if ema is not None:
                        result["temporal_dev"]=diag.discrimination(test)
                        result["temporal_holdout"]=diag.discrimination(extra)
            final_arm[str(level)]=result
        if role==2 and arm=="J1":
            # cuDNN needs the training-mode GRU reserve for backward. The
            # single-layer GRU has zero dropout and no weights are updated.
            model.gru.train()
            try:
                final_arm["gradients"]=gradient(model,native,predictor,ema,train,stats)
            finally:
                model.gru.eval()
        if role in (1,2):
            earlier,_,pred_early,ema_early=models(source,arm,2000,stats,prior)
            x=diag.collect(earlier,train,episode,4)
            y=diag.collect(earlier,dev,held_episode,4,pred_early,ema_early)
            if role==1:
                head=list(diag.fit(x,fields))[-1][1]
                direct=list(diag.fit(x,("accumulated",)))[-1][1]
                final_arm["step2000_blind_dev"]=diag.episode_details(diag.rotation_rows(head,y,direct))
            else:
                head=list(diag.fit(x,("geometry","position","initial_geometry","initial_position")))[-1][1]
                final_arm["step2000_blind_dev"]=diag.retrospective(head,y)
                if ema_early is not None:
                    final_arm["step2000_temporal_dev"]=diag.discrimination(y)
        values[arm]=final_arm
        atomic(root/f"role-{role}.json",values)
    if role==0:
        bootstrap={}
        for level in range(5):
            x=values["J1"][str(level)]["200"]
            y=values["S0"][str(level)]["200"]
            bootstrap[str(level)]={bank:{key:paired(x[bank+"_episode_means"][key],y[bank+"_episode_means"][key])
                      for key in ("accumulated","geometry","position","position_rmse")} for bank in ("dev","holdout")}
        atomic(root/"bootstrap.json",bootstrap)
    atomic(root/f"role-{role}-complete.json",dict(arms=list(values)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("role",type=int)
    a=p.parse_args()
    main(a.source,a.root,a.role)

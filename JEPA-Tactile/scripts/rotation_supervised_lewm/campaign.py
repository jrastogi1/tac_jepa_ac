"""R-LeWM production workflow and evidence-based gate."""
import argparse
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from scripts.active_tactile_stage1.model import degrees, rotation
from scripts.progressive_masking_lewm.offline import DATA, atomic, preflight, read, sha, write_pt
from .evaluate import evaluate
from .model import CONTEXT, WIDTH, Model, SENSORS, sigreg
from .planner import Planner
from .train import fit

REFERENCE="82d99d120c196eb49f103f84b822975781f48025"


def setup():
    if torch.cuda.device_count()!=2:
        raise RuntimeError("R-LeWM expects exactly two assigned GPUs")
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.manual_seed(832010055)
    random.seed(832010055)
    torch.set_float32_matmul_precision("high")


def manifest(out):
    stats, splits=preflight(out)
    candidates=[r for shard in range(2) for r in read(out/"diverse"/f"shard-{shard}-complete.json")]
    diverse={k:[r for r in candidates if r["split"]==k] for k in splits}
    assert [len(diverse[k]) for k in ("train","validation","test")]==[384,64,64]
    seeds=[{r["reset_seed"] for r in v} for v in diverse.values()]
    assert sum(map(len,seeds))==len(set.union(*seeds))
    assert not set.union(*seeds)&{r["reset_seed"] for v in splits.values() for r in v}
    for row in candidates:
        if row["bytes"]!=Path(row["path"]).stat().st_size or row["sha256"]!=sha(Path(row["path"])):
            raise ValueError(f"Collection integrity error for {row['path']}")
    atomic(out/"diverse-manifest.json",diverse)
    atomic(out/"data-summary.json",{k:dict(episodes=len(v),failures=sum(r["drop"] for r in v),
                    frames=sum(r["frames"] for r in v)) for k,v in diverse.items()})
    return stats,splits,diverse


def numerical(model,out,device):
    previous=torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    model.eval()
    with torch.no_grad():
        q=rotation(torch.tensor([[.70710678,.70710678,0,0],[0.,0,1,0]],device=device))
        eye=torch.eye(3,device=device)
        torch.testing.assert_close(degrees(q[1],eye),eye.new_tensor(180.))
        assert not torch.allclose(q[0]@q[1],q[1]@q[0])
        z=torch.randn(2,CONTEXT,WIDTH,device=device)
        a=torch.randn(2,CONTEXT,16,device=device).clamp(-1,1)
        mask=torch.ones((2,CONTEXT),device=device,dtype=torch.bool)
        mask[:,:4]=False
        nextz=model.dynamics(z,a,mask)
        z_changed=z.clone()
        z_changed[:,:4]+=17
        a_changed=a.clone()
        a_changed[:,:4]-=2
        torch.testing.assert_close(model.dynamics(z_changed,a_changed,mask),nextz)
        outz=model.imagine(z,a[:,:-1],mask,a[:,[-1,-1]])
        torch.testing.assert_close(outz[:,0],nextz)
        assert torch.isfinite(outz).all()
        torch.testing.assert_close(model.decode(z,mask)["accum"][mask],eye.expand(int(mask.sum()),3,3))
        for r in model.decode(outz)["accum"].flatten(0,1):
            torch.testing.assert_close(r.T@r,eye,atol=2e-5,rtol=2e-5)
        planner=Planner(model,2,population=8,elites=2,iterations=1)
        frame=dict(rgb=torch.zeros(2,2,128,128,3,device=device,dtype=torch.uint8),
                   f6=z.new_zeros(2,576),joint_pos=z.new_zeros(2,16),joint_vel=z.new_zeros(2,16),
                   previous=z.new_zeros(2,16))
        latent=planner.observe(frame,frame["previous"])
        command,_=planner.plan(frame["previous"],eye.expand(2,3,3))
        assert command.shape==(2,16) and command.abs().max()<=1 and latent.abs().sum()>0
        regular=torch.randn(64,8,WIDTH,device=device)
        valid=torch.ones((64,8),device=device,dtype=torch.bool)
        assert sigreg(regular,valid) < sigreg(torch.zeros_like(regular),valid)
    z=z.detach().requires_grad_(True)
    target=torch.randn_like(z).requires_grad_(True)
    physical=model.decode(model.dynamics(z,a,mask))["position"].square().mean()
    latent_loss=(model.dynamics(z,a,mask)-target[:,0]).square().mean()
    g=torch.autograd.grad(physical+latent_loss,(z,target,model.dynamics.project[-1].weight))
    assert all(torch.isfinite(x).all() and x.abs().sum()>0 for x in g)
    torch.set_float32_matmul_precision(previous)
    atomic(out/"numerical.json",dict(passed=True,device=str(device),
        tests=["noncommuting SO(3) and half-turn", "masked history and autoregressive action alignment",
               "valid rotation projection and reset identity", "sensor-only bounded CEM smoke",
               "SIGReg and predictor/context/target gradients"]))


def offline(args):
    setup()
    out=args.output
    stats,splits,diverse=manifest(out)
    model=Model(stats).cuda(0)
    atomic(out/"resolved.json",dict(reference=REFERENCE,reference_repository="https://github.com/lucas-maes/le-wm",
          seed=832010055,gpus=[torch.cuda.get_device_name(i) for i in range(2)],
          parameters=sum(p.numel() for p in model.parameters()),updates=25000,lanes=16,chunk=32,
          context=8,horizon=8,candidates=256,iterations=4,drop_weight=20,
          terminal_missing_observation="failure-only on predicted arrival",
          selection="development accumulated mean + 8-step relative motion mean + 10*(1-AUPRC) when defined"))
    numerical(model,out,torch.device("cuda:0"))
    over=out/"pilot"/"overfit"
    if not (over/"complete.json").exists():
        fit(Model(stats).cuda(0),splits["train"][:2],over,100,lanes=2,chunk=16,overfit=True)
    trial=out/"pilot"/"throughput"
    sources=[(.75,splits["train"]),(.25,diverse["train"])]
    if not (trial/"complete.json").exists():
        fit(Model(stats).cuda(0),sources,trial,1000)
    work=out/"offline"
    def validate(model,step):
        result=evaluate(model,splits["validation"][:24]+diverse["validation"][:8])
        failures=result["fail"]["average_precision"]
        score=result["accum"]["mean"]+result["relative_8"]["mean"]+10*(1-failures if failures is not None else 1)
        atomic(work/f"validation-{step:05}.json",result)
        return dict(selection=score,latent_mse=result["latent_mse"]["mean"])
    fit(model,sources,work,25000,validate=validate)
    final=work/"final.pt"
    if not final.exists():
        os.link(work/"latest.pt",final)
    checkpoint=work/"best.pt"
    state=torch.load(checkpoint,map_location="cuda:0",weights_only=True)
    model.load_state_dict(state["model"])
    for key in ("validation","test"):
        target=work/f"{key}-diagnostics.json"
        if not target.exists():
            atomic(target,evaluate(model,splits[key]+diverse[key]))
    atomic(out/"offline-complete.json",dict(checkpoint=str(checkpoint),sha256=sha(checkpoint),step=state["step"]))


def render_report(out,record):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    import json
    summary=out/"offline"/"validation-diagnostics.json"
    validation=read(summary)
    plots=out/"figures"
    plots.mkdir(exist_ok=True)
    logs=[json.loads(s) for s in (out/"offline"/"loss.jsonl").read_text().splitlines()]
    numbered=sorted((out/"offline").glob("validation-[0-9][0-9][0-9][0-9][0-9].json"))
    series=[
        ("loss",[r["update"] for r in logs],{"Total":[r["total"] for r in logs],"Latent":[r["latent"] for r in logs]}),
        ("orientation",[int(p.stem.split("-")[1]) for p in numbered],
         {"Mean error":[read(p)["accum"]["mean"] for p in numbered]}),
        ("open-loop",[1,2,4,8,16],
         {label:[validation[f"{key}_{h}"]["mean"] for h in (1,2,4,8,16)]
          for key,label in (("relative","R-LeWM"),("persistence","Zero motion"))}),
    ]
    for name,x,values in series:
        fig,ax=plt.subplots()
        for label,y in values.items():
            ax.plot(x,y,label=label)
        ax.set_xlabel("Decisions ahead" if name=="open-loop" else "Training update")
        ax.set_ylabel("Loss" if name=="loss" else "Rotation error (degrees)")
        ax.legend()
        fig.savefig(plots/f"{name}.png",dpi=150,bbox_inches="tight")
        atomic(plots/f"{name}.json",dict(x=x,series=values))
        plt.close(fig)
    result="passed" if record["qualified"] else "failed"
    lines=["# R-LeWM experimental report","",f"Full physical qualification {result}.","",
           f"Validation median accumulated rotation error was {validation['accum']['median']:.2f}°.",
           f"Validation p90 was {validation['accum']['p90']:.2f}°.",""]
    lines.extend(f"- {k.replace('_',' ')} {'passed' if v else 'failed'}" for k,v in record["criteria"].items())
    lines += ["", "Candidate scoring, matched-prefix tolerance and observed costs are recorded in the counterfactual bank.",
              "The model uses supervised physical heads and CEM. No learned motor actor was trained."]
    pending=out/"report.pending"
    pending.write_text("\n".join(lines)+"\n")
    pending.replace(out/"report.md")


def planning(args):
    from .simulator import closed_loop,counterfactual,development_bank,locked_bank
    setup()
    out=args.output
    model=Model(read(DATA/"stats.json")).cuda(0)
    offline_info=read(out/"offline-complete.json")
    checkpoint=Path(offline_info["checkpoint"])
    if sha(checkpoint)!=offline_info["sha256"]:
        raise ValueError("The selected offline checkpoint has changed")
    model.load_state_dict(torch.load(checkpoint,map_location="cuda:0",weights_only=True)["model"])
    dev=development_bank()
    atomic(out/"development-bank.json",dict(seed=833120001,episodes=dev))
    atomic(out/"locked-bank.json",dict(seed=839960000,episodes=locked_bank()))
    ranking=counterfactual(model,out/"counterfactual",835330100)
    validation=read(out/"offline"/"validation-diagnostics.json")
    failures=validation["fail"]
    criteria=dict(accumulated_median=validation["accum"]["median"]<=10,
                  accumulated_p90=validation["accum"]["p90"]<=25,
                  relative_motion=validation["relative_8"]["mean"]<validation["persistence_8"]["mean"],
                  recorded_beats_shuffle=validation["predicted_rotation"]["mean"]<validation["shuffled_rotation"]["mean"],
                  ranking=ranking["n"]>=32 and ranking["median_spearman"]>=.4,
                  candidate_pick=ranking["n"]>=32 and ranking["selected"]<ranking["random"],
                  failure_discrimination=failures["positives"]>=10 and failures["average_precision"]>failures["prevalence"],
                  numerical=read(out/"numerical.json")["passed"])
    qualification=dict(qualified=all(criteria.values()),criteria=criteria)
    atomic(out/"qualification.json",qualification)
    # Bounded diagnostic keeps registered production budget behind the gate.
    closed_loop(model,out/"pilot"/"planner",dev[:4],833120001,ticks=32)
    if not qualification["qualified"]:
        render_report(out,qualification)
        atomic(out/"complete.json",dict(state="stopped at physical qualification"))
        return
    original=read(DATA/"train-split.json")
    diverse=read(out/"diverse-manifest.json")["train"]
    first=closed_loop(model,out/"development-00",dev,833120001)
    candidates=[(first["all"]["success"]["rate"],first["all"]["retention"]["rate"],checkpoint)]
    past=[]
    for block in range(1,5):
        stage=out/f"adapt-{block:02}"
        closed_loop(model,stage/"collection",dev[:128],837510000+1000*block,record=True)
        past.extend(read(stage/"collection"/"replay.json"))
        weights=(.5,.25,.25) if block==1 else (.4,.2,.4)
        pools=list(zip(weights,(original,diverse,past)))
        fit(model,pools,stage/"train",2000,phase=block)
        path=stage/"train"/"latest.pt"
        model.load_state_dict(torch.load(path,map_location="cuda:0",weights_only=False)["model"])
        check=evaluate(model,read(DATA/"validation-split.json")[:24])
        atomic(stage/"physical-validation.json",check)
        if check["accum"]["median"]>10 or check["accum"]["p90"]>25:
            atomic(stage/"stopped.json",dict(reason="physical prediction qualification regressed"))
            break
        dev_ranking=counterfactual(model,stage/"counterfactual",835330100)
        if dev_ranking["n"]<32 or dev_ranking["median_spearman"]<.4 or dev_ranking["selected"]>=dev_ranking["random"]:
            atomic(stage/"stopped.json",dict(reason="candidate ranking qualification regressed"))
            break
        result=closed_loop(model,stage/"development",dev,833120001)
        candidates.append((result["all"]["success"]["rate"],result["all"]["retention"]["rate"],path))
    winner=max(candidates,key=lambda r:r[:2])[-1]
    atomic(out/"selection.json",dict(path=str(winner),sha256=sha(winner)))
    model.load_state_dict(torch.load(winner,map_location="cuda:0",weights_only=False)["model"])
    counterfactual(model,out/"locked-counterfactual",839990000)
    locked=closed_loop(model,out/"locked",locked_bank(),839960000)
    write_pt(out/"sensor-cem.pt",dict(model=model.state_dict(),stats=read(DATA/"stats.json"),
             planner=dict(horizon=8,population=256,elites=32,iterations=4,knot=2)))
    qualification["locked"]=locked
    render_report(out,qualification)
    atomic(out/"complete.json",dict(state="locked evaluation complete",checkpoint=str(winner)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=("offline","planning"))
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    if args.stage=="offline":
        offline(args)
    else:
        from scripts.tactile_gawm.sim import launch
        def run(options):
            try:
                planning(options)
            except SystemExit as error:
                if error.code==75:
                    os._exit(75)
                raise
        launch(run,args)

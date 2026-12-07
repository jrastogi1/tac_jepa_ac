"""Expand the supplied goal-control workstreams into sequential Slurm stages."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path("runs/tactile-goal-control-followup")
S=Path("scripts/tactile_goal_control")
V2=Path("runs/four-workstreams-v2")
R87=Path("runs/tactile-tracking-followup/relative-encoding/quat/step-000191.pt")
R382=Path("runs/tactile-literature-followup/r87-clean-production/update-00382.pt")
TARGET=Path("runs/four-workstreams/D/D2-target-500M/training/checkpoints/update-15259.pt")
STOCK=Path("runs/precision-ppo-followup-20261126/continuation/training/checkpoints/update-25000.pt")
STOCK20=Path("runs/precision-stock-production-20261124/segment-20000/checkpoints/update-20000.pt")
ARMS=("acted","masked","shuffled","scratch")
HEADS=("frozen","adapter-only","adapter-encoder","res05","res10","res20","final","full","random")


def prepare(plan):
    ROOT.mkdir(parents=True,exist_ok=True)
    config=ROOT/"configs"
    config.mkdir(exist_ok=True)
    rev=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    stages=[]
    def save(name,value):
        path=config/f"{name}.json"
        data=json.dumps(value,indent=2)+"\n"
        if path.is_file() and path.read_text()!=data:
            raise ValueError(f"Immutable configuration differs: {path}")
        path.write_text(data)
        return path
    def add(name, unit, budget, output, script=None, args=(), needs=(), checkpoint=None, state="evaluated", blocker=None,
            minimum_seconds=None):
        stages.append(dict(stage_id=name, stream=name[0], arm=name.split("-",1)[-1],training_seed=None,
                           evaluation_bank=None,parent_checkpoint=str(checkpoint) if checkpoint else None,
                           required=True, planned_budget=budget, unit=unit, output=str(output) if output else None,
                           expected_state=state, command=[str(script),*map(str,args)] if script else None,
                           prerequisites=list(needs), blocker=blocker, minimum_seconds=minimum_seconds))
    def pending(name,why):
        add(name,"unresolved",1,None,blocker=why)
    def eval_touch(name,ckpt,n=96,seed=942631,arm="acted",extra=(),needs=(),fixed=False):
        base=ROOT/name[0]/"rollouts"
        out=base/"evaluation/stock"/name/"complete.json"
        add(name,"trials",n if fixed else n*4,out,"scripts/four_workstreams/eval.py",
            ("--output",base,"--tag",name,"--checkpoint",ckpt,"--arm",arm,
             "--seed",seed,"--n",n,*extra),needs,checkpoint=ckpt)
        return out
    def native_eval(name,ckpt,upd,n=512,geometry="target",needs=(),extra=(),cohort="mixed",score=True):
        out=ROOT/name[0]/"rollouts"/name
        add(name,"trials",n,out/"complete.json","scripts/four_workstreams_v2/native_eval.py",
            ("--checkpoint",ckpt,"--update",upd,"--output",out,"--n",n,"--geometry",geometry,
             "--trace","metrics","--cohort",cohort,*extra),needs,checkpoint=ckpt)
        if score:
            horizon(name,out,(name,))
        return out/"complete.json"
    def horizon(name,out,needs=()):
        add(f"{name}-horizons","trials",512 if not needs else next(x["planned_budget"] for x in stages if x["stage_id"]==needs[0]),
            ROOT/"D/horizons"/f"{name}.json",S/"horizons.py",(out,ROOT/"D/horizons"/f"{name}.json"),needs)
    def native(name,source,start,count,schedule,geometry="target",envs=2048,needs=(),args=()):
        out=ROOT/name[0]/"training"/name
        points=range(start+763,start+count+1,763)
        source_args=("--resume",source) if start else ("--initialize",source)
        add(name,"decisions",count*envs*16,out/"complete.json","scripts/precision_ppo_followup/train.py",
            ("--output",out,"--revision",rev,"--geometry",geometry,"--num-envs",envs,
             "--end-update",start+count,"--schedule-file",schedule,"--verify-runtime",
             *source_args,"--extra-save-updates",*points,*args),needs,checkpoint=source,state="training_only",
             minimum_seconds=120)
        return out
    def choose(name,candidates,needs):
        out=ROOT/name[0]/f"{name}.json"
        args=["--out",out]
        for candidate in candidates:
            args+=["--candidate",*candidate]
        add(name,"selection",1,out,S/"rank_candidates.py",args,needs,state="engineering_validated")
        return out

    # A1 uses the same archived checkpoints at controlled alternative goal commands.
    a_models={"oracle":R87}
    old=Path("runs/four-workstreams/C/fit/seed-0")
    a_models.update({f"{arm}-offline":old/f"{arm}.pt" for arm in ("acted","masked")})
    for seed in range(3):
        a_models.update({f"{arm}-online-{seed}":V2/"C/shared"/f"seed-{seed}"/f"{arm}.pt" for arm in ARMS})
    swaps=(("y",0),("y",45),("y",-45),("y",90),("y",-90),("y",180),("x",90),("z",90))
    history=save("A1-models",{k:str(v) for k,v in a_models.items()})
    add("A1-fixed-history","histories",256,ROOT/"A/fixed-history.json",S/"fixed_history.py",
        (history,ROOT/"A/fixed-history.json"))
    for name,ckpt in a_models.items():
        arm="oracle" if name=="oracle" else name.split("-")[0]
        eval_touch(f"A1-general-{name}",ckpt,96,902631,arm)
        for axis,degree in swaps:
            eval_touch(f"A1-swap-{name}-{axis}{degree}",ckpt,256,931389,arm,
                       ("--fixed-goal",axis,degree),fixed=True)
    factorial={}
    for stage,information in zip(("A2","A3","A4","A5"),("jr","r","j","strict")):
        for interface in ("frozen","final"):
            name=f"{stage}-{interface}"
            dest=ROOT/"A/fits"/name
            ckpt=dest/"seed-0/acted.pt"
            add(name,"updates",5000,ckpt,"scripts/relative_touch/fit.py",
                ("--output",dest,"--arms","acted","--steps",5000,"--information",information,
                 "--interface",interface,"--objective","action","--lr",.0001,"--weight-decay",1e-5,"--wide"),
                state="training_only")
            factorial[name]=dict(checkpoint=str(ckpt))
            eval_touch(f"{name}-initial",ckpt,64,942631,needs=(name,))
    full=ROOT/"A/online"
    add("A2-A5-shared","queries",5013504,full/"seed-0/complete.json","scripts/relative_touch/online.py",
        ("--models",save("A2-A5-models",factorial),"--output",full,"--envs",1024,"--rounds",153,
         "--batch",32,"--objective","action","--lr",.0001,"--wide","--teacher-schedule",
         "--milestones",16,32,48,92,153),tuple(factorial),state="training_only")
    for name in factorial:
        for step in (16,32,48,92,153):
            ckpt=full/"seed-0"/(f"{name}.pt" if step==153 else f"{name}-round-{step}.pt")
            eval_touch(f"{name}-round-{step}",ckpt,128 if step in (48,153) else 64,942631,
                       needs=("A2-A5-shared",))
        eval_touch(f"{name}-hold",full/"seed-0"/f"{name}.pt",128,942632,
                   extra=("--fixed-goal","y",0),needs=("A2-A5-shared",),fixed=True)
    pending("A6-physically-settled","Settled-state restoration and tactile initialization adaptation are not implemented")
    pending("A7-estimation-substitution","Matched hand/rotation estimators, recursive training and physical substitution are not implemented")

    freeze=("all","encoder","memory","embedding","embedding-memory","embedding-head","memory-head","actor-all")
    for arm,mode in enumerate(freeze):
        name=f"B1-F{arm}"
        out=ROOT/"B/training"/name
        add(name,"updates",400,out/"complete.json","scripts/four_workstreams/motor.py",
            ("--checkpoint",R382,"--output",out,"--iterations",782,"--freeze",mode),state="training_only")
        for off in (0,10,25,50,75,100,200,300,400):
            ckpt=out/f"update-{382+off:05d}.pt" if off else R382
            eval_touch(f"{name}-eval-{off}",ckpt,128 if off==400 else 32,942633,"oracle",
                       needs=(name,) if off else ())
    out=ROOT/"B/training/B2"
    add("B2-replay","updates",150,out/"complete.json","scripts/four_workstreams/motor.py",
        ("--checkpoint",R382,"--output",out,"--iterations",532,"--collapse-replay"),state="training_only")
    for off in sorted(set(range(10,151,10))|set(range(40,111,5))):
        eval_touch(f"B2-eval-{off}",out/f"update-{382+off:05d}.pt",32,942633,"oracle",needs=("B2-replay",))
    pending("B2-gradient-replay-audit","Exact recurrent replay gradients and optimizer-step audit not implemented")
    pending("B3-native-wrapper","Feedforward custom wrapper and matched native PPO update-parity audit not implemented")
    for coefficient in (0,.1,1,10):
        pending(f"B4-reference-{coefficient}","Reference regression inside the PPO replay objective not implemented")
    for bound in (2,5,10,20):
        pending(f"B5-residual-{bound}","Residual likelihood and frozen-base action composition not implemented")
    pending("B6-noise-restricted","Requires trained compatible restricted and residual variants and matched perturbation banks")
    pending("B6-noise-residual","Residual PPO adapter not implemented")

    screen={}
    for arm in ("acted","masked","scratch"):
        for head in HEADS:
            screen[f"{arm}-{head}"]=dict(checkpoint=str(V2/"C/shared/seed-0"/f"{arm}.pt"),interface=head)
    output=ROOT/"C/shared"
    add("C1-C6-screen","queries",1572864,output/"seed-0/complete.json","scripts/relative_touch/online.py",
        ("--models",save("C1-C6-models",screen),"--output",output,"--envs",1024,"--batch",32,"--rounds",48,
         "--lr",.0001,"--objective","action","--milestones",8,16,32,48),state="training_only")
    choices=[]
    for name in screen:
        arm,head=name.split("-",1)
        stage_id={"frozen":"C1","adapter-only":"C2","adapter-encoder":"C2","res05":"C3","res10":"C3",
                  "res20":"C3","final":"C4","full":"C5","random":"C6"}[head]
        for step in (0,8,16,32,48):
            ckpt=output/"seed-0"/(f"{name}.pt" if step==48 else f"{name}-round-{step}.pt")
            evname=f"{stage_id}-{name}-eval-{step}"
            report=eval_touch(evname,ckpt,128 if step==48 else 32,942634,arm,needs=("C1-C6-screen",))
            if step==48 and head!="frozen":
                choices.append((head,ckpt,report,evname))
    choose("C7-interface",[(a,b,c) for a,b,c,_ in choices],tuple(d for *_,d in choices))
    for seed in range(3):
        for arm in ARMS:
            path=ROOT/"C/replicated-offline"/f"seed-{seed}"/f"{arm}.pt"
            add(f"C7-fit-{seed}-{arm}","updates",5000,path,"scripts/relative_touch/fit.py",
                ("--output",ROOT/"C/replicated-offline","--seed",seed,"--arms",arm,"--steps",5000,
                 "--interface","!C7-interface","--objective","action","--lr",.0001),
                ("C7-interface",),state="training_only")
        directory=ROOT/"C/replicated-online"
        name=f"C7-shared-{seed}"
        add(name,"queries",1572864,directory/f"seed-{seed}/complete.json","scripts/relative_touch/online.py",
            ("--initialize",ROOT/"C/replicated-offline","--output",directory,"--seed",seed,
             "--arms",*ARMS,"--envs",1024,"--rounds",48,"--batch",32,"--objective","action"),
            tuple(f"C7-fit-{seed}-{a}" for a in ARMS),state="training_only")
        for arm in ARMS:
            for label,extra in (("touch",()),("zero",("--zero-touch",))):
                eval_touch(f"C7-{seed}-{arm}-{label}",directory/f"seed-{seed}"/f"{arm}.pt",96,942635,arm,
                           extra,needs=(name,))
    pending("C7-independent-two-interfaces","Needs the ranked matched interface screen and independent collection adapters")
    pending("C7-robustness","Sensor perturbation matrix and conditional low-label extension not implemented")

    dprec=save("D-precision",[[0,5,30]])
    dgrad=save("D-gradual",[[0,10,5],[16022,7.5,10],[16785,5,15],[17548,5,30]])
    audit=ROOT/"D/curriculum-check.json"
    add("D1-regression","audit",1,audit,S/"check_curriculum.py",(audit,),state="engineering_validated")
    native("D1-smoke",TARGET,15259,10,dprec,needs=("D1-regression",),args=("--smoke",))
    for m in (25,50,100,250,500):
        key=f"D{1 if m<100 else 3}-{m}M"
        horizon(f"D2-{m}M",V2/"D/rollouts"/key)
    dchoices=[]
    for name,schedule in (("D3-gradual",dgrad),("D4-direct",dprec)):
        previous=TARGET
        dep=("D1-smoke",)
        for part in range(1,5):
            upd=15259+763*part
            nm=f"{name}-{part*25}M"
            out=native(nm,previous,upd-763,763,schedule,needs=dep)
            ckpt=out/f"checkpoints/update-{upd:05d}.pt"
            rep=native_eval(nm+"-fixed",ckpt,upd,needs=(nm,))
            native_eval(nm+"-half",ckpt,upd,256,needs=(nm,),cohort="half-turn")
            if part==4:
                dchoices.append((name,ckpt,rep,nm+"-fixed"))
            previous=ckpt
            dep=(nm,)
    choose("D5-source",[(a,b,c) for a,b,c,_ in dchoices],tuple(d for *_,d in dchoices))
    hchoices=[]
    for mode in ("historical","fixed20","mixed"):
        name=f"D5-{mode}"
        out=native(name,"@D5-source",18311,3052,dprec,needs=("D5-source",),
                   args=("--horizon",mode,*(("--successive-fraction",0) if mode=="fixed20" else ())))
        ckpt=out/"checkpoints/update-21363.pt"
        rep=native_eval(name+"-fixed",ckpt,21363,needs=(name,))
        native_eval(name+"-half",ckpt,21363,256,needs=(name,),cohort="half-turn")
        hchoices.append((mode,ckpt,rep,name+"-fixed"))
    choose("D6-source",[(a,b,c) for a,b,c,_ in hchoices],tuple(d for *_,d in hchoices))
    parent="@D6-source"
    for part in (1,2):
        name=f"D6-extension-{50*part}M"
        start=21363+1526*(part-1)
        out=native(name,parent,start,1526,dprec,needs=(("D6-source",) if part==1 else ("D6-extension-50M",)),
                   args=("--horizon","!D6-source","--successive-fraction","%D6-source"))
        upd=start+1526
        parent=out/f"checkpoints/update-{upd}.pt"
        for panel,n in (("mixed",512),("half-turn",256),("haar",512),("world-y",1152)):
            native_eval(f"{name}-{panel}",parent,upd,n,needs=(name,),cohort=panel)
    environment=("stock","scale62","scale57","scale52","scale48","target-volume-cube","aspect-mild","target")
    d7=native("D7-multigeometry",STOCK,0,1526,dprec,"mixture",1024,args=("--condition",))
    # 1024 environments require 3052 updates for 50M decisions.
    if stages[-1]["stage_id"]!="D7-multigeometry":
        raise RuntimeError("Unexpected inventory order")
    stages[-1]["command"][stages[-1]["command"].index("--end-update")+1]="3052"
    stages[-1]["planned_budget"]=3052*1024*16
    for geometry in environment+("heldout-interpolation","heldout-extrapolation"):
        native_eval(f"D7-multi-{geometry}",d7/"checkpoints/update-03052.pt",3052,256,geometry,
                    ("D7-multigeometry",),("--condition","--inspect-asset"))
    for geometry in environment:
        for label,ckpt,update,needs in (("stock",STOCK,25000,()),("target",parent,24415,("D6-extension-100M",))):
            native_eval(f"D7-natural-{label}-{geometry}",ckpt,update,256,geometry,needs,("--inspect-asset",))
    pending("D7-matched-dynamics","Matched-mass control awaits physical property audit and mass-source validation")
    ids=[s["stage_id"] for s in stages]
    if len(ids)!=len(set(ids)) or any(set(s["prerequisites"])-set(ids) for s in stages):
        raise ValueError("Invalid inventory identities or prerequisites")
    for s in stages:
        cmd=s["command"] or []
        if "--seed" in cmd:
            i=cmd.index("--seed")
            if s["unit"]=="trials":
                s["evaluation_bank"]=cmd[i+1]
            else:
                s["training_seed"]=int(cmd[i+1])
    return dict(source=str(plan),source_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),stages=stages)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    a=p.parse_args()
    result=prepare(a.plan)
    (ROOT/"canonical_inventory.json").open("x").write(json.dumps(result,indent=2)+"\n")

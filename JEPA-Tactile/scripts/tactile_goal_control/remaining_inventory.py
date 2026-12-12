"""Register continuation stages without altering prior workstream artifacts."""
import json
from pathlib import Path

from inventory import ROOT,R87,R382,STOCK20,V2,ARMS

S="scripts/tactile_goal_control/remaining"
REPO="scripts"
BASE=ROOT/"remaining"
ROLL=BASE/"rollouts"
CONFIG=BASE/"configs"
stages={}
replace={}
conditional=None


def save(name,value):
    CONFIG.mkdir(parents=True,exist_ok=True)
    path=CONFIG/f"{name}.json"
    content=json.dumps(value,indent=2,default=str)+"\n"
    if path.exists() and path.read_text()!=content:
        raise ValueError(f"Published configuration differs: {path}")
    path.write_text(content)
    return path


def add(name,unit,budget,output,script,args=(),needs=(),when=None):
    stages[name]=dict(stage_id=name,stream=name[0],arm=name.split("-",1)[1],required=True,
                      unit=unit,planned_budget=budget,output=str(output),
                      command=[str(x) for x in (script,*args)],prerequisites=list(needs),
                      condition=when or conditional)
    return name


def end(placeholder,work):
    replace[placeholder]=list(work)
    assert replace[placeholder][-1]==placeholder


def path(name):
    return stages[name]["output"]


def evaluate(name,checkpoint,n=128,seed=942638,arm="acted",extra=(),needs=(),fixed=False,when=None):
    return add(name,"trials",n if fixed else 4*n,ROLL/"evaluation/stock"/name/"complete.json",
               f"{REPO}/four_workstreams/eval.py",("--output",ROLL,"--tag",name,"--checkpoint",checkpoint,
               "--arm",arm,"--seed",seed,"--n",n,*extra),needs,when)


def report(name,entries,mode="aggregate",checkpoints=None,checkpoint=None,value=None,depends=()):
    entries=dict(entries)
    inputs={key:(path(item) if item in stages else find(item)["output"]) for key,item in entries.items()}
    config=save(name,dict(mode=mode,inputs=inputs,checkpoints=checkpoints,checkpoint=checkpoint,value=value))
    return add(name,"aggregate",len(entries),BASE/"reports"/f"{name}.json",f"{S}/report.py",
               ("--config",config,"--output",BASE/"reports"/f"{name}.json"),(*entries.values(),*depends))


def online(name,source,folder=None,bank=None,independent=False,rounds=96,needs=(),when=None):
    folder=folder or BASE/name[0]/name
    return add(name,"queries",512*32*rounds,folder/"seed-0/complete.json",
               f"{REPO}/relative_touch/online.py",("--models",save(name,{"student":{"checkpoint":str(source)}}),
               "--envs",512,"--batch",128,"--rounds",rounds,"--output",folder,"--lr",.0001,"--wide",
               "--objective","action",*(("--grasp-bank",bank) if bank else ()),
               *(("--independent",) if independent else ("--teacher-schedule",))),needs,when)


def fit(name,source,arm,length,updates=25000,needs=(),corpus=(),folder=None,when=None):
    folder=folder or BASE/"A"/name
    return add(name,"updates",updates,folder/"complete.json",f"{S}/estimate.py",
               ("--output",folder,"--arm",arm,"--length",length,"--updates",updates,
                *(("--hand",source) if source else ()),*(("--corpus",*corpus) if corpus else ())),needs,when)


def recurrent(name,ckpt,updates,offset=0,freeze="none",reference=None,weight=None,mixture=False,
              resume=False,marks=(),needs=(),when=None):
    dest=BASE/"B"/name
    return add(name,"updates",updates,dest/"complete.json",f"{S}/recurrent.py",
               ("--checkpoint",ckpt,"--output",dest,"--updates",updates,"--initial-offset",offset,
                "--freeze",freeze,*(("--resume-wrapper",) if resume else ()),
                *(("--mixture",) if mixture else ()),
                *(("--reference",reference,"--weight",weight) if reference else ()),
                "--eval-offsets",*marks),needs,when)


def residual(name,bound,updates,initialize=None,mixture=False,marks=(),needs=(),when=None):
    dest=BASE/"B"/name
    return add(name,"updates",updates,dest/"complete.json",f"{S}/residual.py",
               ("--bound",bound,"--updates",updates,"--output",dest,
                *(("--initialize",initialize) if initialize else ()),*(("--mixture",) if mixture else ()),
                "--milestones",*marks),needs,when)


original=json.loads((ROOT/"canonical_inventory.json").read_text())
existing={s["stage_id"]:s for s in original["stages"]}


def find(name):
    return stages.get(name) or existing[name]


def build_a():
    first=len(stages)
    bank_dir=BASE/"A"/"grasp-bank"
    grasp=bank_dir/"bank.npz"
    bank=add("A6-bank","frames",512,bank_dir/"complete.json",f"{S}/grasp.py",("--output",bank_dir))
    recent=V2/"C/shared/seed-0"
    strict=ROOT/"A/online/seed-0"
    checkpoints={"oracle":R87,"acted":recent/"acted.pt","masked":recent/"masked.pt","strict":strict/"A5-final.pt"}
    reports={"bank":bank}
    for mode in ("stock","fixed","stable","perturbed","prefix"):
        use_bank=mode in ("stable","perturbed","prefix")
        for reference in ("reset","contact"):
            for label,cp in checkpoints.items():
                name=f"A6-{mode}-{reference}-{label}"
                reports[name]=evaluate(name,cp,seed=942636,arm="oracle" if label=="oracle" else "acted",
                                       extra=("--grasp-mode",mode,"--task-reference",reference,
                                              *(("--grasp-bank",grasp) if use_bank else ())),
                                       needs=(bank,) if use_bank else ())
    for mode in ("stock","stable"):
        name=f"A6-pilot-{mode}"
        reports[name]=online(name,strict/"A5-final.pt",bank=grasp if mode=="stable" else None,
                             needs=(bank,) if mode=="stable" else ())
        tag=name+"-eval"
        reports[tag]=evaluate(tag,BASE/"A"/name/"seed-0/student.pt",seed=942637,
                              extra=("--grasp-mode",mode,"--task-reference","contact",
                                     *(("--grasp-bank",grasp) if mode=="stable" else ())),needs=(name,))
    report("A6-physically-settled",reports)
    end("A6-physically-settled",list(stages)[first:])
    first=len(stages)
    sources={}
    for name,cp,mode in [("A2",strict/"A2-final.pt","stock"),("A3",strict/"A3-final.pt","stock"),
                          ("A4",strict/"A4-final.pt","stock"),("A5",strict/"A5-final.pt","stock"),
                          ("stable",BASE/"A/A6-pilot-stable/seed-0/student.pt","stable")]:
        tag=f"A7-corpus-{name}"
        sources[tag]=evaluate(tag,cp,32,942639,extra=("--record-estimation","--grasp-mode",mode,
                                *(("--grasp-bank",grasp,"--task-reference","contact") if mode=="stable" else ())),
                              needs=("A6-pilot-stable",) if mode=="stable" else ())
    corpus=[Path(path(name)).with_name("estimation.npz") for name in sources]
    steps={}
    for length in (32,64,128):
        for arm in ("last","filter","actuator","command","touch","direct","recursive","estimated-hand","true-hand"):
            name=f"A7-{arm}-{length}"
            hand=f"A7-touch-{length}" if arm=="estimated-hand" else None
            steps[name]=fit(name,BASE/"A"/hand/"latest.pt" if hand else None,arm,length,
                            0 if arm in ("last","filter") else 25000,needs=(*sources,*([hand] if hand else [])),corpus=corpus)
    for arm in ("estimated-hand","estimated-rotation","both-estimated","both-true"):
        name=f"A7-substitution-{arm}"
        steps[name]=evaluate(name,strict/"A2-final.pt",128,942640,extra=("--substitution",arm,"--estimator",
                             BASE/"A/A7-estimated-hand-64/substitution.pt"),needs=("A7-estimated-hand-64",))
    report("A7-estimation-substitution",dict(**sources,**steps))
    end("A7-estimation-substitution",list(stages)[first:])


def build_b():
    first=len(stages)
    # Publish the actual PPO replay diagnostics on the same dense collapse schedule.
    train=recurrent("B2-instrumented",R382,150,382,resume=True,
                    marks=tuple(range(5,151,5)))
    entries={"fit":train}
    for off in sorted(set(range(10,151,10))|set(range(40,111,5))):
        name=f"B2-instrumented-{off}"
        entries[str(off)]=evaluate(name,BASE/"B/B2-instrumented"/f"update-{382+off:05d}.pt",
                                   32,942633,"oracle",needs=(train,))
    collapse=report("B2-collapse-selection",entries,"collapse",{"directory":BASE/"B/B2-instrumented"})
    for word in ("before","after"):
        tag=f"B2-regression-{word}"
        evaluate(tag,f"@{collapse}:{word}",128,942633,"oracle",needs=(collapse,),when=collapse)
    report("B2-gradient-replay-audit",dict(**entries,selection=collapse,**{k:f"B2-regression-{k}" for k in ("before","after")}))
    end("B2-gradient-replay-audit",list(stages)[first:])
    first=len(stages)
    offsets=(0,1,5,10,25,50,100,250)
    schedule=save("B3-native-schedule",[[0,11.459155902616466,3],[1000,10,10],[4000,7.5,15],[8000,5,30]])
    dest=BASE/"B/B3-custom"
    trainer=add("B3-custom","decisions",32768000,dest/"complete.json",f"{REPO}/precision_ppo_followup/train.py",
                ("--output",dest,"--end-update",20250,"--resume",STOCK20,"--custom-wrapper",
                 "--extra-save-updates",*(20000+i for i in offsets[1:])))
    records={"custom":trainer}
    for treatment in ("native","custom"):
        for off in offsets:
            name=f"B3-{treatment}-{off}"
            cp=STOCK20 if not off else ((V2/"B/training/B2-native" if treatment=="native" else dest)/
                                         f"checkpoints/update-{20000+off:05d}.pt")
            dst=BASE/"B"/name
            records[name]=add(name,"trials",512,dst/"complete.json",f"{REPO}/four_workstreams_v2/native_eval.py",
                              ("--checkpoint",cp,"--update",20000+off,"--output",dst,
                               "--n",512,"--geometry","stock","--trace","metrics","--cohort","mixed"),
                              (trainer,) if treatment=="custom" and off else ())
    report("B3-native-wrapper",records)
    end("B3-native-wrapper",list(stages)[first:])
    ref_dir=BASE/"B"/"R87-reference"
    ref=add("B4-reference-data","frames",500000,ref_dir/"complete.json",f"{S}/reference.py",("--output",ref_dir))
    b4,b5={},{}
    for i,weight in enumerate(("0","0.1","1","10")):
        first=list(stages).index(ref) if not i else len(stages)
        final=f"B4-reference-{weight}"
        fitname=recurrent(final+"-fit",R87,32,reference=ref_dir,weight=weight,marks=(32,),needs=(ref,))
        cp=BASE/"B"/fitname/"update-00032.pt"
        ev=evaluate(final+"-eval",cp,128,942641,"oracle",needs=(fitname,))
        b4[weight]=(ev,cp)
        report(final,dict(fit=fitname,evaluation=ev))
        end(final,list(stages)[first:])
    for bound in (2,5,10,20):
        first=len(stages)
        final=f"B5-residual-{bound}"
        fitname=residual(final+"-fit",bound/100,32)
        cp=BASE/"B"/fitname/"update-00032.pt"
        ev=evaluate(final+"-eval",R87,128,942641,"oracle",("--residual",cp),(fitname,))
        b5[str(bound/100)]=(ev,cp)
        report(final,dict(fit=fitname,evaluation=ev))
        end(final,list(stages)[first:])
    first=len(stages)
    for family,options in (("reference",b4),("residual",b5)):
        rank=report(f"B6-{family}-screen",((k,v[0]) for k,v in options.items()),"rank",
                    {k:v[1] for k,v in options.items()})
        endpoints={}
        for i in (0,1):
            tag=f"B6-{family}-extended-{i}"
            if family=="reference":
                train=recurrent(tag,f"@{rank}:checkpoint{i}",274,32,reference=ref_dir,weight=f"@{rank}:value{i}",
                                resume=True,marks=(45,121,274),needs=(rank,))
            else:
                train=residual(tag,f"@{rank}:value{i}",274,f"@{rank}:checkpoint{i}",marks=(45,121,274),needs=(rank,))
            for off in (77,153,306):
                milestone=off if family=="reference" else off-32
                cp=BASE/"B"/train/f"update-{milestone:05d}.pt"
                ev=evaluate(f"{tag}-eval-{off}",cp if family=="reference" else R87,128,942641,"oracle",
                            () if family=="reference" else ("--residual",cp),(train,))
                if off==306:
                    endpoints[f"@{rank}:value{i}"]=(ev,cp)
            if family=="reference":
                restricted_ref=rank
        rank_long=report(f"B6-{family}-extended-rank",((k,v[0]) for k,v in endpoints.items()),"rank",
                         {k:v[1] for k,v in endpoints.items()})
        if family=="residual":
            selector=report("B6-residual-source",{"rank":rank_long},"qualify",checkpoint=BASE/"B/B5-residual-2-fit/initial.pt",value=.02)
        else:
            selector=report("B6-reference-source",{"rank":rank_long},"qualify",checkpoint=R87,value=0)
    base_restricted=ROOT/"B/training/B1-F1/update-00782.pt"
    def noise_pair(label,source,offset=0,bound=None):
        fit_names={}
        for key in ("clean","noise"):
            name=f"B6-{label}-{key}"
            if bound is None:
                fit_names[key]=recurrent(name,source,153,offset,freeze="encoder",
                                         resume=offset>0,mixture=key=="noise",marks=(153,),
                                         needs=(restricted_ref,) if label=="reference" else ())
            else:
                fit_names[key]=residual(name,bound,153,source,mixture=key=="noise",marks=(153,),needs=("B6-residual-source",))
        pairs=[("main","clean",0,128),("bias-major","bias",5,128),("ou-major","correlated",5,128)]
        pairs.extend((f"bias-{i}","bias",i,64) for i in (1,3,5,7.5,10))
        pairs.extend((f"delay-{i}","delay",i,64) for i in (1,2,4))
        results={}
        for key,name in fit_names.items():
            cp=BASE/"B"/name/f"update-{153+offset:05d}.pt"
            for tag,kind,mag,n in pairs:
                ev=f"{name}-{tag}"
                results[f"{key}-{tag}"]=evaluate(ev,cp if bound is None else R87,n,942642,"oracle",
                      ("--orientation-noise",kind,"--noise-level",mag,*(("--residual",cp) if bound is not None else ())), (name,))
        gain=report(f"B6-{label}-gain",results,"noise")
        name=f"B6-{label}-25M"
        if bound is None:
            cp=BASE/"B"/fit_names["noise"]/f"update-{153+offset:05d}.pt"
            train=recurrent(name,cp,610,offset+153,freeze="encoder",resume=True,mixture=True,
                            marks=(610,),needs=(gain,),when=gain)
        else:
            cp=BASE/"B"/fit_names["noise"]/"update-00153.pt"
            train=residual(name,bound,610,cp,mixture=True,marks=(610,),needs=(gain,),when=gain)
        cp=BASE/"B"/train/f"update-{763+offset if bound is None else 610:05d}.pt"
        for tag,kind,mag,n in pairs[:3]:
            ev=f"{name}-{tag}"
            results[ev]=evaluate(ev,cp if bound is None else R87,n,942642,"oracle",
                        ("--orientation-noise",kind,"--noise-level",mag,*(("--residual",cp) if bound is not None else ())), (train,gain),when=gain)
        return dict(**results,gain=gain)
    results=noise_pair("restricted",base_restricted,782)
    # Evaluate the selected reference policy as an additional B6 source under the same physical bias.
    ref_ev=evaluate("B6-reference-qualified-bias","@B6-reference-source:checkpoint",128,942642,"oracle",
                    ("--orientation-noise","bias","--noise-level",5),needs=("B6-reference-source",))
    report("B6-noise-restricted",dict(**results,reference=ref_ev))
    end("B6-noise-restricted",list(stages)[first:])
    first=len(stages)
    results=noise_pair("residual","@B6-residual-source:checkpoint",bound="@B6-residual-source:value")
    report("B6-noise-residual",results)
    end("B6-noise-residual",list(stages)[first:])


def build_c():
    first=len(stages)
    ranked=json.loads((ROOT/"C/C7-interface.json").read_text())["candidates"]
    interfaces=list(dict.fromkeys(r["arm"] for r in ranked))[:2]
    results={}
    for interface in interfaces:
        for arm in ("acted","scratch"):
            cp=ROOT/"C/shared/seed-0"/f"{arm}-{interface}.pt"
            name=f"C7-independent-{interface}-{arm}"
            start=evaluate(name+"-start",cp,128,942643)
            train=online(name,cp,independent=True)
            trained=BASE/"C"/name/"seed-0/student.pt"
            trial=evaluate(name+"-eval",trained,128,942643,needs=(train,))
            trigger=report(name+"-gate",dict(start=start,end=trial),"improvement")
            longer=online(name+"-5M",trained,rounds=210,independent=True,needs=(trigger,),when=trigger)
            finish=evaluate(name+"-5M-eval",BASE/"C"/longer/"seed-0/student.pt",128,942643,needs=(longer,trigger),when=trigger)
            results.update({x:x for x in (trial,trigger,finish)})
    report("C7-independent-two-interfaces",results)
    end("C7-independent-two-interfaces",list(stages)[first:])
    first=len(stages)
    robustness=[]
    acquired={}
    for seed in range(3):
        for arm in ARMS:
            acquired[f"{seed}-{arm}"]=f"C7-{seed}-{arm}-touch"
            cp=ROOT/"C/replicated-online"/f"seed-{seed}"/f"{arm}.pt"
            for label,args in (("clean",()),("gain",("--sensor-shift","gain")),("noise",("--sensor-shift","noise")),
                               ("dropout",("--sensor-shift","dropout")),("delay",("--sensor-shift","delay")),
                               ("swap",("--goal-control","swap")),("hold",("--goal-control","hold")),("zero",("--zero-touch",))):
                name=f"C7-robust-{arm}-{seed}-{label}"
                robustness.append(evaluate(name,cp,96,942635,extra=args,needs=(f"C7-shared-{seed}",)))
    output=BASE/"reports/C7-sensor-paired.json"
    paired=add("C7-robustness-paired","samples",len(robustness)*384,output,f"{S}/c_report.py",
               ("--root",ROLL,"--output",output,*robustness),robustness)
    gate=report("C7-low-label-trigger",acquired,"coarse",depends=(paired,))
    low={}
    for fraction in (".01",".10","1"):
        for seed in range(3):
            for arm in ARMS:
                name=f"C7-label-{fraction}-{seed}-{arm}"
                directory=BASE/"C"/f"label-{fraction}"
                cp=directory/f"seed-{seed}"/f"{arm}.pt"
                trainer=add(name,"updates",5000,cp,f"{REPO}/relative_touch/fit.py",
                            ("--output",directory,"--seed",seed,"--arms",arm,"--steps",5000,
                             "--interface",interfaces[0],"--objective","action","--lr",.0001,"--label-fraction",fraction),
                            (gate,),gate)
                ev=evaluate(name+"-eval",cp,96,942635,needs=(gate,trainer),when=gate)
                low[ev]=ev
    report("C7-robustness",dict(paired=paired,trigger=gate,**low))
    end("C7-robustness",list(stages)[first:])


def main():
    build_a()
    build_b()
    build_c()
    merged=[]
    for stage in original["stages"]:
        name=stage["stage_id"]
        merged.extend(stages[k] for k in replace[name]) if name in replace else merged.append(stage)
    ids=set()
    for stage in merged:
        deps=set(stage["prerequisites"])
        if stage.get("condition"):
            deps.add(stage["condition"])
        if stage["stage_id"] in ids or not deps<=ids:
            raise ValueError((stage["stage_id"],deps-ids))
        ids.add(stage["stage_id"])
    assert set(stages)<=ids
    assert {x["stage_id"] for x in original["stages"] if x["stream"] in "ABC" and not x["command"]}==set(replace)
    output=ROOT/"remaining_inventory.json"
    data=json.dumps({"source_sha256":original["source_sha256"],"stages":merged},indent=2)+"\n"
    if output.exists() and output.read_text()!=data:
        raise ValueError("Continuation inventory already published with different settings")
    output.write_text(data)
    print({x:sum(s["stream"]==x for s in stages.values()) for x in "ABC"})


if __name__=="__main__":
    main()

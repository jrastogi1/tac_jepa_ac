"""Register the single-GPU recurrent tactile GAWM experiment matrix."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path("runs/tactile-gawm")
CODE=Path("scripts/tactile_gawm")
TEACHER=Path("runs/four-workstreams-v2/B/training/B2-native/checkpoints/update-20250.pt")
UPSTREAM="c8e50746e4f21c660d6dfaec97d5164db541b1e6"


def create(plan, amended=False):
    ROOT.mkdir(parents=True,exist_ok=True)
    stages=[]
    def stage(name,entry=None,result=None,args=(),unit=None,budget=None,needs=(),blocker=None):
        stages.append(dict(stage_id=name,required=True,entry=str(entry) if entry else None,
                           args=list(map(str,args)),artifact=str(result) if result else None,
                           unit=unit,required_budget=budget,dependencies=list(needs),blocker=blocker))
    qualification=[]
    for cohort,n in (("mixed",512),("half-turn",256),("haar",512),("hold",128)):
        name="G0-"+cohort
        result=ROOT/"G0"/cohort
        stage(name,"scripts/four_workstreams_v2/native_eval.py",result/"complete.json",
              ("--output",result,"--checkpoint",TEACHER,"--update",20250,"--n",n,"--geometry","stock",
               "--cohort",cohort,"--trace","metrics","--inspect-asset"),"episodes",n)
        qualification.append(name)
    stage("G0-qualification",CODE/"qualify.py",ROOT/"G0/teacher_qualification.json",(),
          "qualified",1,qualification)
    stage("G2-validation",CODE/"validate.py",ROOT/"G2/complete.json",
          ("--output",ROOT/"G2/complete.json"),"verified",1)
    for label,lanes in (("smoke",32),("sizing",256)):
        path=ROOT/"G1"/label
        stage("G1-"+label,CODE/"collect.py",path/"complete.json",
              ("--output",path,"--envs",lanes,"--smoke"),"episodes",lanes*6,("G0-qualification","G2-validation"))
    data=ROOT/"G1/offline"
    stage("G1-offline",CODE/"collect.py",data/"complete.json",("--output",data,"--envs",256),
          "episodes",10000,("G1-smoke","G1-sizing"))
    arms=("M0","M1","M2","M3","M4","shuffled","actionless","sensory-idm")
    def model(label,mode,seed,steps=25000,depth=6,info="strict",group="G3"):
        name=f"{group}-{label}-{seed}"
        out=ROOT/group/f"{label}-{seed}"
        stage(name,CODE/"train.py",out/"complete.json",
              ("--dataset",data,"--output",out,"--mode",mode,"--seed",seed,"--updates",steps,
               "--depth",depth,"--information",info),"updates",steps,("G1-offline",))
        return name,out/"checkpoint.pt"
    def probe(label,model_id,world):
        out=ROOT/"G5/probes"/label/"complete.json"
        stage("G5-probe-"+label,CODE/"probe.py",out,("--world",world,"--dataset",data,"--output",out),
              "trials",128,(model_id,))
    def motor(label,model_id,world,steps=10000,seed=84201,group="G4"):
        out=ROOT/group/label
        name=f"{group}-{label}-motor"
        stage(name,CODE/"train.py",out/"complete.json",
              ("--world",world,"--dataset",data,"--output",out,"--updates",steps,"--seed",seed),
              "updates",steps,(model_id,))
        return name,out/"checkpoint.pt"
    def evaluate(name,dependencies,world,proposal,n,cohort,variant="P0",horizon=10,seed=369100,extra=()):
        out=ROOT/name.split("-",1)[0]/name
        stage(name,CODE/"evaluate.py",out/"complete.json",
              ("--world",world,"--proposal",proposal,"--output",out,"--cohort",cohort,
               "--trials",n,"--variant",variant,"--horizon",horizon,
               "--lanes",128 if variant=="P0" else 16,"--seed",seed,*extra),"episodes",n,dependencies)
    primary={}
    for label in arms:
        model_id,world=model(label,label,84201)
        probe(label,model_id,world)
        if label in ("actionless","sensory-idm"):
            continue
        mid,proposal=motor(label,model_id,world)
        primary[label]=(mid,world,proposal)
        for cohort,n in (("mixed",256),("half-turn",128),("hold",128)):
            evaluate(f"G4-{label}-{cohort}",(mid,),world,proposal,n,cohort)
            evaluate(f"G6-{label}-{cohort}-P2",(mid,),world,proposal,n,cohort,"P2")
        if label=="M3":
            for version in ("P1","P3"):
                for cohort,n in (("mixed",256),("half-turn",128),("hold",128)):
                    evaluate(f"G6-M3-{version}-{cohort}",(mid,),world,proposal,n,cohort,version)
            for h in (3,5,15,20):
                evaluate(f"G6-M3-horizon-{h}",(mid,),world,proposal,128,"mixed","P2",h)
    for label,info in (("O0","full"),("O1","orient"),("O2","joint"),("O3","slots-zero")):
        mid,world=model(label,"M3",84201,10000,3,info,"G5")
        probe(label,mid,world)
        motor_id,proposal=motor(label,mid,world,5000,84201,"G5")
        evaluate(f"G5-{label}-physical",(motor_id,),world,proposal,256,"mixed")
        if label=="O0":
            evaluate("G6-O0-oracle-planner",(motor_id,),world,proposal,256,"mixed","P2")
    for label in ("M0","M1","M2","M3","M4","shuffled"):
        parent,world,proposal=primary[label]
        out=ROOT/"G5/counterfactual"/label
        stage(f"G5-counterfactual-{label}",CODE/"counterfactual.py",out/"complete.json",
              ("--world",world,"--proposal",proposal,"--output",out),"trials",128,(parent,))

    mid,world,proposal=primary["M3"]
    ens=[]
    ens_deps=[]
    for seed in (86201,86202,86203):
        name=f"G6-M3-ensemble-{seed}"
        out=ROOT/"G6"/name
        stage(name,CODE/"train.py",out/"complete.json",
              ("--dataset",data,"--output",out,"--mode","M3","--seed",seed,"--initialize",world,
               "--predictor-only","--updates",5000),"updates",5000,(mid,))
        ens.append(out/"checkpoint.pt")
        ens_deps.append(name)
    evaluate("G6-M3-ensemble-eval",tuple(ens_deps),world,proposal,128,"mixed","P2",
             extra=("--ensemble",*ens))
    for label in ("M0","M1","M3"):
        mid,world,proposal=primary[label]
        for v in ("P0","P2"):
            evaluate(f"G6-locked-{label}-{v}",(mid,f"G6-{label}-mixed-P2"),
                     world,proposal,512,"mixed",v,seed=369891)
    for seed in (84202,84203):
        for label in ("M0","M1","M3"):
            m,w=model(label,label,seed,group="G10")
            mid,proposal=motor(f"{label}-{seed}-proposal",m,w,seed=seed,group="G10")
            for v in ("P0","P2"):
                evaluate(f"G10-{label}-{seed}-{v}",(mid,),w,proposal,256,"mixed",v,seed=369101)
    def collect_online(name,source,minimum,phase,needs=()):
        mid,world,proposal=source
        out=ROOT/name.split("-",1)[0]/name
        stage(name,CODE/"collect.py",out/"complete.json",
              ("--output",out,"--envs",256,"--online-world",world,"--online-proposal",proposal,
               "--online-decisions",minimum,"--online-phase",phase,"--seed",417602 if phase=="adapt" else 517602),
              "transitions",minimum,(mid,*needs))
        return out
    online=collect_online("G7-collect",primary["M3"],1048576,"adapt",("G6-M3-mixed-P2",))
    adapted={}
    for label in ("M0","M1","M3"):
        mid,world,proposal=primary[label]
        name=f"G7-{label}-adapt"
        out=ROOT/"G7"/name
        stage(name,CODE/"train.py",out/"complete.json",
              ("--dataset",data,"--online-dataset",online,"--output",out,"--mode",label,
               "--initialize",world,"--updates",8000,"--lr",.0001),"updates",8000,("G7-collect",mid))
        refr,whead=motor(label,name,out/"checkpoint.pt",5000,group="G7")
        adapted[label]=(refr,out/"checkpoint.pt",whead)
        for v in ("P0","P2"):
            evaluate(f"G7-{label}-{v}",(refr,),out/"checkpoint.pt",whead,256,"mixed",v)
    dagger=collect_online("G8-dagger",adapted["M3"],1572864,"dagger",("G7-M3-P2",))
    adapted["M3-frozen"]=primary["M3"]
    dagger_arms={}
    for label in ("M0","M3","M3-frozen"):
        dep,world,proposal=adapted[label]
        name=f"G8-{label}-adapt"
        out=ROOT/"G8"/name
        stage(name,CODE/"train.py",out/"complete.json",
              ("--dataset",data,"--online-dataset",dagger,"--world",world,"--initialize",proposal,
               "--output",out,"--updates",10000,"--lr",.0001),"updates",10000,("G8-dagger",dep))
        dagger_arms[label]=(name,world,out/"checkpoint.pt")
        for v in ("P0","P2"):
            evaluate(f"G8-{label}-{v}",(name,),world,out/"checkpoint.pt",256,"mixed",v)
    for label,limit,updates in (("M3",.05,32),("M3",.10,306),("M3",.20,32),("M0",.10,306)):
        dep,world,proposal=dagger_arms[label]
        tag=f"{label}-{int(limit*100):02d}"
        name=f"G9-residual-{tag}"
        out=ROOT/"G9"/name
        stage(name,CODE/"residual_ppo.py",out/"complete.json",
              ("--world",world,"--proposal",proposal,"--output",out,"--bound",limit,"--updates",updates),
              "decisions",updates*32768,(dep,))
        for step in ((77,153,229,306) if updates==306 else (32,)):
            evaluate(f"G9-{tag}-{step}",(name,),world,proposal,256,"mixed",
                     extra=("--residual",out/f"update-{step}.pt"))
    for label in ("M3","M0"):
        dep,world,proposal=dagger_arms[label]
        name=f"G9-residual-{label}-10"
        extra=("--residual",ROOT/"G9"/name/"checkpoint.pt")
        for shift in ("clean","gain","dropout","noise","delay","mass","friction","actuator"):
            evaluate(f"G10-robust-{label}-{shift}",(name,),world,proposal,256,"mixed",
                     seed=369122,extra=(*extra,"--shift",shift))
        for cohort,n in (("mixed",512),("haar",512),("half-turn",512),("hold",256),("polar",512),("world-y",1440)):
            evaluate(f"G11-{label}-{cohort}",(name,),world,proposal,n,cohort,seed=371132,extra=extra)
    for seed in (84202,84203):
        source=ROOT/"G10"/f"M3-{seed}"/"checkpoint.pt"
        proposal=ROOT/"G10"/f"M3-{seed}-proposal"/"checkpoint.pt"
        name=f"G10-shared-online-{seed}"
        out=ROOT/"G10"/name
        stage(name,CODE/"collect.py",out/"complete.json",
              ("--output",out,"--envs",256,"--online-world",source,"--online-proposal",proposal,
               "--online-decisions",1048576,"--online-phase","adapt","--seed",seed+450000),
              "transitions",1048576,(f"G10-M3-{seed}-P2",))
        for label in ("M0","M1","M3"):
            nm=f"G10-adapt-{label}-{seed}"
            target=ROOT/"G10"/nm
            prior=ROOT/"G10"/f"{label}-{seed}"/"checkpoint.pt"
            stage(nm,CODE/"train.py",target/"complete.json",
                  ("--dataset",data,"--online-dataset",out,"--output",target,"--mode",label,"--seed",seed,
                   "--initialize",prior,"--updates",8000,"--lr",.0001),"updates",8000,(name,))
            dep,head=motor(f"{label}-{seed}-adapt-proposal",nm,target/"checkpoint.pt",5000,seed,group="G10")
            for v in ("P0","P2"):
                evaluate(f"G10-adapt-{label}-{seed}-{v}",(dep,),target/"checkpoint.pt",head,256,
                         "mixed",v,seed=369101)
    stage("G11-geometry",blocker="Conditional transfer requires meaningful nominal tactile control and a compatible teacher")

    import re
    # Preserve the required G0 -> G1 -> G3 sequence while validating model
    # numerics before the first long simulator collection.
    order={0:0,2:1,1:2,3:3,4:4,5:5,6:6,7:7,8:8,9:9,10:10,11:11}
    stages.sort(key=lambda row:order[int(re.match(r"G(\d+)",row["stage_id"]).group(1))])
    ids={x["stage_id"] for x in stages}
    if len(ids)!=len(stages) or any(set(x["dependencies"])-ids for x in stages):
        raise ValueError("Stage inventory has invalid dependencies")
    if any(not Path(x["entry"]).is_file() for x in stages if x["entry"]):
        raise ValueError("At least one production entry point is missing")
    def dump(path,obj):
        path.open("x").write(json.dumps(obj,indent=2)+"\n")
    target=ROOT/"canonical_inventory.json"
    if amended:
        archive=ROOT/"canonical_inventory.initial.json"
        if not archive.exists():
            archive.open("x").write(target.read_text())
        previous=ROOT/f"canonical_inventory.{hashlib.sha256(target.read_bytes()).hexdigest()[:12]}.json"
        if not previous.exists():
            previous.open("x").write(target.read_text())
        target=ROOT/"canonical_inventory.pending"
    dump(target,dict(plan=str(plan),sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),stages=stages))
    if amended:
        target.replace(ROOT/"canonical_inventory.json")
    if not amended:
        dump(ROOT/"source_manifest.json",dict(teacher=dict(path=str(TEACHER),sha256=hashlib.sha256(TEACHER.read_bytes()).hexdigest(),
        bank="previous B2-native-250 487/512; requalify on current bank"),
        upstream=dict(repository="https://github.com/zsibot/gawm",commit=UPSTREAM,license="MIT",
                      files_read=["train.py","jepa.py","module.py","LICENSE"],reuse="independent tactile adaptation"),
        simulator="containers/isaac-sim-5.1.0.sif",
        tactile_source="scripts/spatial_tactile/sensor.py",
        native_environment="scripts/precision_stock_ppo/environment.py"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("--amend",action="store_true")
    a=p.parse_args()
    create(a.plan,a.amend)

"""Canonical expanded experiment inventory for the second Allegro campaign."""
import json
from pathlib import Path

ROOT = Path("runs/four-workstreams-v2")
OLD = Path("runs/four-workstreams")
R87 = Path("runs/tactile-tracking-followup/relative-encoding/quat/step-000191.pt")
STOCK = Path("runs/precision-stock-production-20261124/segment-20000/checkpoints/update-20000.pt")
RESUME = Path("runs/tactile-literature-followup/r87-clean-production/update-00382.pt")
ARMS = ("acted", "shuffled", "masked", "scratch")
PLAN = Path("docs/Allegro_Four_GPU_Execution_Plan.md")


def create():
    import hashlib
    import subprocess
    revision = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    stages = []
    def stage(name, budget, unit, entry=None, output=None, *args, needs=(), state="evaluated", why=None):
        stages.append(dict(stage_id=name, stream=name[0], required=True, planned_budget=budget,
                           unit=unit, command=[entry,*map(str,args)] if entry else None,
                           output=str(output) if output else None, prerequisites=list(needs),
                           expected_state=state, blocker=why))
    def evaluate(name, checkpoint, n, seed, *extra, arm="oracle", geometry="stock", needs=(), fixed=False):
        out = ROOT/name[0]/"rollouts"
        stage(name, n if fixed else 4*n, "trials", "scripts/four_workstreams/eval.py",
              out/"evaluation"/geometry/name/"complete.json", "--output",out,"--tag",name,
              "--n",n,"--seed",seed,"--checkpoint",checkpoint,"--arm",arm,
              "--geometry",geometry,*extra,needs=needs)
    def native_eval(name, checkpoint, update, n, geometry, needs=()):
        out=ROOT/name[0]/"rollouts"/name
        stage(name,n,"trials","scripts/four_workstreams_v2/native_eval.py",out/"complete.json",
              "--checkpoint",checkpoint,"--update",update,"--n",n,"--geometry",geometry,
              "--output",out,needs=needs)
    def native(name,end,source,start,envs,geometry,needs=()):
        out=ROOT/name[0]/"training"/name
        args=["--resume" if start else "--initialize",source]
        stage(name,(end-start)*envs*16,"decisions","scripts/precision_ppo_followup/train.py",
              out/"complete.json","--output",out,"--end-update",end,"--revision",revision,
              "--num-envs",envs,"--geometry",geometry,*args,needs=needs,state="training_only")
        return f"@{name}"
    models={"oracle":R87, **{f"{arm}-{phase}":OLD/"C"/folder/"seed-0"/f"{arm}.pt"
                              for arm in ("acted","masked")
                              for phase,folder in (("offline","fit"),("online","online"))}}
    for label, checkpoint in models.items():
        arm="oracle" if label=="oracle" else label.split("-")[0]
        evaluate(f"A1-{label}",checkpoint,96,902631,arm=arm)
        evaluate(f"A1-hold-{label}",checkpoint,128,931387,"--fixed-goal","y",0,arm=arm,fixed=True)
        for axis,deg in (("y",0),("y",45),("y",-45),("y",90),("y",-90),("y",180),("x",90),("z",90)):
            evaluate(f"A2-{label}-{axis}{deg}",checkpoint,256,931389,"--fixed-goal",axis,deg,arm=arm,fixed=True)
    stage("A1-A2-analysis",50,"audit","scripts/four_workstreams_v2/analyze.py",
          ROOT/"A"/"motion.json",ROOT/"A",state="engineering_validated",
          needs=tuple(s["stage_id"] for s in stages if s["stream"]=="A"))
    for arm in range(4):
        stage(f"A3-O{arm}-fit",5000,"updates",why="Matched privileged-slot policy and fit adapter missing")
        stage(f"A3-O{arm}-physical",384,"trials",why="Requires fitted factorial arm")
    stage("A3-shared",5013504,"queries",why="Factorial online collector missing")
    for mode in ("original","stable","nominal","active"):
        stage(f"A4-{mode}",512,"trials",why="Stable snapshot restoration and optimized initialization missing")
    for mode in ("last-command","filtered-command","action-gru","touch-hand-gru","identity",
                 "incremental","persistent","touch-joints"):
        stage(f"A5-{mode}",10000 if mode not in ("last-command","filtered-command","identity") else 384,
              "updates" if mode not in ("last-command","filtered-command","identity") else "trials",
              why="Estimator replay dataset and adapters missing")
    stage("A5-persistent-25k",25000,"updates",why="Persistent estimator implementation missing")
    for mode in ("trueq-estD","estq-trueD","both-est","oracle"):
        stage(f"A5-closed-{mode}",384,"trials",why="Estimator substitution interface missing")

    for upd,ckpt in ((20000,STOCK),(20001,OLD/"B/B-native-resume/training/checkpoints/update-20001.pt")):
        native_eval(f"B1-native-{upd}",ckpt,upd,512,"stock")
    for offset in (1,5,10,25,50,100,250):
        name=f"B2-native-{offset}"
        # One native continuation with all requested checkpoint milestones, evaluated after training.
        if offset==1:
            out=ROOT/"B/training/B2-native"
            stage("B2-native",250*8192*16,"decisions","scripts/precision_ppo_followup/train.py",
                  out/"complete.json","--output",out,"--resume",STOCK,"--end-update",20250,
                  "--revision",revision,"--extra-save-updates",20001,20005,20010,20025,20050,20100,20250,
                  state="training_only")
        native_eval(name,out/f"checkpoints/update-{20000+offset:05d}.pt",20000+offset,512,"stock",("B2-native",))
    stage("B2-stock-wrapper",50,"updates",why="Native PPO wrapper comparison adapter missing")
    for std in (0,.01,.03,.05,.1):
        stage(f"B3-stochastic-{std}",256,"trials",why="Stochastic matched evaluator missing")
    stage("B3-critic-calibration",250,"updates",why="Archived-start critic-only calibration comparison missing")
    for arm,freeze in (("base","none"),("std","std"),("enc","encoder"),("norm","none"),
                       ("critic","all"),("memory","memory")):
        name=f"B4-{arm}"
        out=ROOT/"B/training"/name
        stage(name,400,"updates","scripts/four_workstreams/motor.py",out/"complete.json",
              "--checkpoint",RESUME,"--output",out,"--iterations",782,"--freeze",freeze,
              state="training_only")
        for off in (0,25,50,100,200,300,400):
            evaluate(f"{name}-eval-{off}", RESUME if not off else out/f"update-{382+off:05d}.pt",
                     128 if off==400 else 32,932911,needs=(name,) if off else ())
    for upd in (382,763,1526):
        for component in ("embedding","memory","motor"):
            stage(f"B4-swap-{upd}-{component}",128,"trials",why="Matched swap preparation and full bank pending")
    for arm in ("unreg","ref01","ref1","res005","res01"):
        for m in (1,3):
            stage(f"B5-{arm}-{m}M",m*1000000,"decisions",why="Preservation or residual PPO objective missing")

    for seed in range(3):
        for arm in ARMS:
            path=OLD/"C/fit"/f"seed-{seed}"/f"{arm}.pt"
            stage(f"C0-{seed}-{arm}",5000,"updates","scripts/four_workstreams_v2/verify_fit.py",
                  ROOT/"C"/f"C0-{seed}-{arm}.json",path,ROOT/"C"/f"C0-{seed}-{arm}.json",
                  state="engineering_validated")
        name=f"C{1 if seed==0 else 2}-shared-{seed}"
        out=ROOT/"C/shared"
        stage(name,1572864,"queries","scripts/relative_touch/online.py",out/f"seed-{seed}/complete.json",
              "--initialize",OLD/"C/fit","--output",out,"--seed",seed,"--arms",*ARMS,
              needs=tuple(f"C0-{seed}-{arm}" for arm in ARMS),state="training_only")
        for arm in ARMS:
            endpoint=out/f"seed-{seed}"/f"{arm}.pt"
            for rnd in (0,16,32,64,96):
                ckpt=(OLD/"C/fit"/f"seed-{seed}"/f"{arm}.pt" if rnd==0 else
                      endpoint if rnd==96 else endpoint.with_name(f"{arm}-round-{rnd}.pt"))
                evaluate(f"C4-dev-{seed}-{arm}-{rnd}",ckpt,32,912631,arm=arm,needs=(name,))
            for label,extra in (("touch",()),("zero",("--zero-touch",))):
                evaluate(f"C4-final-{seed}-{arm}-{label}",endpoint,96,932632,*extra,arm=arm,needs=(name,))
            evaluate(f"C4-hold-{seed}-{arm}",endpoint,128,932633,"--fixed-goal","y",0,
                     arm=arm,needs=(name,),fixed=True)
            for head in ("H0","H1","H2","H3","H4","H5","res05","res20","no-touch"):
                if head in ("H3","H4","H5","res05","res20","no-touch") and arm not in ("acted","masked"):
                    continue
                stage(f"C3-{seed}-{arm}-{head}",5000,"updates",why="Matched saved replay and motor head treatments missing")
            if not seed:
                independent=ROOT/"C/independent"/arm
                nm=f"C5-{arm}"
                stage(nm,1572864,"queries","scripts/relative_touch/online.py",independent/"seed-0/complete.json",
                      "--initialize",out,"--output",independent,"--seed",0,"--arms",arm,
                      needs=(name,),state="training_only")
                evaluate(nm+"-eval",independent/"seed-0"/f"{arm}.pt",96,932634,
                         arm=arm,needs=(nm,))
            for fraction in (1,5,10,25,100):
                nm=f"C6-{seed}-{arm}-{fraction}"
                folder=ROOT/"C/low-label"/str(fraction)
                ckpt=folder/f"seed-{seed}"/f"{arm}.pt"
                stage(nm,5000,"updates","scripts/relative_touch/fit.py",ckpt,
                      "--output",folder,"--steps",5000,"--seed",seed,"--arms",arm,
                      "--label-fraction",fraction/100,state="training_only")
                evaluate(nm+"-eval",ckpt,96,932635,arm=arm,needs=(nm,))
    for m in (25,50,100,250,500):
        marker=OLD/"D"/f"D2-target-{m}M"/"training/complete.json"
        update=(m*1000000+32767)//32768
        ckpt=marker.parent/"checkpoints"/f"update-{update:05d}.pt"
        native_eval(f"D{1 if m<100 else 3}-{m}M",ckpt,update,512,"target")
    stage("D2-curriculum",1,"audit","scripts/four_workstreams_v2/curriculum.py",
          ROOT/"D/curriculum.json",ROOT/"D/curriculum.json", state="engineering_validated")
    for geometry in ("scale57","scale48"):
        evaluate(f"D5-{geometry}",R87,64,934129,geometry=geometry)
    for num,geometry in enumerate(("stock","scale52","scale52","target-volume-cube","target-volume-cube",
                                  "target","target","stock","target-volume-cube","target")):
        if num in (0,1,3,5):
            evaluate(f"D5-M{num}",R87,128,934129,geometry=geometry)
        else:
            stage(f"D5-M{num}",512,"trials",why="Matched mass, inertia or stable reset intervention missing")
    for geometry in ("stock","target-volume-cube","target"):
        stage(f"D5-stable-{geometry}",256,"trials",why="Validated stable-reset generator missing")
    stage("D5-feature",256,"trials",why="Validated tactile asymmetry asset and tracker missing")
    for g in ("scale62","scale57","scale52","scale48","target-volume-cube","target"):
        stage(f"D4-progressive-{g}",5013504,"decisions",why="Progressive training and qualification loop missing")
    stage("D4-multi",10000000,"decisions",why="Matched geometry-conditioned pilot not wired")
    stage("D6-precision",25000000,"decisions",why="Requires valid development selection and curriculum progression")
    return dict(source=str(PLAN), source_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),
                revision=revision, stages=stages)


if __name__=="__main__":
    ROOT.mkdir(parents=True,exist_ok=True)
    path=ROOT/"required-stages.json"
    payload=create()
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(payload,indent=2)+"\n")

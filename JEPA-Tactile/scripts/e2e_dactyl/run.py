"""Train or evaluate a single end-to-end Dactyl arm."""
import argparse
import os
from pathlib import Path

import torch

from scripts.full_vision_control.evaluate import bank,evaluate_bank
from scripts.full_vision_control.ppo import Policy,SEED
from scripts.full_vision_control.report import qualified,skills
from scripts.progressive_masking_lewm.offline import atomic,read
from .cleanup import SOURCE,PROTECTED,DIGEST
from .trainer import Online,load_state,train


def fixed_bank(root,step,live):
    from scripts.representation_qualification.data import banks,held_episode
    from scripts.representation_qualification.diagnostics import collect
    from scripts.representation_qualification.evaluate import errors,score
    samples=collect(live.model,banks()[1],held_episode,0)
    results=[]
    with torch.no_grad():
        for c,raw,z,y in samples:
            results.append((c,raw,errors(live.head(z["context"]),y,y["accumulated"],live.stats)))
    atomic(root/f"offline-{step:04}.json",score(results))


def matched_goals(root,step,live,policy):
    controls=[("hold",[1,0,0],0),("+X90",[1,0,0],90),("-X90",[-1,0,0],90),
              ("+Y90",[0,1,0],90),("-Y90",[0,-1,0],90),("+Z90",[0,0,1],90),
              ("-Z90",[0,0,-1],90),("X180",[1,0,0],180)]
    values={}
    for name,axis,angle in controls:
        rows=[dict(kind="hold" if angle==0 else "mixed",axis=axis,angle=angle)]*8
        d=evaluate_bank(live,policy,rows,882402,ticks=128)
        values[name]=d["rows"]
    atomic(root/f"matched-goals-{step:04}.json",values)


def evaluate(args,source):
    root=args.output
    step=args.end
    mode=args.mode
    eval_path=root/(f"development/update-{step:04}.json" if mode=="dev" else f"locked/{mode}.json")
    if eval_path.exists():
        return
    eval_path.parent.mkdir(exist_ok=True)
    live=Online(32,SEED,source,train_reward=mode!="privileged")
    torch.manual_seed(SEED)
    policy=Policy().cuda().eval()
    if step and mode!="privileged":
        candidate=root/("best.pt" if mode=="locked" else "latest.pt")
        check=load_state(candidate,live,policy)
        assert mode=="locked" or step==check["update"]
    live.model.eval()
    live.head.eval()
    seed=821931 if mode in ("dev","privileged") else 911780
    goals=bank(seed,(128,64,64,32) if mode in ("dev","privileged") else (512,256,512,128))
    if mode=="privileged":
        from scripts.tactile_gawm.sim import FrozenTeacher
        from scripts.progressive_masking_lewm.offline import sha
        assert sha(PROTECTED)==DIGEST
        policy=FrozenTeacher(PROTECTED,require_original=False).cuda().eval()
    if mode=="dev":
        fixed_bank(root,step,live)
    results=evaluate_bank(live,policy,goals,seed,privileged=mode=="privileged",video=eval_path.with_suffix(".gif"))
    if mode=="dev" and step in (0,160,320,640):
        matched_goals(root,step,live,policy)
    if mode=="dev" and step:
        m=skills(results)
        rank=[int(qualified(results)),m["terminal"],m["reach"],-m["error"],m["retention"]]
        info=root/"best.json"
        if not info.exists() or rank>read(info)["rank"]:
            temp=root/"best.pending"
            # The latest copy stays valid until its next atomic replacement.
            if temp.exists():
                temp.unlink()
            os.link(root/"latest.pt",temp)
            temp.replace(root/"best.pt")
            atomic(info,dict(update=step,rank=rank,selected_from="development"))
    atomic(eval_path,results)


def main(args):
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    args.output.mkdir(parents=True,exist_ok=True)
    source=SOURCE/args.arm/"step-05000.pt"
    if args.mode=="train":
        train(args,source)
    else:
        evaluate(args,source)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=("S0","J1"))
    p.add_argument("output",type=Path)
    p.add_argument("mode",choices=("train","dev","locked","privileged"))
    p.add_argument("--end",type=int,required=True)
    a=p.parse_args()
    a.job=os.environ.get("SLURM_JOB_ID")
    from scripts.tactile_gawm.sim import launch
    launch(main,a)

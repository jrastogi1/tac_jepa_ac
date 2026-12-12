"""Continue the original BC optimizer and evaluate the 17k policy."""
import json
import time
import os
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler
from .fair_baselines import BehavioralCloning, CloningWindows, ChunkPolicy
from .followup import read
from .generalization_rollout import evaluate_episode
from .evaluate import make_goal
from .train import load_model, save_checkpoint
from .source import save_json
from .heldout_report import compare
from .expert_report import summarize

ROOT=Path("runs/tactile-pusht").resolve()
OUT=ROOT/"pusht-bc-17k"
ORIGINAL=ROOT/"baseline-comparison/behavioral-cloning"
BANK=ROOT/"pusht-expert-heldout"
RUNTIME=(Path(os.environ.get("JEPA_TACTILE_ROOT", Path(__file__).resolve().parents[2])) / "data/tactile-pusht")

def train(seed=None):
    cfg=read(Path("benchmarks/tactile_pusht/config.json"))
    if seed is not None:
        cfg["seed"] = seed
    stats=read(ROOT/"replay/validation.json")["normalization"]
    old=torch.load(ORIGINAL/"bc-latest.pt",map_location="cpu",weights_only=True)
    assert old["step"]==12000
    original=torch.load(ORIGINAL/"step-12000.pt",map_location="cpu",weights_only=True)
    for key in original["model"]:
        torch.testing.assert_close(original["model"][key],old["model"][key],rtol=0,atol=0)
    model=BehavioralCloning(cfg["model"],stats,25).cuda()
    model.load_state_dict(old["model"])
    optim=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    optim.load_state_dict(old["optimizer"])
    scheduler=torch.optim.lr_scheduler.ConstantLR(optim,factor=1.)
    scheduler.load_state_dict(old["scheduler"])
    torch.random.set_rng_state(old["rng"][0][0])
    torch.cuda.set_rng_state(old["rng"][0][1])
    path=OUT/"latest.pt"
    step=12000
    elapsed=0.
    state = None
    if path.exists():
        state=torch.load(path,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.random.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
        step=state["step"]
        elapsed=state["additional_seconds"]
    ids=read(ROOT/"replay/validation.json")["episodes"]["train"][:500]
    cache={ep:torch.load(ROOT/"baseline-comparison/embeddings"/f"{ep}.pt",weights_only=True) for ep in ids}
    data=CloningWindows([ROOT/"replay"/f"episode-{ep}.h5" for ep in ids],cache,cfg["model"],stats["action"],25)
    batch=cfg["training"]["batch_size"]
    sampler=DistributedSampler(data,num_replicas=1,rank=0,seed=cfg["seed"],drop_last=True)
    loader=DataLoader(data,batch_size=batch,sampler=sampler,drop_last=True,generator=torch.Generator().manual_seed(cfg["seed"]))
    # Original two-rank sampler consumed one global batch per update.
    epoch,skip=divmod(step,len(loader))
    started=time.perf_counter()
    model.train()
    while step<17000:
        sampler.set_epoch(epoch)
        for index,(inputs,goal,actions,valid) in enumerate(loader):
            if index<skip: continue
            inputs={k:v.cuda() for k,v in inputs.items()}
            goal,actions,valid=goal.cuda(),actions.cuda(),valid.cuda()
            optim.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                predictions=model(inputs,goal).float()
                loss=(predictions-actions).square().masked_fill(~valid[...,None],0).sum()/(2*valid.sum())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["training"]["gradient_clip"])
            optim.step()
            scheduler.step()
            step+=1
            if step%250==0:
                torch.cuda.synchronize()
                state={"model":model.state_dict(),"optimizer":optim.state_dict(),"scheduler":scheduler.state_dict(),
                       "step":step,"rng_cpu":torch.random.get_rng_state(),"rng_cuda":torch.cuda.get_rng_state(),
                       "additional_seconds":elapsed+time.perf_counter()-started}
                save_checkpoint(path,state)
                print("BC",step,float(loss.detach()),flush=True)
            if step==17000: break
        epoch+=1
        skip=0
    assert state is not None and state["step"] == 17000
    save_checkpoint(OUT/"step-17000.pt",state)

@torch.inference_mode()
def evaluate():
    cfg=read(Path("benchmarks/tactile_pusht/config.json")); cfg["device"]="cuda"
    stats=read(ROOT/"replay/validation.json")["normalization"]
    model=BehavioralCloning(cfg["model"],stats,25).cuda().eval()
    model.load_state_dict(torch.load(OUT/"step-17000.pt",map_location="cpu",weights_only=True)["model"])
    teacher=load_model(RUNTIME,cfg,stats,"cuda",ROOT/"teacher-joint/best.pt").eval()
    rows=read(BANK/"bank.json")
    with h5py.File(BANK/"trajectories.h5","r") as ds:
        for row in rows:
            dest=OUT/"evaluations"/f"episode-{row['episode']:03}.json"
            if dest.exists(): continue
            goal=make_goal(ds,row,teacher,cfg,stats["action"],"full",ROOT/"replay")
            planner=ChunkPolicy(model,10,stats["action"])
            item={**row,"start":row["step"],"budget":50,"seed":42+row["episode"],
                  "goals":[{"row":row["goal_row"],"state":row["goal_state"]}]}
            result=evaluate_episode(ds,model,[goal],planner,cfg,stats,item,{},"blind")
            save_json(dest,result)
            print("evaluation",row["episode"],flush=True)

def report():
    bank=read(BANK/"bank.json")
    new=[read(OUT/"evaluations"/f"episode-{i:03}.json") for i in range(100)]
    refs={"Standard BC 12k":"standard-bc-e10","LeWAM direct 12k":"lewam-direct-e5",
          "LeWAM best-of-K 12k":"lewam-best_of_k-e5","LeWAM gradient 12k":"lewam-grad-e5"}
    records={name:[read(BANK/"evaluations/expert"/tag/f"episode-{i:03}.json") for i in range(100)] for name,tag in refs.items()}
    flow=ROOT/"pusht-flow-imitation-baselines/evaluations"
    for tag in ("bc-flow","dagger-flow"):
        folder=flow/tag/"step-17000"
        paths=sorted(folder.glob("episode-*.json"))
        if len(paths)==100: records[tag+" 17k"]=[read(p) for p in paths]
    records["Standard BC 17k"]=new
    metrics={k:summarize(v,bank) for k,v in records.items()}
    paired={k:{field:compare(new,v,field) for field in ("success","object_only_success")} for k,v in records.items() if k!="Standard BC 17k"}
    state=torch.load(OUT/"step-17000.pt",map_location="cpu",weights_only=True)
    save_json(OUT/"statistics.json",{"metrics":metrics,"paired":paired,"additional_gpu_hours":state["additional_seconds"]/3600,
             "original_optimizer_and_scheduler_restored":True,"sampling":"single GPU global batch, original distributed RNG sequence differs"})
    lines=["# Standard BC continuation","","| Controller | Updates | Official | Object-only |","|---|---:|---:|---:|"]
    for name,m in metrics.items():
        lines.append(f"| {name} | {17 if '17k' in name else 12}k | {m['success']:.0%} | {m['object_only_success']:.0%} |")
    lines += ["",f"Additional training GPU-hours {state['additional_seconds']/3600:.3f}. "
              "The original optimizer, scheduler and rank-zero RNG states were restored. The original two-rank sampler was replaced by a one-GPU sampler with the same global batch size.",
              "","Paired 5,000-resample confidence intervals and detailed metrics are in [statistics.json](statistics.json)."]
    (OUT/"REPORT.md").write_text("\n".join(lines))

if __name__=="__main__":
    import sys
    OUT.mkdir(parents=True,exist_ok=True)
    {"train":train,"evaluate":evaluate,"report":report}[sys.argv[1]]()

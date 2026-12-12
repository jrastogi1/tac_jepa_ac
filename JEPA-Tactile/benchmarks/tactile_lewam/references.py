"""Matched previously trained BC and hybrid comparisons."""

import numpy as np
import torch

from benchmarks.tactile_pusht.bc_hybrid import HybridPolicy
from benchmarks.tactile_pusht.env import TactilePushT,restore
from benchmarks.tactile_pusht.fair_baselines import BehavioralCloning
from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.generalization import lock
from benchmarks.tactile_pusht.generalization_rollout import errors,evaluate_episode
from benchmarks.tactile_pusht.planning_costs import PDModel
from benchmarks.tactile_pusht.source import save_json
from benchmarks.tactile_pusht.teacher_cache import digest


@torch.inference_mode()
def rerun_bc(suite):
    project=suite.root/"fair-bc-variants"
    config=read(project/"manifests/locked.json")
    calibration=read(project/"predictor-checks/checks.json")
    hashes=read(project/"manifests/checkpoints.json")
    baseline=read(suite.root/"replay/validation.json")["normalization"]
    from pathlib import Path
    settings=read(Path(__file__).parents[1]/"tactile_pusht/config.json")
    env=TactilePushT(reset_camera=False)
    try:
        env.reset(seed=42)
        pd=PDModel(env)
    finally:
        env.close()
    for name in ("explicit","original-hybrid","explicit-hybrid"):
        tag=config["selected"][name]
        selected=config["configurations"][tag]
        explicit=selected["name"]=="explicit"
        if explicit:
            path=project/"training/step-12000.pt"
            assert digest(path)==hashes["bc-explicit"]["sha256"]
        else:
            path=suite.root/"baseline-comparison/behavioral-cloning/step-12000.pt"
        model=BehavioralCloning(settings["model"],baseline,25,explicit=explicit).cuda().eval()
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
        model.requires_grad_(False)
        folder=suite.out/"evaluations/reference"/name/"final"/tag
        folder.mkdir(parents=True,exist_ok=True)
        bank=suite.banks["final"]
        lock(folder/"resolved.json",{"bank":bank,"checkpoint":str(path),"checkpoint_sha256":digest(path),
                                     "config":selected,"teacher_goals":"frozen-policy benchmark cache"})
        if (folder/"measurements.json").exists():
            continue
        rows=[]
        for i,source_row in enumerate(bank):
            dest=folder/f"row-{i:03}.json"
            if dest.exists():
                rows.append(read(dest))
                continue
            row={**source_row,"start":source_row["step"],"budget":50,
                 "seed":42+source_row["episode"],"goals":[{"row":source_row["goal_row"],"state":source_row["goal_state"]}]}
            cached=suite.root/"frozen-jepa-policy/goal-cache"/f"{row['goal_row']}.pt"
            goal=torch.load(cached,weights_only=True)["teacher"].cuda()
            if explicit:
                goal=torch.cat((goal,torch.tensor(row["goal_state"][:2],device="cuda",dtype=goal.dtype)[None]),dim=1)
            planner=HybridPolicy(model,pd,settings["evaluation"],baseline["action"],row["seed"],selected["execute"],
                                 selected["weight"],calibration["bc_cost_scale"][selected["name"]])
            initial={}
            record=evaluate_episode(suite.source,model,[goal],planner,settings,baseline,row,{},"blind",initial_audit=initial)
            initial_errors=errors(np.asarray(initial["state"]),np.asarray(row["goal_state"]))
            record["initially_unsolved"]=bool(initial_errors[1]>=20 or initial_errors[2]>=np.pi/9)
            object_steps=[j for j,t in enumerate(record["trace"]) if t[1]<20 and t[2]<np.pi/9]
            if record["success"]:
                failure="success"
            elif (not record["initially_unsolved"] or object_steps) and not (record["trace"][-1][1]<20 and record["trace"][-1][2]<np.pi/9):
                failure="lost-object-success"
            elif record["final_block_position_error"]>initial_errors[1]+1:
                failure="block-farther-away"
            elif any(x[1]<20 for x in record["trace"]) and not object_steps:
                failure="position-without-orientation"
            elif not any(record["contact_trace"]):
                failure="no-contact"
            else:
                failure="incomplete-manipulation"
            record["failure_mode"]=failure
            record["block_goal_progress"]=initial_errors[1]-record["final_block_position_error"]
            save_json(dest,record)
            rows.append(record)
        assert [r["episode"] for r in rows]==[r["episode"] for r in bank]
        from .run import summarize
        save_json(folder/"measurements.json",{"episodes":rows,"summary":summarize(rows)})

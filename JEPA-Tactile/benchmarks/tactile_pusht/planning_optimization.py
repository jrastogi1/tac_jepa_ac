"""Validation-selected frozen Push-T planning and pusher-cost experiments."""

import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import time

import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import default_collate

from .diagnose import errors
from .env import TactilePushT, restore
from .evaluate import visual_goal_inputs
from .fair_baselines import ChunkPolicy
from .followup import read
from .generalization import Generalization, controllers, lock
from .generalization_banks import make_case, rows_for_episode
from .generalization_report import summarize
from .generalization_rollout import evaluate_episode
from .planning import Planner, predict_prefixes
from .planning_costs import HorizonPlanner, PDModel
from .source import save_json
from .teacher_cache import digest
from .train import observations, sample_batches
from .windows import ReplayWindows

HORIZONS = (5, 10, 15, 20, 25)
WEIGHTS = (0, .01, .03, .1, .3, 1, 3, 10)
TARGETS = ("goal_ood/nominal", "goal_ood/orientation", "goal_ood/compositional", "long_horizon/25",
           "long_horizon/50", "long_horizon/100", "disturbances/nominal", "disturbances/translation-20",
           "disturbances/rotation-20", "disturbances/contact-40", "physics_shift/nominal",
           "physics_shift/friction-reference", "physics_shift/friction-1.2",
           "goal_switching/switch", "goal_switching/b-from-start", "goal_switching/a-throughout")


def option(h=25, e=25, weight=0, latent_scale=1, pusher_scale=400, **extra):
    return {"horizon": h, "execute": e, "weight": weight, "latent_scale": latent_scale,
            "pusher_scale": pusher_scale, **extra}


def label(config):
    return (f"h{config['horizon']}-e{config['execute']}-w{config['weight']:g}"
            + ("-pusher-only" if config.get("pusher_only") else "")
            + ("-workspace" if config.get("workspace") else ""))


def rank(result):
    return (-result["success"], -result["object_only_success"], result["final_combined_error"],
            result["inference_seconds"])


class Optimization(Generalization):
    def __init__(self, args):
        super().__init__(args)
        self.gen = self.root / "generalization"
        env = TactilePushT(reset_camera=False)
        try:
            env.reset(seed=42)
            self.pd = PDModel(env)
        finally:
            env.close()
        specs = controllers(self.root)
        specs.update(controllers(self.root, extended=True))
        self.blind = ("curriculum-12k", "curriculum-21k", "abrupt-12k", "abrupt-21k")
        self.jepa = (*self.blind, "fast-lewm")
        self.references = ("bc-12k-10", "bc-12k-25")
        self.controllers = specs

    def prepare(self):
        manifests = self.out / "manifests"
        path = manifests / "banks.json"
        if self.rank == 0 and not path.exists():
            historical = read(self.gen / "manifests/conditions.json")
            validation = []
            for row in read(self.root / "curriculum-42/validation/bank.json"):
                first, states = rows_for_episode(self.source, row["episode"])
                case = make_case(self.source, row["episode"], first, states, row["step"],
                                 [row["goal_row"] - row["initial_row"]], 50)
                assert case["goals"][0]["state"] == row["goal_state"]
                validation.append(case)
            official = read(self.root / "baseline/source-data.json")["official_evaluation_bank"]
            excluded = {row["episode"] for row in official}
            for source in (self.root / "splits.json", self.root / "replay/validation.json"):
                manifest = read(source)
                excluded.update(ep for value in manifest.get("episodes", manifest).values()
                                if isinstance(value, list) for ep in value)
            excluded.update(row["episode"] for condition in historical.values() for row in condition["bank"])
            for source in [*self.root.glob("*/test/bank.json"), *self.root.glob("followup/banks/*.json"),
                           *self.root.glob("baseline-comparison/banks/*.json")]:
                excluded.update(row["episode"] for row in read(source))
            fresh = []
            rng = np.random.default_rng(834697)
            for ep in rng.permutation(len(self.source["ep_len"])):
                ep = int(ep)
                if ep in excluded:
                    continue
                first, states = rows_for_episode(self.source, ep)
                if len(states) < 26:
                    continue
                start = int(rng.integers(len(states)-25))
                if TactilePushT.eval_state(None, states[start+25], states[start])[0]:
                    continue
                fresh.append(make_case(self.source, ep, first, states, start, [25], 50))
                if len(fresh) == 100:
                    break
            assert len(validation) == 50 and len(fresh) == 100
            lock(path, {"validation": {"bank": validation}, "fresh": {"bank": fresh},
                        **{key: historical[key] for key in TARGETS}})
        dist.barrier()
        banks = read(path)
        if self.args.smoke:
            banks = {key: {**value, "bank": value["bank"][:2]} for key, value in banks.items()}
        if self.rank == 0:
            lock(manifests / "checkpoints.json", {key: self.checkpoint_info(path, expected)
                 for key,(path,_,_,expected) in self.controllers.items()})
            self.cfg["evaluation"]["consistency"] = 0.
            lock(manifests / "protocol.json", {"banks_sha256": digest(path), "config": self.cfg,
                                              "pusher_window": [7,505], "selection": "official, object-only, combined error, inference"})
            cache = self.out / "goal-cache"
            cache.mkdir(exist_ok=True)
            for condition in banks.values():
                for row in condition["bank"]:
                    for goal in row["goals"]:
                        filename = f"{goal['row']}.pt"
                        previous = self.gen / "goal-cache" / filename
                        if previous.exists() and not (cache/filename).exists():
                            os.link(previous, cache/filename)
        dist.barrier()
        self.encode_goals(banks)
        return banks

    def cell(self, key, name, config, condition):
        folder = self.out / key / name / label(config)
        folder.mkdir(parents=True, exist_ok=True)
        path, mode, _, update = self.controllers[name]
        checkpoint = self.checkpoint_info(path, update)
        manifest = {"condition": condition, "controller": name, "checkpoint": checkpoint,
                    "planner": config, "evaluation": self.cfg["evaluation"]}
        if self.rank == 0:
            lock(folder/"resolved.json", manifest)
        dist.barrier()
        assert read(folder/"resolved.json") == manifest
        output = folder / "measurements.json"
        cached = [output.exists() if self.rank == 0 else None]
        dist.broadcast_object_list(cached, src=0)
        if cached[0]:
            return read(output)["summary"]
        model = self.model(path, mode)
        bank = condition["bank"]
        started = time.perf_counter()
        protocol = {k:v for k,v in condition.items() if k!="bank"}
        identity = {"checkpoint": checkpoint, "controller":name, "config":config,
                    "eval":self.cfg["evaluation"], "protocol":protocol}
        key_hash = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        episode_cache = self.out/"episode-cache"/key_hash
        episode_cache.mkdir(parents=True,exist_ok=True)
        for i in range(len(bank)*self.rank//2, len(bank)*(self.rank+1)//2):
            row = bank[i]
            dest = folder/f"row-{i:03}.json"
            if dest.exists():
                continue
            row_hash = hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
            cached_row = episode_cache/f"{row_hash}.json"
            video = folder/f"episode-{i:03}.mp4" if i < 2 and (key.startswith(("final", "diagnostics", "generalization"))) else None
            cached_video = episode_cache/f"{row_hash}.mp4"
            if cached_row.exists() and (not video or cached_video.exists()):
                os.link(cached_row,dest)
                if video and not video.exists():
                    os.link(cached_video,video)
                continue
            planner = (ChunkPolicy(model, config["execute"], self.stats["action"]) if mode == "bc" else
                       HorizonPlanner(model.backbone, self.cfg["prediction"], self.cfg["evaluation"],
                                      self.stats["action"], row["seed"], "cuda", self.pd, config,
                                      row["goals"][0]["state"][:2]))
            goals = [self.goal_cache[goal["row"]]["vision" if mode == "vision" else "teacher"] for goal in row["goals"]]
            audit = []
            result = evaluate_episode(self.source, model, goals, planner, self.cfg, self.stats, row, condition,
                                      "blind" if mode=="bc" else mode, video, audit)
            trace = result["trace"][max(condition.get("event_action",0),condition.get("switch_action",0)):]
            good = [j for j, step in enumerate(trace) if step[1]<20 and step[2]<math.pi/9]
            official = [j for j, step in enumerate(trace) if step[-1]]
            result["pusher_at_first_object_success"] = trace[good[0]][0] if good else None
            result["minimum_pusher_during_object_success"] = min(trace[j][0] for j in good) if good else None
            result["object_success_duration"] = len(good)
            result["left_official_success"] = bool(official and any(not s[-1] for s in trace[official[0]+1:]))
            result["left_object_success"] = bool(good and len(good) != len(trace)-good[0])
            repositioned = bool(good and any(step[0] < trace[good[0]][0] and
                                (step[1] >= 20 or step[2] >= math.pi / 9) for step in trace[good[0]+1:]))
            result["failure_category"] = ("D-left-official-success" if result["left_official_success"] else
                "success" if official else "A-no-object-success" if not good else
                "C-pusher-closer-object-success-lost" if repositioned else "B-object-success-no-official-success")
            commands = np.asarray([step["action"] for step in audit])
            pushes = np.asarray([step["pusher"] for step in audit])
            result["workspace_violation_fraction"] = float(np.any((pushes < 0) | (pushes > 512),1).mean())
            result["command_outside_action_space_fraction"] = float(np.any(abs(commands)>1,1).mean())
            low, high = self.action_range
            result["action_ood_fraction"] = float(np.any((commands < low) | (commands > high),1).mean())
            result["max_command_magnitude"] = float(np.linalg.norm(commands,axis=1).max())
            result["current_model_compute"] = getattr(planner,"compute",[])
            result["planning_calls"] = len(planner.latencies)
            if not condition.get("event_action") and not condition.get("switch_action"):
                assert result["planning_calls"] == math.ceil(row["budget"]/config["execute"])
            result["audit"] = audit
            save_json(dest, result)
            if not cached_row.exists():
                os.link(dest,cached_row)
            if video and not cached_video.exists():
                os.link(video,cached_video)
        dist.barrier()
        if self.rank == 0:
            rows = [read(file) for file in sorted(folder.glob("row-*.json"))]
            observed = [(r["episode"], r["initial_row"], r["goal_row"]) for r in rows]
            assert observed == [(r["episode"], r["initial_row"], r["goals"][-1]["row"]) for r in bank]
            assert len(set(observed)) == len(rows)
            summary = summarize(rows)
            for metric in ("workspace_violation_fraction","command_outside_action_space_fraction","action_ood_fraction",
                           "max_command_magnitude","planning_calls","object_success_duration","left_official_success"):
                summary[metric] = float(np.mean([r[metric] for r in rows]))
            eligible = sum(r["object_only_success"] for r in rows)
            summary["object_to_official_conversion"] = sum(r["success"] for r in rows)/eligible if eligible else None
            summary["failure_categories"] = {tag:sum(r["failure_category"]==tag for r in rows)
                                             for tag in sorted({r["failure_category"] for r in rows})}
            summary["mean_candidate_trajectories"] = float(np.mean([sum(x["candidate_trajectories"]
                                                        for x in r["current_model_compute"]) for r in rows]))
            summary["mean_predicted_blocks"] = float(np.mean([sum(x["predicted_blocks"]
                                                        for x in r["current_model_compute"]) for r in rows]))
            summary["pusher_prediction_seconds"] = float(np.mean([sum(x["pusher_seconds"]
                                                        for x in r["current_model_compute"]) for r in rows]))
            summary["dynamics_prediction_seconds"] = float(np.mean([sum(x["dynamics_seconds"]
                                                        for x in r["current_model_compute"]) for r in rows]))
            save_json(output, {"summary": summary, "episodes": rows, "wall_seconds": time.perf_counter()-started})
            print(f"{key} {name} {label(config)} {summary['success']:.0%}", flush=True)
        dist.barrier()
        return read(output)["summary"]

    @torch.no_grad()
    def diagnostics(self, banks):
        dataset = [ReplayWindows(self.root/"replay", split, count=500 if split=="train" else None)
                   for split in ("train","validation")]
        rng = np.random.default_rng(42)
        replay = self.root/"replay"
        folder = self.out / "diagnostics"
        action_path = folder / "action-semantics.json"
        if self.rank == 0 and not action_path.exists():
            commands = []
            for ep in dataset[0].episode_ids:
                with h5py.File(replay/f"episode-{ep}.h5") as file:
                    commands.append(file["sensory/action"][:])
            bounds = np.quantile(np.concatenate(commands), [.005,.995],axis=0).tolist()
            save_json(action_path, {"training_command_percentile_bounds": bounds,
                         "action_semantics": "Relative target = pusher position + 100 × raw action; PD kinematic pusher",
                         "clipping": "None in CEM or simulator; Gaussian samples can exceed Box bounds",
                         "normalization": self.stats["action"],"candidates": "Original Gaussian mean and elite STD"})
        dist.barrier()
        self.action_range = np.asarray(read(action_path)["training_command_percentile_bounds"])
        for name in self.jepa:
            self.cell("diagnostics/original", name, option(), banks["validation"] if self.args.smoke
                      else {"bank": banks["validation"]["bank"][:2]})
        if "long_horizon/100" in banks:
            for name in (*self.jepa, "teacher"):
                self.cell("diagnostics/long-horizon-audit",name,option(),
                          {"bank": banks["long_horizon/100"]["bank"][:2]})
        teacher = self.model(self.teacher_path,"full")
        for name in self.blind[self.rank::2]:
            target = folder/f"{name}-prediction.json"
            if not target.exists():
                model = self.model(self.controllers[name][0],"blind")
                report, latent = errors(model,teacher,dataset[1],"cuda","blind",42,2 if self.args.smoke else 32,{},False)
                save_json(target, {"mse":report,"latent":latent,"variance_normalized": {
                    key:[value/max(latent["latent_variance"],1e-12) if value is not None else None for value in values]
                    for key,values in report.items()}, "horizons": HORIZONS,
                    "normalization": "Student current latent variance"})
        dist.barrier()
        return dataset

    @torch.no_grad()
    def verify_and_calibrate(self, datasets):
        folder = self.out/"pusher-predictor"
        if self.rank == 0 and not (folder/"analytical-validation.json").exists():
            checks = {}
            horizons = (1,*HORIZONS)
            response = self.pd.response(25,"cpu",torch.float64)
            rng = np.random.default_rng(941)
            for split,data in zip(("train","validation"),datasets):
                values = {h:{"contact":[],"no_contact":[]} for h in horizons}
                for episode in rng.choice(data.episode_ids,8 if self.args.smoke else 40,replace=False):
                    with h5py.File(data.root/f"episode-{episode}.h5") as file:
                        s=file["sensory"]
                        poses,actions,touch=s["proprio"][:],s["action"][:],s["tactile"][:,:,2].max(1)>0
                    for i in range(0,len(actions)-24,5):
                        estimate = self.pd.predict(torch.tensor(poses[i],dtype=torch.float64),
                                   torch.tensor(actions[i:i+25],dtype=torch.float64),response).numpy()
                        for h in horizons:
                            values[h]["contact" if touch[i+1:i+h+1].any() else "no_contact"].append(
                                float(np.linalg.norm(estimate[h-1]-poses[i+h,:2])))
                checks[split]=values
            values={h:{"contact":[],"no_contact":[]} for h in horizons}
            sample_count=4 if self.args.smoke else 30
            env=TactilePushT(reset_camera=False)
            try:
                for episode in rng.choice(datasets[1].episode_ids,sample_count,replace=False):
                    _,states=rows_for_episode(self.source,int(episode))
                    state=states[len(states)//2]
                    restore(env,state,state,42)
                    initial=env._get_obs()[[0,1,5,6]]
                    candidate=torch.randn((25,2),generator=torch.Generator().manual_seed(42+int(episode))).numpy()
                    actions=candidate*np.asarray(self.stats["action"]["scale"])+self.stats["action"]["mean"]
                    predicted=self.pd.predict(torch.tensor(initial),torch.tensor(actions),response).numpy()
                    contact=False
                    for i,action in enumerate(actions,1):
                        obs,*_=env.step(action)
                        contact |= bool(obs["tactile"][:,2].any())
                        if i in values:
                            values[i]["contact" if contact else "no_contact"].append(
                                float(np.linalg.norm(predicted[i-1]-env._get_obs()[:2])))
            finally:
                env.close()
            checks["first-CEM-population"]=values
            def summary(values):
                return {"n":len(values),"mean":float(np.mean(values)),"median":float(np.median(values)),
                        "p90":float(np.quantile(values,.9)),"max":max(values)} if values else {"n":0}
            report={split:{h:{**{tag:summary(v) for tag,v in values.items()},
                             "all":summary(values["contact"]+values["no_contact"])}
                           for h,values in horizons_data.items()} for split,horizons_data in checks.items()}
            assert 0 < report["validation"][25]["all"]["n"] and report["validation"][25]["all"]["mean"] <= 5
            assert report["first-CEM-population"][25]["all"]["mean"] <= 5
            save_json(folder/"analytical-validation.json",{"errors":report,"trainable_parameters":0,"training_gpu_hours":0})
        dist.barrier()
        path=folder/"scales.json"
        if not path.exists():
            for name in self.jepa[self.rank::2]:
                model=self.model(self.controllers[name][0],"vision" if name=="fast-lewm" else "blind")
                teacher=self.model(self.teacher_path,"full")
                data=datasets[0]
                source=data.root
                indices=next(sample_batches(len(data),8 if self.args.smoke else 32,116,0,1))
                batch={k:v.cuda() for k,v in default_collate([data[i] for i in indices]).items()}
                inputs=observations(batch,0)
                if name!="fast-lewm":
                    inputs.pop("pixels")
                belief=model.encode(inputs,visual_only=name=="fast-lewm")
                goal_inputs=visual_goal_inputs(batch["pixels"][:,-1].cpu().numpy(),
                     batch["proprio"][:,-1,-1].cpu().numpy(),self.spec,"cuda")
                goal=(model.visual(goal_inputs["pixels"]) if name=="fast-lewm" else teacher.encode(goal_inputs))
                random=torch.randn((len(indices)*16,5,10),device="cuda",generator=torch.Generator(device="cuda").manual_seed(42))
                latent=belief.repeat_interleave(16,0); goal=goal.repeat_interleave(16,0)
                full=predict_prefixes(model.backbone,latent,random)
                scales={}
                for i,h in enumerate(HORIZONS,1):
                    predicted=predict_prefixes(model.backbone,latent,random[:,:i].contiguous(),last_only=True)[:,-1]
                    torch.testing.assert_close(predicted,full[:,i-1],atol=3e-4,rtol=3e-4)
                    scales[h]=float((predicted-goal).square().sum(-1).median().clamp_min(1e-8))
                original=Planner(model.backbone,self.cfg["prediction"],self.cfg["evaluation"],self.stats["action"],52,"cuda")
                new=HorizonPlanner(model.backbone,self.cfg["prediction"],self.cfg["evaluation"],self.stats["action"],52,"cuda",
                                   self.pd,option(),[0,0])
                np.testing.assert_array_equal(original.plan(latent[:1],goal[:1]),new.plan(latent[:1],goal[:1]))
                save_json(folder/f"{name}-scales.json",scales)
            dist.barrier()
            if self.rank==0:
                save_json(path,{name:read(folder/f"{name}-scales.json") for name in self.jepa})
            dist.barrier()
        return read(path)

    def run(self):
        banks=self.prepare()
        data=self.diagnostics(banks)
        validation=banks["validation"]
        if self.args.planning_horizon is not None:
            c=option(self.args.planning_horizon,self.args.execution_interval,self.args.pusher_cost_weight,
                     self.args.latent_cost_scale,self.args.pusher_cost_scale)
            self.cell("manual-validation",self.args.controller,c,validation)
            return
        screening={"bank":validation["bank"][:15]}
        chosen={}
        options=[option(h,e) for h in HORIZONS for e in (1,*HORIZONS) if e<=h]
        if self.args.smoke:
            options=[option(),option(5,1),option(10,5)]
        for name in self.jepa:
            screen=sorted([(rank(self.cell("horizon-sweep/screen",name,c,screening)),i,c)
                           for i,c in enumerate(options)])
            finalists=[row[2] for row in screen[:5]]
            for candidate in (option(), next(row[2] for row in screen if row[2]["horizon"]==row[2]["execute"]),
                              next(row[2] for row in screen if row[2]["horizon"]>row[2]["execute"])):
                if candidate not in finalists:
                    finalists.append(candidate)
            _,_,chosen[name]=min((rank(self.cell("horizon-sweep/validation",name,c,validation)),i,c)
                                  for i,c in enumerate(finalists))
        scales=self.verify_and_calibrate(data)
        workspace = any(read(path)["summary"]["workspace_violation_fraction"] > 0
                        or read(path)["summary"]["action_ood_fraction"] > .05
                        for path in (self.out/"diagnostics/long-horizon-audit").rglob("measurements.json"))
        selected={}
        for name in self.jepa:
            results=[]
            for base in (option(),chosen[name]):
                if base==option() and results:
                    results.append(results[0])
                    continue
                candidates=[option(base["horizon"],base["execute"],w,scales[name][str(base["horizon"])])
                            for w in (WEIGHTS if not self.args.smoke else (0,.3))]
                # Preserve identity of the original zero-weight run.
                candidates[0]=base
                screen=sorted((rank(self.cell("pusher-cost-sweep/screen",name,c,screening)),i,c)
                              for i,c in enumerate(candidates))
                full=[row[2] for row in screen[:3]]
                if base not in full:
                    full.append(base)
                pusher={**base,"pusher_only":True}
                self.cell("pusher-cost-sweep/validation",name,pusher,validation)
                result=min((rank(self.cell("pusher-cost-sweep/validation",name,c,validation)),i,c)
                           for i,c in enumerate(full))[2]
                results.append(result)
            selected[name]={"original":option(),"horizon-optimized":chosen[name],
                            "cost-optimized":results[0],"combined":results[1]}
            if workspace:
                selected[name]["workspace-diagnostic"]={**results[1],"workspace":1.}
            if not self.args.smoke and chosen[name]!=option():
                for tag, base in (("fixed-weight-25-25",option()),("fixed-weight-selected",chosen[name])):
                    selected[name][tag]={**base,"weight":.3,"latent_scale":scales[name][str(base["horizon"])]}
        if self.rank==0:
            lock(self.out/"manifests/final-configurations.json",selected)
        dist.barrier()
        for name,variants in selected.items():
            for variant,c in variants.items():
                self.cell(f"final-evaluation/{variant}",name,c,banks["fresh"])
        for name,e in zip(self.references,(10,25)):
            self.cell("final-evaluation/bc",name,option(25,e),banks["fresh"])
        for key in TARGETS:
            for name,variants in selected.items():
                for tag in ("original","combined"):
                    if tag=="original" and not self.args.smoke:
                        continue # Original benchmark rollouts already exist on these identical manifests.
                    self.cell(f"generalization/{key}/{tag}",name,variants[tag],banks[key])
        if not self.args.smoke:
            fresh_controls = {
                "disturbance-nominal": {"event_action":25},
                "translation-20": {"event_action":25,"disturbance":"translation","severity":20},
                "friction-reference": {"physics":"friction","multiplier":1.},
                "friction-1.2": {"physics":"friction","multiplier":1.2},
            }
            for tag, protocol in fresh_controls.items():
                condition={"bank":banks["fresh"]["bank"][:20],**protocol}
                for name,variants in selected.items():
                    for variant in ("original","combined"):
                        self.cell(f"fresh-shifts/{tag}/{variant}",name,variants[variant],condition)
        if self.rank==0:
            from .planning_report import render
            render(self.root,self.out)
        dist.barrier()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime","root","source","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--planning-horizon",type=int,choices=HORIZONS,help="Run one diagnostic validation cell")
    parser.add_argument("--execution-interval",type=int,default=5)
    parser.add_argument("--pusher-cost-weight",type=float,default=0.)
    parser.add_argument("--pusher-cost-scale",type=float,default=400.)
    parser.add_argument("--latent-cost-scale",type=float,default=1.)
    parser.add_argument("--controller",default="curriculum-12k")
    args=parser.parse_args()
    if args.pusher_cost_scale<=0 or args.latent_cost_scale<=0 or args.pusher_cost_weight<0:
        parser.error("Cost scales must be positive and the pusher weight nonnegative")
    args.publish_to=None
    rank=int(os.environ["LOCAL_RANK"])
    assert torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl",timeout=timedelta(hours=8),device_id=torch.device("cuda",rank))
    try:
        assert dist.get_world_size()==2
        Optimization(args).run()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()

"""Explicit-goal BC training and matched analytical assistance evaluation."""

import argparse
from datetime import timedelta
from pathlib import Path
import os
import time

import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import default_collate

from .bc_hybrid import HybridPolicy
from .env import TactilePushT, restore, sensing
from .evaluate import SensoryHistory
from .fair_baselines import BehavioralCloning, ChunkPolicy, Suite
from .followup import read
from .generalization import lock
from .generalization_banks import make_case, rows_for_episode
from .generalization_rollout import evaluate_episode
from .planning_costs import PDModel
from .planning_expanded import Expanded
from .source import save_json
from .teacher_cache import digest
from .train import sample_batches
from .windows import ReplayWindows

WEIGHTS=(.1,.3,1.,3.,10.)


class FairBC(Expanded):
    def __init__(self,args):
        super().__init__(args)
        self.teacher_path=self.root/"teacher-joint/best.pt"
        self.phase=read(self.root/"planning-expanded/manifests/selected.json")
        self.prior_configs=read(self.root/"planning-expanded/manifests/configurations.json")
        self.prior_bank=read(self.root/"planning-expanded/manifests/bank.json")
        prior_checkpoint_manifest=read(self.root/"planning-expanded/manifests/checkpoints.json")
        expected={"curriculum-12k":(25,25,1),"curriculum-21k":(20,20,1),"abrupt-12k":(25,25,3)}
        for name,value in self.phase.items():
            c=value["configuration"]
            assert (c["horizon"],c["execute"],c["weight"])==expected[name]
            prior_config=self.prior_configs[value["key"]]
            assert prior_config["model"]==name and prior_config["planner"]==c
            assert prior_checkpoint_manifest[name]==self.hashes[name]
            resolved=read(self.root/"planning-expanded/validation"/value["key"]/"measurements.json")
            assert len(resolved["episodes"])==50
        self.cache=self.root/"baseline-comparison/embeddings"
        original=read(self.root/"baseline-comparison/behavioral-cloning/training.json")
        assert all(original[k]==v for k,v in {"global_batch":64,"updates":12000,"seed":42,"world_size":2,
                                             "lr":1e-4,"weight_decay":.01,"optimizer":"AdamW"}.items())
        self.cfg["device"]="cuda"
        self.cfg["seed"]=42
        if args.smoke:
            self.cfg["evaluation"].update(samples=12,elites=3,iterations=2)
            self.bank=self.bank[:2]
        self.spec=self.cfg["model"]
        self.fingerprints={}
        self.goals_timed={}
        self.explicit_path=None
        self.model_loading={}

    def train(self):
        args=argparse.Namespace(**vars(self.args),device="cuda",config=Path(__file__).with_name("config.json"))
        trainer=Suite(args)
        metadata=read(self.cache/"metadata.json")
        assert metadata["teacher"]==digest(self.teacher_path)
        local={ep:torch.load(self.cache/f"{ep}.pt",weights_only=True)
               for ep in {int(path.stem.split("-")[-1]) for paths in trainer.paths.values() for path in paths}}
        folder=self.out/"training"
        if self.rank==0 and not (folder/"started.json").exists():
            save_json(folder/"started.json",{"unix":time.time(),"goal_cache_reused":True})
        dist.barrier()
        steps=trainer.train("bc-explicit",folder,local)
        self.explicit_path=folder/f"step-{steps[-1]}.pt"
        if self.rank==0:
            for step in steps:
                path=folder/f"step-{step}.pt"
                target=self.out/"checkpoints"/path.name
                target.parent.mkdir(exist_ok=True)
                if not target.exists():
                    os.link(path,target)
            if not (folder/"ended.json").exists():
                save_json(folder/"ended.json",{"unix":time.time()})
        del trainer,local
        dist.barrier()

    def fresh_bank(self):
        path=self.out/"manifests"/"fresh.json"
        if self.rank==0 and not path.exists():
            excluded=set()
            for file in (self.root/"splits.json",self.root/"replay/validation.json"):
                record=read(file)
                for entries in record.get("episodes",record).values():
                    if isinstance(entries,list):
                        excluded.update(entries)
            excluded.update(r["episode"] for r in read(self.root/"baseline/source-data.json")["official_evaluation_bank"])
            for pattern in ("*/test/bank.json","*/validation/bank.json","followup/banks/*.json",
                            "baseline-comparison/banks/*.json"):
                for file in self.root.glob(pattern):
                    excluded.update(r["episode"] for r in read(file))
            for entries in read(self.root/"generalization/manifests/conditions.json").values():
                excluded.update(r["episode"] for r in entries["bank"])
            for entries in read(self.previous/"manifests/banks.json").values():
                excluded.update(r["episode"] for r in entries["bank"])
            rows=[]
            rng=np.random.default_rng(477621)
            for ep in rng.permutation(len(self.source["ep_len"])):
                ep=int(ep)
                if ep in excluded:
                    continue
                first,states=rows_for_episode(self.source,ep)
                if len(states)<=25:
                    continue
                i=int(rng.integers(len(states)-25))
                if TactilePushT.eval_state(None,states[i+25],states[i])[0]:
                    continue
                rows.append(make_case(self.source,ep,first,states,i,[25],50))
                if len(rows)==(2 if self.args.smoke else 100):
                    break
            if len(rows)<2:
                raise ValueError("Insufficient unused expert episodes for paired evaluation")
            lock(path,rows)
        dist.barrier()
        return read(path)

    @torch.inference_mode()
    def cache_goals(self,bank):
        cache=self.out/"goal-cache"
        cache.mkdir(exist_ok=True)
        todo=[]
        teacher_hash=digest(self.teacher_path)
        for row in bank[self.rank::2]:
            goal=row["goals"][0]
            path=cache/f"{goal['row']}.pt"
            if not path.exists():
                old=self.previous/"goal-cache"/path.name
                if old.exists():
                    os.link(old,path)
                else:
                    todo.append(goal)
        started=time.perf_counter()
        if todo:
            from .train import load_model
            from .evaluate import visual_goal_inputs
            import hashlib
            teacher=load_model(self.args.runtime,self.cfg,self.stats,"cuda",self.teacher_path).eval()
            for goal in todo:
                image=self.source["pixels"][goal["row"]]
                state=np.asarray(goal["state"],dtype=np.float32)
                proprio=state[[0,1,5,6]]
                emb=teacher.encode(visual_goal_inputs(image[None],proprio[None],self.spec,"cuda"))
                from .train import save_checkpoint
                save_checkpoint(cache/f"{goal['row']}.pt",{"teacher":emb.cpu(),"key":{
                    "teacher_sha256":teacher_hash,"goal_state":goal["state"],"model":self.spec,
                    "image_sha256":hashlib.sha256(image.tobytes()).hexdigest(),"proprio":proprio.tolist()}})
        save_json(cache/f"timing-{len(self.goals_timed)}-rank-{self.rank}.json",
                  {"new_goals":len(todo),"seconds":time.perf_counter()-started})
        self.goals_timed[len(self.goals_timed)]=True
        dist.barrier()
        for row in bank:
            goal=row["goals"][0]
            entry=torch.load(cache/f"{goal['row']}.pt",weights_only=True)
            assert entry["key"]["goal_state"]==goal["state"] and entry["key"]["teacher_sha256"]==teacher_hash
            self.goals[goal["row"]]=entry["teacher"].cuda()

    def bc_model(self,name):
        path=self.explicit_path if name=="explicit" else self.specs["bc-12k-10"][0]
        if path not in self.models:
            model=BehavioralCloning(self.spec,self.stats,25,explicit=name=="explicit").cuda()
            model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["model"])
            self.models[path]=model.eval().requires_grad_(False)
        return self.models[path]

    @torch.inference_mode()
    def calibrate(self):
        if self.rank==0 and not (self.out/"predictor-checks/checks.json").exists():
            cache={}
            train=ReplayWindows(self.root/"replay","train",count=500)
            indices=next(sample_batches(len(train),16,716,0,1))
            for index in indices:
                ep,_=train.index[index]
                if ep not in cache:
                    cache[ep]=torch.load(self.cache/f"{ep}.pt",weights_only=True)["teacher"]
            # Training-only proposals with identical Gaussian variance across the two policies.
            rng=torch.Generator(device="cuda").manual_seed(42)
            noise=torch.randn((16,300,25,2),device="cuda",generator=rng)
            windows=[]
            for index in indices:
                ep,start=train.index[index]
                with h5py.File(train.root/f"episode-{ep}.h5") as replay:
                    windows.append(train.window(ep,start,replay["sensory"],cache[ep]))
            batch={k:v.cuda() for k,v in default_collate(windows).items()}
            inputs={k:v[:,0] for k,v in batch.items() if k in
                    ("tactile","proprio","past_action","valid","tactile_valid")}
            constants={}
            for name in ("original","explicit"):
                model=self.bc_model(name)
                goal=batch["teacher_targets"][:,-1]
                if name=="explicit":
                    goal=torch.cat((goal,batch["proprio"][:,-1,-1,:2]),dim=-1)
                proposal=model(inputs,goal)
                normal=proposal[:,None]+noise
                constants[name]=float((normal-proposal[:,None]).square().mean((-1,-2)).median().clamp_min(1e-8))
            rows=self.verify_predictor(constants)
            save_json(self.out/"predictor-checks/checks.json",{"bc_cost_scale":constants,
                      "pusher_cost_scale":13660,"training_window_indices":indices,
                      "calibration_candidates":300,"initial_cem_std":1,"checks":rows,
                      "zero_weight":"Exact equality to unrefined BC for both checkpoints",
                      "exact_method":"Rank-one quadratic optimum, checked against CEM objective"})
        dist.barrier()
        return read(self.out/"predictor-checks/checks.json")["bc_cost_scale"]

    def verify_predictor(self,constants):
        reports=[]
        env=TactilePushT(reset_camera=False)
        rng=torch.Generator(device="cuda").manual_seed(174)
        try:
            for case,row in enumerate(self.bank[:8]):
                first,states=rows_for_episode(self.source,row["episode"])
                with h5py.File(self.root/"replay"/f"episode-{row['episode']}.h5") as file:
                    touch=file["sensory/tactile"][:len(states),:,2].max(1)>0
                starts=np.flatnonzero(touch==(case%2==0))
                offset=int(starts[len(starts)//2]) if len(starts) else 0
                for name in ("original","explicit"):
                    for kind in ("proposal","cem-perturbed"):
                        target=np.asarray(row["goals"][0]["state"])
                        restore(env,states[0],target,42)
                        history=SensoryHistory(8,32,self.stats["action"],"cuda")
                        initial=sensing(env)
                        history.append(initial["tactile"],initial["proprio"],None)
                        for action in self.source["action"][first:first+offset]:
                            obs,*_=env.step(action)
                            history.append(obs["tactile"],obs["proprio"],action)
                        obs=sensing(env)
                        model=self.bc_model(name)
                        inputs=history.model_inputs()
                        goal=self.goal(row,name)
                        unrefined=HybridPolicy(model,self.pd,self.cfg["evaluation"],self.stats["action"],42,25)
                        unrefined.observe(obs["proprio"],target)
                        ordinary=ChunkPolicy(model,25,self.stats["action"])
                        np.testing.assert_array_equal(unrefined.plan(inputs,goal),ordinary.plan(inputs,goal))
                        hybrid=HybridPolicy(model,self.pd,self.cfg["evaluation"],self.stats["action"],42,25,1,constants[name])
                        hybrid.observe(obs["proprio"],target)
                        hybrid.plan(inputs,goal)
                        proposal=hybrid.cost.proposal
                        assert hybrid.cost.components(proposal)[0].item()==0
                        exact=hybrid.cost.exact()
                        assert hybrid.cost.objective(exact).item()<=hybrid.diagnostics[0]["objective_after"]+1e-5
                        commands=proposal if kind=="proposal" else proposal+torch.randn(proposal.shape,device="cuda",generator=rng)
                        commands=(commands*hybrid.cost.scale+hybrid.cost.mean).cpu().numpy()
                        expected=PDModel.predict(torch.tensor(obs["proprio"],dtype=torch.float64),torch.tensor(commands).double(),
                                                  self.pd.response(25,"cpu",torch.float64),terminal=True).numpy()
                        for action in commands:
                            env.step(action)
                        error=float(np.linalg.norm(env._get_obs()[:2]-expected))
                        assert error<.002
                        reports.append({"policy":name,"case":case,"kind":kind,"initial_contact":bool(obs["tactile"][:,2].any()),
                                        "terminal_error":error,"exact_cost":hybrid.cost.objective(exact).item(),
                                        "cem_cost":hybrid.diagnostics[0]["objective_after"]})
        finally:
            env.close()
        return reports

    def goal(self,row,name):
        goal=row["goals"][0]
        embedding=self.goals[goal["row"]]
        if name=="explicit":
            embedding=torch.cat((embedding,torch.as_tensor(goal["state"][:2],device="cuda",dtype=embedding.dtype)[None]),dim=1)
        return embedding

    def bc_config(self,name,e,w=0.,method="cem",step=None):
        return {"family":"bc","name":name,"execute":e,"weight":w,"method":method,"step":step}

    def references(self):
        refs={}
        refs["jepa-original"]={"family":"jepa","name":"curriculum-12k","config":{
            "horizon":25,"execute":25,"weight":0,"latent_scale":1,"pusher_scale":400}}
        for name,record in self.phase.items():
            refs[f"jepa-{name}"]={"family":"jepa","name":name,"config":record["configuration"]}
        from .planning_optimization import option
        for name in ("pusher-only","direct-goal","straight-line","no-action"):
            refs[name]={"family":"analytical","name":name,
                        "config":option(pusher_only=True) if name=="pusher-only" else option(25,1)}
        return refs

    @torch.inference_mode()
    def episode(self,c,row):
        if c["family"]!="bc":
            from .planning_optimization import label
            name=c["name"]
            key=name if c["family"]=="analytical" else f"{name}/{label(c['config'])}"
            return super().rollout(key,name if c["family"]=="jepa" else None,c["config"],row)
        name=c["name"]
        model=self.bc_model(name)
        if c["step"]:
            path=self.out/"checkpoints"/f"step-{c['step']}.pt"
            if path not in self.models:
                network=BehavioralCloning(self.spec,self.stats,25,explicit=True).cuda()
                network.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["model"])
                self.models[path]=network.eval().requires_grad_(False)
            model=self.models[path]
        planner=HybridPolicy(model,self.pd,self.cfg["evaluation"],self.stats["action"],row["seed"],c["execute"],
                             c["weight"],self.scales[name],method=c["method"])
        audit=[]
        result=evaluate_episode(self.source,model,[self.goal(row,name)],planner,self.cfg,self.stats,row,{},"blind",audit=audit)
        result=self.augment(result,audit,row)
        goal=np.asarray(row["goals"][0]["state"][:2])
        for call in planner.diagnostics:
            start=call["start_action"]
            last=min(start+call["execute"],len(audit))-1
            before=np.asarray(audit[start-1]["pusher"] if start else result["initial"]["state"][:2])
            after=np.asarray(audit[last]["pusher"])
            call["actual_executed_prefix_improvement"]=float(np.linalg.norm(before-goal)-np.linalg.norm(after-goal))
        result["hybrid"]=planner.diagnostics
        result["policy_profile"]=planner.profile
        result["planning_calls"]=len(planner.latencies)
        return result

    def compatible(self,key,c,row,index):
        if self.args.smoke or c["family"]=="bc":
            return None
        from .planning_optimization import label
        path= (c["name"] if c["family"]=="analytical" else f"{c['name']}/{label(c['config'])}")
        prior=self.root/"planning-expanded"
        expected=self.prior_configs.get(path)
        model=c["name"] if c["family"]=="jepa" else None
        if expected!={"model":model,"planner":c["config"],"evaluation":self.cfg["evaluation"]}:
            return None
        if self.prior_bank[index]!=row:
            return None
        old=prior/"validation"/path/f"row-{index:03}.json"
        if old.exists():
            result=read(old)
            if (result["episode"],result["seed"],result["goal_row"],result["initial_row"])==(
                row["episode"],row["seed"],row["goals"][0]["row"],row["initial_row"]):
                result["reused_from"]=str(old)
                return result
        return None

    def sweep(self,phase,configs,bank):
        root=self.out/phase
        claims=root/"claims"/os.environ.get("SLURM_JOB_ID","local")
        claims.mkdir(parents=True,exist_ok=True)
        if self.rank==0:
            lock(root/"configurations.json",configs)
        dist.barrier()
        jobs=[(name,index) for name in configs for index in range(len(bank))]
        for key,index in jobs[self.rank::2]+jobs[1-self.rank::2]:
            folder=root/key
            folder.mkdir(exist_ok=True)
            path=folder/f"row-{index:03}.json"
            if path.exists():
                continue
            try:
                (claims/f"{key}-{index:03}").mkdir()
            except FileExistsError:
                continue
            c,row=configs[key],bank[index]
            result=(self.compatible(key,c,row,index) if phase=="validation" else None) or self.episode(c,row)
            save_json(path,result)
            if len(list(folder.glob("row-*.json")))==len(bank):
                try:
                    (claims/f"{key}-merge").mkdir()
                except FileExistsError:
                    continue
                save_json(folder/"measurements.json",{"episodes":[read(folder/f"row-{i:03}.json") for i in range(len(bank))]})
                print(f"{phase}/{key} complete ({len(bank)})",flush=True)
        dist.barrier()
        if self.rank==0:
            for name in configs:
                folder=root/name
                rows=[read(folder/f"row-{i:03}.json") for i in range(len(bank))]
                assert [r["episode"] for r in rows]==[r["episode"] for r in bank]
                if not (folder/"measurements.json").exists():
                    save_json(folder/"measurements.json",{"episodes":rows})
        dist.barrier()

    def run(self):
        from .planning_expanded_report import summary
        def selection_key(s):
            return (-s["success"],-s["object_only_success"],s["final_combined_error"],s["inference_seconds"])
        self.train()
        if self.rank==0:
            lock(self.out/"manifests/checkpoints.json",{**self.hashes,"bc-explicit":{
                "path":str(self.explicit_path),"sha256":digest(self.explicit_path),
                "step":torch.load(self.explicit_path,map_location="cpu",weights_only=True)["step"]},
                "locked_jepa_configurations_sha256":digest(self.root/"planning-expanded/manifests/selected.json")})
            lock(self.out/"manifests/validation.json",self.bank)
        dist.barrier()
        self.cache_goals(self.bank)
        self.difficulty=self.initial()
        self.scales=self.calibrate()
        configs=self.references()
        for name in ("original","explicit"):
            for e in (1,5,10,25):
                configs[f"{name}-e{e}"]=self.bc_config(name,e)
            for e in (10,25):
                for w in WEIGHTS:
                    configs[f"{name}-hybrid-e{e}-w{w:g}"]=self.bc_config(name,e,w)
        self.sweep("validation",configs,self.bank)
        chosen={}
        for name in ("explicit","original-hybrid","explicit-hybrid"):
            options=[key for key in configs if key.startswith(f"{name}-e")]
            if name=="explicit":
                options=[key for key in options if "-hybrid-" not in key]
            def order(key):
                rows=read(self.out/"validation"/key/"measurements.json")["episodes"]
                return selection_key(summary(rows))
            chosen[name]=min(options,key=order)
            chosen[name+"-matched"]=min((key for key in options if configs[key]["execute"]==25),key=order)
        validation=self.bank
        checkpoints={f"explicit-{step}-e25":self.bc_config("explicit",25,step=step)
                     for step in (4000,8000,12000) if (self.out/"checkpoints"/f"step-{step}.pt").exists()}
        if checkpoints:
            self.sweep("learning-curve",checkpoints,validation[:10])
        exact_configs={f"{name}-exact":{**configs[chosen[name]],"method":"exact"}
                       for name in ("original-hybrid","explicit-hybrid")}
        self.sweep("efficiency-check",exact_configs,validation)
        final=self.references()
        final.update({key:configs[key] for key in ("original-e10","original-e25",*chosen.values())})
        if self.rank==0:
            lock(self.out/"manifests/locked.json",{"selected":chosen,"configurations":final})
        dist.barrier()
        bank=self.fresh_bank()
        self.cache_goals(bank)
        self.bank=bank
        self.difficulty=self.initial()
        self.sweep("final-evaluation",final,bank)
        if self.rank==0:
            from .fair_bc_report import render
            render(self.out,self.root,configs,final,chosen)
        dist.barrier()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime","root","source","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    assert torch.cuda.device_count()==2
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl",timeout=timedelta(hours=6),device_id=torch.device("cuda",rank))
    try:
        assert dist.get_world_size()==2
        FairBC(args).run()
    except BaseException:
        import traceback
        traceback.print_exc()
        os._exit(1)
    else:
        dist.destroy_process_group()


if __name__=="__main__":
    main()

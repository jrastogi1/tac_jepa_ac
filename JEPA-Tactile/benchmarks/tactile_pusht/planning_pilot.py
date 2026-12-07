"""Budgeted two-GPU planning pilot for the frozen curriculum 12k student."""

import argparse
from datetime import timedelta
import hashlib
import os
from pathlib import Path
import time

import h5py
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import default_collate

from .env import TactilePushT, restore
from .evaluate import visual_goal_inputs
from .followup import read
from .generalization import lock
from .generalization_report import summarize
from .generalization_rollout import evaluate_episode
from .planning import Planner, predict_prefixes
from .planning_costs import HorizonPlanner, PDModel
from .planning_optimization import label, option
from .source import save_json
from .teacher_cache import digest
from .train import load_model, observations, sample_batches
from .windows import ReplayWindows

HORIZONS = [(5,5),(10,10),(15,15),(20,20),(10,5),(15,5)]


class Pilot:
    def __init__(self,args):
        self.args,self.out=args,args.output
        self.rank=dist.get_rank()
        self.cfg=read(Path(__file__).with_name("config.json"))
        self.old=args.root/"planning-optimization"
        self.bank=read(self.old/"manifests/banks.json")["validation"]["bank"][:20]
        self.stats=read(args.root/"replay/validation.json")["normalization"]
        self.path=args.root/"curriculum-42/latest.pt"
        assert torch.load(self.path,map_location="cpu",weights_only=True,mmap=True)["step"]==12000
        self.checkpoint={"path":str(self.path),"sha256":digest(self.path),"updates":12000}
        self.model=load_model(args.runtime,self.cfg,self.stats,"cuda",self.path).eval().requires_grad_(False)
        self.source=h5py.File(args.source,"r",rdcc_nbytes=32*1024**2)
        self.started=float(os.environ.get("PUSHT_PILOT_START",time.time()))
        self.deadline=self.started+18*60
        env=TactilePushT(reset_camera=False)
        try:
            env.reset(seed=42)
            self.pd=PDModel(env)
        finally:
            env.close()
        self.goals={}
        teacher_hash=digest(args.root/"teacher-joint/best.pt")
        for row in self.bank:
            goal=row["goals"][0]
            entry=torch.load(self.old/"goal-cache"/f"{goal['row']}.pt",weights_only=True)
            assert entry["key"]["goal_state"]==goal["state"] and entry["key"]["teacher_sha256"]==teacher_hash
            assert entry["key"]["model"]==self.cfg["model"]
            self.goals[goal["row"]]=entry["teacher"].cuda()

    @torch.inference_mode()
    def sanity(self):
        data=ReplayWindows(self.args.root/"replay","train",count=500)
        batch={k:v.cuda() for k,v in default_collate([data[i] for i in next(sample_batches(len(data),16,52,0,1))]).items()}
        initial=observations(batch,0)
        initial.pop("pixels")
        state=self.model.encode(initial)
        random=torch.randn(16,5,10,device="cuda",generator=torch.Generator(device="cuda").manual_seed(42))
        full=predict_prefixes(self.model.backbone,state,random)
        for h in (1,2,3,4,5):
            torch.testing.assert_close(predict_prefixes(self.model.backbone,state,random[:,:h].contiguous(),last_only=True)[:,-1],
                                       full[:,h-1],atol=3e-4,rtol=3e-4)
        goal=next(iter(self.goals.values()))
        original=Planner(self.model.backbone,self.cfg["prediction"],self.cfg["evaluation"],self.stats["action"],42,"cuda")
        updated=self.planner(option(),42,[0.,0.])
        np.testing.assert_array_equal(original.plan(state[:1],goal),updated.plan(state[:1],goal))

        teacher=load_model(self.args.runtime,self.cfg,self.stats,"cuda",self.args.root/"teacher-joint/best.pt").eval()
        spec=self.cfg["model"]
        goal_proprio=batch["proprio"][:,-1,-1]
        goal=teacher.encode(visual_goal_inputs(batch["pixels"][:,-1].cpu().numpy(),goal_proprio.cpu().numpy(),spec,"cuda"))
        latent_scale=(full[:,-1]-goal).square().sum(-1).median().clamp_min(1e-8).item()
        raw=random.reshape(-1,25,2)*torch.tensor(self.stats["action"]["scale"],device="cuda")+torch.tensor(
            self.stats["action"]["mean"],device="cuda")
        response=self.pd.response(25,"cuda",raw.dtype)
        pusher=torch.stack([
            PDModel.predict(obs,commands,response,terminal=True)
            for obs,commands in zip(batch["proprio"][:,0,-1],raw)])
        scale=(pusher-goal_proprio[:,:2]).square().sum(-1).median().clamp_min(1e-8).item()
        errors=[]
        env=TactilePushT(reset_camera=False)
        try:
            for row,commands in zip(self.bank[:4],raw[:4].cpu()):
                restore(env,row["state"],row["goals"][0]["state"],42,initial_velocity=False)
                state=torch.tensor(env._get_obs()[[0,1,5,6]])
                predicted=self.pd.predict(state,commands.double(),self.pd.response(25,"cpu",torch.float64),terminal=True)
                for action in commands.numpy():
                    env.step(action)
                errors.append(float(np.linalg.norm(predicted.numpy()-env._get_obs()[:2])))
        finally:
            env.close()
        return {"latent_scale":latent_scale,"pusher_scale":scale,"terminal_error_mean":float(np.mean(errors)),
                "terminal_error_max":max(errors),"sanity_sequences":len(errors),
                "pusher_enabled":bool(max(errors)<=5),"original_action_equivalence":"exact",
                "action_semantics":"Relative target = current pusher position + 100 × raw action. Pinned kinematic PD response.",
                "limitations":"The original Gaussian CEM samples without clipping. Pilot results are preliminary and use a single training seed."}

    def planner(self,c,seed,pusher_goal):
        return HorizonPlanner(self.model.backbone,self.cfg["prediction"],self.cfg["evaluation"],self.stats["action"],
                              seed,"cuda",self.pd,c,pusher_goal)

    def prior(self,c):
        options=[]
        for folder in (self.old/"horizon-sweep"/"screen",self.old/"horizon-sweep"/"validation",
                       self.old/"diagnostics"/"original"):
            path=folder/"curriculum-12k"/label(c)
            manifest=path/"resolved.json"
            if not manifest.exists():
                continue
            definition=read(manifest)
            if definition["checkpoint"]==self.checkpoint and definition["planner"]==c and definition["evaluation"]==self.cfg["evaluation"]:
                for i,row in enumerate(definition["condition"]["bank"]):
                    saved=path/f"row-{i:03}.json"
                    if saved.exists():
                        options.append((row,saved))
        return {row["episode"]:(row,path) for row,path in options}

    @torch.inference_mode()
    def one(self,name,c,i,row):
        folder=self.out/"rollouts"/name
        folder.mkdir(parents=True,exist_ok=True)
        target=folder/f"row-{i:03}.json"
        if target.exists():
            return read(target)
        planner=self.planner(c,row["seed"],row["goals"][0]["state"][:2])
        result=evaluate_episode(self.source,self.model,[self.goals[row["goals"][0]["row"]]],planner,self.cfg,
                                self.stats,row,{"bank":[]}, "blind")
        save_json(target,result)
        return result

    def cell(self,name,c,bank):
        folder=self.out/"rollouts"/name
        folder.mkdir(parents=True,exist_ok=True)
        lock(folder/"resolved.json",{"checkpoint":self.checkpoint,"planner":c,"bank":bank,"evaluation":self.cfg["evaluation"]})
        cache=self.prior(c)
        rows=[]
        reused=0
        for i,row in enumerate(bank):
            dest=folder/f"row-{i:03}.json"
            if row["episode"] in cache:
                old,source=cache[row["episode"]]
                if row==old:
                    prior=read(source)
                    if prior["seed"]==row["seed"] and prior["goal_row"]==row["goals"][0]["row"]:
                        if not dest.exists():
                            os.link(source,dest)
                            reused+=1
            if not dest.exists() and time.time()>=self.deadline:
                break
            result=self.one(name,c,i,row)
            assert (result["episode"],result["seed"],result["initial_row"],result["goal_row"])==(
                row["episode"],row["seed"],row["initial_row"],row["goals"][0]["row"])
            rows.append(result)
        if rows:
            save_json(folder/"measurements.json",{"episodes":rows,"summary":summarize(rows),"complete":len(rows)==len(bank),
                                                  "requested":len(bank),"reused_this_run":reused})
        print(f"{name}: {len(rows)}/{len(bank)} episodes",flush=True)

    def run(self):
        sanity=self.out/"sanity.json"
        if self.rank==0 and not sanity.exists():
            save_json(sanity,self.sanity())
        dist.barrier()
        checks=read(sanity)
        scale={"latent_scale":checks["latent_scale"],"pusher_scale":checks["pusher_scale"]}
        plan={"Baseline":option(),**{f"A{i}":option(h,e) for i,(h,e) in enumerate(HORIZONS,1)}}
        if checks["pusher_enabled"]:
            plan.update({f"B{i}":option(weight=w,**scale) for i,w in enumerate((.1,1.,10.),1)})
            plan["Pusher-only"]=option(**scale,pusher_only=True)
        perf_file=self.out/"plan.json"
        if self.rank==0 and not perf_file.exists():
            jobs=tuple(plan.values())
            sample=[]
            for i in range(3):
                start=time.perf_counter()
                self.one("benchmark",option(5,5),i,self.bank[i])
                sample.append(time.perf_counter()-start)
            seconds_per_call=float(np.median(sample))/10
            projected=20*sum(int(np.ceil(50/c["execute"])) for c in jobs)*seconds_per_call/2
            count=10 if projected+time.time()-self.started>15*60 else 20
            lock(perf_file,{"configurations":plan,"bank":self.bank[:count],"projected_seconds_at_20":projected,
                            "benchmark_episode_seconds":sample})
        dist.barrier()
        resolved=read(perf_file)
        bank=resolved["bank"]
        priority=(["Baseline","A1","A2","A3","A4","A5","A6","B1","B2","B3","Pusher-only"] if self.rank==0 else
                  ["B1","B2","B3","Baseline","A1","A2","A3","A4","A5","A6","Pusher-only"])
        claims=self.out/"claims"/os.environ.get("SLURM_JOB_ID","local")
        claims.mkdir(parents=True,exist_ok=True)
        for name in priority:
            if name not in plan or time.time()>=self.deadline:
                continue
            previous=self.out/"rollouts"/name/"measurements.json"
            if previous.exists() and read(previous)["complete"]:
                continue
            try:
                (claims/name).mkdir()
            except FileExistsError:
                continue
            self.cell(name,plan[name],bank)
        dist.barrier()
        if self.rank==0:
            from .planning_pilot_report import compare, render
            candidate=compare(self.out,plan)
            if candidate and candidate[1] and candidate[2] and time.time()+90<self.deadline:
                _,a,b=candidate
                added=option(plan[a]["horizon"],plan[a]["execute"],plan[b]["weight"],**scale)
                plan["Combined"]=added
        comm=[plan if self.rank==0 else None]
        dist.broadcast_object_list(comm,src=0)
        plan=comm[0]
        if "Combined" in plan and self.rank==0:
            self.cell("Combined",plan["Combined"],bank)
        dist.barrier()
        if self.rank==0:
            render(self.out,plan,self.started)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","runtime","source","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    assert torch.cuda.device_count()==2
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl",timeout=timedelta(minutes=12),device_id=torch.device("cuda",rank))
    try:
        assert dist.get_world_size()==2
        Pilot(args).run()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()

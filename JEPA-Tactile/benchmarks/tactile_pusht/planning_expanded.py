"""Matched validation sweep of frozen JEPA, BC and analytical Push-T controls."""

import argparse
from datetime import timedelta
import math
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
from .fair_baselines import BehavioralCloning, ChunkPolicy
from .followup import read
from .generalization import controllers, lock
from .generalization_banks import angle_difference, rows_for_episode
from .generalization_rollout import errors, evaluate_episode
from .planning import Planner, predict_prefixes
from .planning_costs import HorizonPlanner, PDModel
from .planning_optimization import label, option
from .source import save_json
from .teacher_cache import digest
from .train import load_model, observations, sample_batches
from .windows import ReplayWindows


class ProprioceptionOnly:
    def encode(self, inputs, **kwargs):
        return inputs["proprio"][:, -1]


class DirectControl:
    def __init__(self, mode, pd):
        self.mode = mode
        self.step = 0
        self.latencies = []
        velocity, weights = pd.response(1, "cpu", torch.float64)
        self.velocity = velocity.item()
        self.response = weights.item()

    def observe(self, proprio, target):
        self.current = np.asarray(proprio, dtype=np.float64)
        self.target = np.asarray(target[:2], dtype=np.float64)
        if self.step == 0:
            self.initial = self.current[:2].copy()

    def plan(self, observation, unused_goal):
        started = time.perf_counter()
        self.step += 1
        destination = self.target
        if self.mode == "straight-line":
            destination = self.initial + min(self.step / 25, 1.) * (self.target - self.initial)
        elif self.mode == "no-action":
            destination = self.initial
        command = (destination - self.current[:2] - self.velocity * self.current[2:]) / self.response
        # Direct-control baselines use the documented raw action range. CEM and BC remain unchanged.
        result = np.clip(command, -1, 1)[None]
        self.latencies.append(time.perf_counter() - started)
        return result


class Expanded:
    def __init__(self, args):
        self.args,self.out,self.root=args,args.output,args.root
        self.rank=dist.get_rank()
        self.cfg=read(Path(__file__).with_name("config.json"))
        self.stats=read(self.root/"replay/validation.json")["normalization"]
        self.source=h5py.File(args.source,"r",rdcc_nbytes=32*1024**2)
        self.previous=self.root/"planning-optimization"
        self.pilot=self.root/"planning-pilot"
        self.bank=read(self.previous/"manifests/banks.json")["validation"]["bank"]
        assert len(self.bank)==50 and len({row["episode"] for row in self.bank})==50
        self.names=("curriculum-12k","curriculum-21k","abrupt-12k")
        specs=controllers(self.root)
        specs.update(controllers(self.root,extended=True))
        self.specs=specs
        handoff=read(self.root/"followup/teacher-target-cache/handoff.json")
        assert handoff["variants"]["curriculum"]["checkpoint_step"]==16250
        self.hashes={}
        for name in (*self.names,"bc-12k-10","bc-12k-25"):
            path,_,_,step=specs[name]
            assert torch.load(path,map_location="cpu",weights_only=True,mmap=True)["step"]==step
            self.hashes[name]={"path":str(path),"sha256":digest(path),"updates":step}
        env=TactilePushT(reset_camera=False)
        try:
            env.reset(seed=42)
            self.pd=PDModel(env)
        finally:
            env.close()
        self.goals={}
        teacher_hash=digest(self.root/"teacher-joint/best.pt")
        for row in self.bank:
            goal=row["goals"][0]
            cached=torch.load(self.previous/"goal-cache"/f"{goal['row']}.pt",weights_only=True)
            assert cached["key"]["teacher_sha256"]==teacher_hash and cached["key"]["goal_state"]==goal["state"]
            assert cached["key"]["model"]==self.cfg["model"]
            self.goals[goal["row"]]=cached["teacher"].cuda()
        self.models={}
        self.action_range=np.asarray(read(self.previous/"diagnostics/action-semantics.json")["training_command_percentile_bounds"])

    def model(self,name):
        key="bc" if name.startswith("bc-") else name
        if key not in self.models:
            path,mode,_,_=self.specs[name]
            if mode=="bc":
                model=BehavioralCloning(self.cfg["model"],self.stats,25).cuda()
                model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["model"])
            else:
                model=load_model(self.args.runtime,self.cfg,self.stats,"cuda",path)
            self.models[key]=model.eval().requires_grad_(False)
        return self.models[key]

    @torch.inference_mode()
    def calibrate(self):
        data=ReplayWindows(self.root/"replay","train",count=500)
        idx=next(sample_batches(len(data),16,52,0,1))
        batch={key:value.cuda() for key,value in default_collate([data[i] for i in idx]).items()}
        initial=observations(batch,0)
        initial.pop("pixels")
        teacher=load_model(self.args.runtime,self.cfg,self.stats,"cuda",self.root/"teacher-joint/best.pt").eval()
        goal_proprio=batch["proprio"][:,-1,-1]
        goal=teacher.encode(visual_goal_inputs(batch["pixels"][:,-1].cpu().numpy(),goal_proprio.cpu().numpy(),
                                               self.cfg["model"],"cuda"))
        random=torch.randn(16,5,10,device="cuda",generator=torch.Generator(device="cuda").manual_seed(42))
        raw=random.reshape(-1,25,2)*torch.tensor(self.stats["action"]["scale"],device="cuda")+torch.tensor(
            self.stats["action"]["mean"],device="cuda")
        scales={}
        checks=read(self.pilot/"sanity.json")
        for name in self.names:
            model=self.model(name)
            belief=model.encode(initial)
            for h in (20,25):
                actions=random[:,:h//5].contiguous()
                latent=predict_prefixes(model.backbone,belief,actions,last_only=True)[:,-1]
                values=(latent-goal).square().sum(-1)
                response=self.pd.response(h,"cuda",raw.dtype)
                predicted=torch.stack([PDModel.predict(obs,cmd,response,terminal=True)
                                        for obs,cmd in zip(batch["proprio"][:,0,-1],raw[:,:h])])
                pusher=(predicted-goal_proprio[:,:2]).square().sum(-1).median().item()
                scales[f"{name}/{h}"]={"latent_scale":max(values.median().item(),1e-8),"pusher_scale":max(pusher,1e-8)}
                if h==25:
                    original=Planner(model.backbone,self.cfg["prediction"],self.cfg["evaluation"],self.stats["action"],52,"cuda")
                    updated=HorizonPlanner(model.backbone,self.cfg["prediction"],self.cfg["evaluation"],self.stats["action"],
                                           52,"cuda",self.pd,option(),[0,0])
                    probe=actions.reshape(1,len(actions),1,-1)
                    info={"belief":belief[:1].expand(1,len(actions),-1),
                          "goal_latent":goal[:1].expand(1,len(actions),-1)}
                    torch.testing.assert_close(original.solver.model.get_cost(info,probe),
                                               updated.cost.get_cost(info,probe),rtol=0,atol=0)
                    updated.cost.events.clear()
                    np.testing.assert_array_equal(original.plan(belief[:1],goal[:1]),updated.plan(belief[:1],goal[:1]))
        scales["curriculum-12k/25"]={k:checks[k] for k in ("latent_scale","pusher_scale")}
        return scales

    def initial(self):
        env=TactilePushT(reset_camera=False)
        result={}
        try:
            for row in self.bank:
                goal=row["goals"][0]
                restore(env,row["state"],goal["state"],42,initial_velocity=False)
                state=env._get_obs()
                metrics=errors(state,np.asarray(goal["state"]))
                result[str(row["episode"])]={
                    "state":state.tolist(),"pusher_error":metrics[0],"block_error":metrics[1],
                    "angle_error":metrics[2],"combined_error":metrics[3],
                    "object_only_success":bool(metrics[1]<20 and metrics[2]<math.pi/9),
                    "official_success":bool(metrics[3]<20 and metrics[2]<math.pi/9),
                    "contact":bool(env.ring.values[:,2].any()),
                    "expert_block_translation":goal["block_distance"],"expert_block_rotation":goal["rotation"],
                    "expert_pusher_displacement":goal["pusher_distance"],
                }
        finally:
            env.close()
        return result

    def validate_predictor(self):
        env=TactilePushT(reset_camera=False)
        rng=np.random.default_rng(628)
        stats=[]
        episodes=read(self.root/"replay/validation.json")["episodes"]["validation"]
        response=self.pd.response(25,"cpu",torch.float64)
        try:
            for i in range(120):
                episode=int(episodes[i%len(episodes)])
                first,states=rows_for_episode(self.source,episode)
                path=self.root/"replay"/f"episode-{episode}.h5"
                with h5py.File(path) as replay:
                    touch=replay["sensory/tactile"][:len(states)-25,:,2].max(1)>0
                    candidates=np.flatnonzero(touch==(i%2==0))
                    start=int(rng.choice(candidates)) if len(candidates) else 0
                restore(env,states[0],states[-1],42)
                for action in self.source["action"][first:first+start]:
                    env.step(action)
                kinds=("expert","demonstrated-range","cem-initial-gaussian")
                kind=kinds[(i//2)%3]
                if kind=="expert":
                    actions=self.source["action"][first+start:first+start+25]
                elif kind=="demonstrated-range":
                    actions=rng.uniform(*self.action_range,size=(25,2))
                else:
                    actions=rng.standard_normal((25,2))*np.asarray(self.stats["action"]["scale"])+self.stats["action"]["mean"]
                before=env._get_obs()
                contact=bool(env.ring.values[:,2].any())
                estimate=self.pd.predict(torch.tensor(before[[0,1,5,6]]),torch.tensor(actions).double(),response).numpy()
                for j,action in enumerate(actions,1):
                    env.step(action)
                    if j%5==0:
                        stats.append({"sequence":i,"episode":episode,"kind":kind,"horizon":j,
                                      "initial_contact":contact,
                                      "ood":bool(np.any((actions[:j]<self.action_range[0])|(actions[:j]>self.action_range[1]))),
                                      "actual_displacement":float(np.linalg.norm(env._get_obs()[:2]-before[:2])),
                                      "error":float(np.linalg.norm(env._get_obs()[:2]-estimate[j-1]))})
        finally:
            env.close()
        save_json(self.out/"predictor-validation/samples.json",stats)

    def configs(self,scales):
        configs={}
        for name in self.names:
            for h,e,w in [(25,25,w) for w in (0,.1,.3,1,3,10)]+[(20,20,0),(20,20,1)]:
                c=option(h,e,w,**scales[f"{name}/{h}"]) if w else option(h,e)
                configs[f"{name}/{label(c)}"]=(name,c)
        configs["pusher-only"]=(None,option(pusher_only=True))
        for name in ("direct-goal","straight-line","no-action"):
            configs[name]=(None,option(25,1))
        for name,e in (("bc-12k-10",10),("bc-12k-25",25)):
            configs[name]=(name,option(25,e))
        return configs

    @torch.inference_mode()
    def rollout(self,key,name,c,row,video=None):
        if name is None:
            model=ProprioceptionOnly()
            goal=None
            if key=="pusher-only":
                planner=HorizonPlanner(None,self.cfg["prediction"],self.cfg["evaluation"],self.stats["action"],
                                       row["seed"],"cuda",self.pd,c,row["goals"][0]["state"][:2])
            else:
                planner=DirectControl(key,self.pd)
        else:
            model=self.model(name)
            goal=self.goals[row["goals"][0]["row"]]
            if name.startswith("bc-"):
                planner=ChunkPolicy(model,c["execute"],self.stats["action"])
            else:
                planner=HorizonPlanner(model.backbone,self.cfg["prediction"],self.cfg["evaluation"],self.stats["action"],
                                       row["seed"],"cuda",self.pd,c,row["goals"][0]["state"][:2])
        audit=[]
        result=evaluate_episode(self.source,model,[goal],planner,self.cfg,self.stats,row,{}, "blind",video,audit)
        return self.augment(result,audit,row)

    def augment(self,result,audit,row):
        assert not result["success"] or result["object_only_success"]
        initial=self.difficulty[str(row["episode"])]
        last=np.asarray(audit[-1]["block"])
        first=np.asarray(initial["state"][2:5])
        pusher=np.asarray([x["pusher"] for x in audit])
        actions=np.asarray([x["action"] for x in audit])
        target=np.asarray(row["goals"][0]["state"])
        object_frames=[i for i,r in enumerate(result["trace"]) if r[1]<20 and r[2]<math.pi/9]
        result.update(initial=initial,audit=audit,actual_block_displacement=float(np.linalg.norm(last[:2]-first[:2])),
                      actual_block_rotation=angle_difference(last[2],first[2]),
                      pusher_at_object_success=result["trace"][object_frames[0]][0] if object_frames else None,
                      later_object_success_lost=bool(object_frames and len(object_frames)!=50-object_frames[0]),
                      workspace_violation_fraction=float(np.any((pusher<0)|(pusher>512),axis=1).mean()),
                      action_ood_fraction=float(np.any((actions<self.action_range[0])|(actions>self.action_range[1]),axis=1).mean()),
                      pusher_target_reached=bool(np.min(np.linalg.norm(pusher-target[:2],axis=1))<20),
                      actual_initial_to_final_block_error_change=initial["block_error"]-result["final_block_position_error"])
        return result

    def existing_rows(self,name,c):
        if name not in self.names:
            return {}
        found={}
        for prefix in ("diagnostics/original","horizon-sweep/screen","horizon-sweep/validation"):
            folder=self.previous/prefix/name/label(c)
            if not (folder/"resolved.json").exists():
                continue
            old=read(folder/"resolved.json")
            if old["checkpoint"]!=self.hashes[name] or old["planner"]!=c or old["evaluation"]!=self.cfg["evaluation"]:
                continue
            for i,row in enumerate(old["condition"]["bank"]):
                path=folder/f"row-{i:03}.json"
                if path.exists():
                    found[row["episode"]]=(row,path)
        return found

    def run(self):
        manifests=self.out/"manifests"
        if self.rank==0:
            lock(manifests/"bank.json",self.bank)
            lock(manifests/"checkpoints.json",self.hashes)
            if not (manifests/"scales.json").exists():
                lock(manifests/"scales.json",self.calibrate())
            if not (manifests/"initial-difficulty.json").exists():
                lock(manifests/"initial-difficulty.json",self.initial())
            if not (self.out/"predictor-validation/samples.json").exists():
                self.validate_predictor()
        dist.barrier()
        self.difficulty=read(manifests/"initial-difficulty.json")
        configs=self.configs(read(manifests/"scales.json"))
        if self.rank==0:
            lock(manifests/"configurations.json",{k:{"model":m,"planner":c,"evaluation":self.cfg["evaluation"]}
                                                 for k,(m,c) in configs.items()})
        dist.barrier()
        tasks=[(key,index) for key in configs for index in range(len(self.bank))]
        claims=self.out/"claims"/os.environ.get("SLURM_JOB_ID","local")
        claims.mkdir(parents=True,exist_ok=True)
        priors={key:self.existing_rows(name,c) for key,(name,c) in configs.items()}
        # Independent episode claims allow either GPU to finish remaining work.
        for key,i in tasks[self.rank::2]+tasks[1-self.rank::2]:
            folder=self.out/"validation"/key
            folder.mkdir(parents=True,exist_ok=True)
            target=folder/f"row-{i:03}.json"
            if target.exists():
                continue
            try:
                (claims/f"{key.replace('/','-')}-{i:03}").mkdir()
            except FileExistsError:
                continue
            row=self.bank[i]
            name,c=configs[key]
            prior=priors[key].get(row["episode"])
            result=read(prior[1]) if prior and prior[0]==row else None
            if result and result.get("audit") and result["seed"]==row["seed"]:
                result=self.augment(result,result["audit"],row)
                result["reused_from"]=str(prior[1])
            else:
                result=self.rollout(key,name,c,row)
            assert (result["episode"],result["seed"],result["goal_row"])==(row["episode"],row["seed"],row["goals"][0]["row"])
            save_json(target,result)
            if len(list(folder.glob("row-*.json")))==50:
                try:
                    (claims/f"{key.replace('/','-')}-merge").mkdir()
                except FileExistsError:
                    continue
                save_json(folder/"measurements.json",{"episodes":[read(folder/f"row-{i:03}.json") for i in range(50)]})
                print(f"{key}: 50/50",flush=True)
        dist.barrier()
        if self.rank==0:
            for key in configs:
                folder=self.out/"validation"/key
                rows=[read(folder/f"row-{i:03}.json") for i in range(50)]
                assert [r["episode"] for r in rows]==[r["episode"] for r in self.bank]
                if not (folder/"measurements.json").exists():
                    save_json(folder/"measurements.json",{"episodes":rows})
            from .planning_expanded_report import render
            videos=render(self.out,configs,self.difficulty)
            save_json(self.out/"videos/selection.json",videos)
        dist.barrier()
        videos=read(self.out/"videos/selection.json")
        tasks=[(case,key,value["episode"]) for case,value in videos.items() for key in value["controllers"]]
        for case,key,episode in tasks[self.rank::2]:
            path=self.out/"videos"/case/f"{key.replace('/','-')}.mp4"
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                row=next(row for row in self.bank if row["episode"]==episode)
                self.rollout(key,*configs[key],row,path)
        dist.barrier()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime","root","source","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    args=parser.parse_args()
    rank=int(os.environ["LOCAL_RANK"])
    assert torch.cuda.device_count()==2
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl",timeout=timedelta(hours=4),device_id=torch.device("cuda",rank))
    try:
        assert dist.get_world_size()==2
        Expanded(args).run()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main()

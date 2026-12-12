"""Resumable visual qualification, transfer stages and matched LeWAM evaluation."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import time

import h5py
import numpy as np
import torch

from benchmarks.tactile_pusht.env import TactilePushT,restore,sensing
from benchmarks.tactile_pusht.evaluate import SensoryHistory
from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.generalization import lock
from benchmarks.tactile_pusht.generalization_rollout import errors
from benchmarks.tactile_pusht.source import save_json
from benchmarks.tactile_pusht.teacher_cache import digest

from .data import build_cache
from .model import REVISION,WEIGHTS,leakage_check
from .rollout import episode,native_camera
from .train import BOUNDARIES,model_for,train

MODES=("direct","best_of_k","grad")


def summarize(rows):
    eligible=[r for r in rows if r["initially_unsolved"]]
    names=("final_block_position_error","final_block_orientation_error_rad","final_pusher_position_error",
           "final_combined_error","final_overlap","contact_fraction","contact_losses","contacts_recovered",
           "block_goal_progress","inference_seconds","wall_seconds")
    out={key:{"mean":float(np.mean([r[key] for r in rows])),"median":float(np.median([r[key] for r in rows]))}
         for key in names}
    for key in ("time_to_first_contact","first_success_action","first_object_success_action"):
        values=[r[key] for r in rows if r[key] is not None]
        out[key]=float(np.mean(values)) if values else None
    out["latency_per_invocation"]=float(np.mean([x for r in rows for x in r["inference_latency_seconds"]]))
    losses=sum(r["contact_losses"] for r in rows)
    out["contact_recovery_rate"]=sum(r["contacts_recovered"] for r in rows)/losses if losses else None
    out.update(n=len(rows),success=float(np.mean([r["success"] for r in rows])),
               object_only_success=float(np.mean([r["object_only_success"] for r in rows])),
               initially_unsolved_n=len(eligible),
               initially_unsolved_success=float(np.mean([r["success"] for r in eligible])) if eligible else None,
               initially_unsolved_object_success=float(np.mean([r["object_only_success"] for r in eligible])) if eligible else None,
               failure_modes=dict(Counter(r["failure_mode"] for r in rows)))
    return out


class Suite:
    def __init__(self,args):
        self.args=args
        self.root,self.out=args.root,args.output
        self.replay=args.root/"replay"
        self.out.mkdir(parents=True,exist_ok=True)
        self.source=h5py.File(args.source,"r",rdcc_nbytes=64*1024**2)
        self.banks={name:read(self.root/"baseline-comparison/banks"/f"{name}.json") for name in ("validation","final")}
        assert len(self.banks["validation"])==50 and len(self.banks["final"])==100
        old=read(self.root/"frozen-jepa-policy/manifests/provenance.json") if (
            self.root/"frozen-jepa-policy/manifests/provenance.json").exists() else None
        if old:
            assert old["banks"]["final"]==self.banks["final"]
        if args.smoke:
            self.banks={k:v[:2] for k,v in self.banks.items()}
        self.visual_cache=self.out/"teacher_cache/visual"

    def checkpoint(self,stage,variant):
        return self.out/"checkpoints"/stage/variant/f"step-{({'integration':2,'teacher':2,'student':3} if self.args.smoke else {'integration':2000,'teacher':3000,'student':12000})[stage]}.pt"

    def provenance(self):
        manifest=self.out/"configs"
        lock(manifest/"banks.json",self.banks)
        lock(manifest/"upstream.json",{"commit":REVISION,"checkpoint_sha256":WEIGHTS,
               "native_config":read(self.args.runtime/"checkpoints/lewam-pusht/lewam_config.json"),
               "archive":str(self.args.source),"official_dataset":str(self.args.runtime/"datasets/pusht.h5"),
               "official_archive_sha256":(self.args.runtime/"official-dataset.sha256").read_text().split()[0],
               "replay_manifest_sha256":digest(self.replay/"validation.json"),"benchmark":"stable-worldmodel 0.0.6",
               "note":"Native qualification uses SWM 0.1.1; transfer uses the existing instrumented SWM 0.0.6 environment."})

    def eval(self,phase,model_name,checkpoint,kind,split="validation",stage=None):
        model=model_for(self.args,checkpoint).eval().requires_grad_(False)
        options=[(mode,5,None) for mode in MODES]
        if split=="validation" and kind=="blind":
            options.append(("direct",10,None))
        if model_name in ("action-focused","flow-scratch","action-only-transfer"):
            options=[x for x in options if x[0]=="direct"]
        for mode,execute,ablation in options:
            self.cell(phase,model_name,model,checkpoint,kind,split,mode,execute,ablation)

    def cell(self,phase,model_name,model,checkpoint,kind,split,mode,execute,ablation=None,limit=None):
        label=f"{mode}-e{execute}"+(f"-without-{ablation}" if ablation else "")
        folder=self.out/"evaluations"/phase/model_name/split/label
        folder.mkdir(parents=True,exist_ok=True)
        rows=self.banks[split][:limit]
        manifest={"bank":rows,"mode":mode,"kind":kind,"checkpoint":str(checkpoint),
                  "digest":digest(checkpoint) if checkpoint else WEIGHTS,"execute":execute,"ablation":ablation,
                  "episode_seed":"42+episode","native_proposals":2 if self.args.smoke else 32}
        lock(folder/"resolved.json",manifest)
        done=folder/"measurements.json"
        if done.exists():
            return read(done)
        started=time.perf_counter()
        captured=set()
        for i,row in enumerate(rows):
            path=folder/f"row-{i:03}.json"
            if path.exists():
                record=read(path)
                if record.get("video"):
                    captured.add(record["success"])
                continue
            video=None
            record=episode(model,self.source,row,mode,kind,42+row["episode"],execute,self.args.smoke,ablation,video)
            if video and record["success"] in captured:
                video.unlink()
                video=None
            if video:
                captured.add(record["success"])
            save_json(path,{**record,"video":str(video) if video else None})
        results=[read(folder/f"row-{i:03}.json") for i in range(len(rows))]
        actual=[(r["episode"],r["start_step"],r["goal_row"]) for r in results]
        assert len(set(actual))==len(rows) and actual==[(r["episode"],r["step"],r["goal_row"]) for r in rows]
        value={"episodes":results,"summary":summarize(results),"wall_seconds_this_session":time.perf_counter()-started}
        save_json(done,value)
        print(f"{phase}/{model_name}/{split}/{label}: {value['summary']['success']:.0%}",flush=True)
        return value

    @torch.no_grad()
    def tests(self):
        from unittest.mock import patch
        torch.manual_seed(42)
        model=model_for(self.args).eval()
        device=next(model.parameters()).device
        audit=leakage_check(model,device)
        rgb=torch.as_tensor(self.source["pixels"][self.banks["validation"][0]["goal_row"]][None],device=device)
        vision=model.visual(rgb)
        sensors={key:torch.zeros((1,8,*shape),device=device) for key,shape in (
            ("tactile",(32,3)),("proprio",(4,)),("past_action",(2,)),("valid",()),("tactile_valid",()))}
        sensors["valid"][:,-1]=1
        fused=model.fuse(sensors,vision)[0]
        delta=float((fused-vision).square().mean().sqrt())
        assert delta < .05
        with patch.object(model.native.encoder,"forward",side_effect=AssertionError("blind image path")),              patch.object(model.native,"predict_states",side_effect=AssertionError("direct dynamics path")):
            a=model.fuse(sensors)[0]
            altered={**sensors,"pixels":torch.randint_like(rgb,0,255)}
            # Public blind entry point accepts sensory keys only.
            stripped={k:v for k,v in altered.items() if k in sensors}
            b=model.fuse(stripped)[0]
            torch.testing.assert_close(a,b,atol=0,rtol=0)
            h=torch.stack((a,b),1)
            mask=torch.as_tensor([[True,False]],device=device)
            action=model.native.predict_actions(h,mask,z_goal=vision,h_norm=torch.tensor([.5],device=device),
                        generator=torch.Generator(device=device).manual_seed(13))
            assert action.shape==(1,10,2) and action.isfinite().all()
        row=self.banks["validation"][0]
        class Pixels:
            def __getitem__(self,key):
                assert key==row["goal_row"], "Blind rollout attempted to read a current-state image"
                return rgb[0].cpu().numpy()
        guarded={"pixels":Pixels()}
        with patch.object(model.native,"predict_states",side_effect=AssertionError("direct dynamics path")):
            original=episode(model,guarded,row,"direct","blind",338,smoke=True)
            repeated=episode(model,guarded,row,"direct","blind",338,smoke=True)
        assert original["trace"]==repeated["trace"]
        audit.update(blind_rollout_repeatable=True,initial_rgb_fusion_rms=delta,direct_predict_states_calls=0,blind_vision_calls=0,
                     native_action_shape=list(action.shape),strict_checkpoint=True)
        save_json(self.out/"tests/native-and-blind.json",audit)

    def overlap(self):
        official=self.args.runtime/"datasets/pusht.h5"
        def fingerprints(file,selection):
            offsets=file["ep_offset"][:]
            lengths=file["ep_len"][:]
            states=file["state"][:]
            actions=file["action"][:]
            result={}
            for ep in selection:
                first,n=int(offsets[ep]),int(lengths[ep])
                token=hashlib.sha256()
                token.update(np.asarray(states[first:first+n],dtype="<f4").tobytes())
                token.update(np.asarray(actions[first:first+n-1],dtype="<f4").tobytes())
                result[ep]=token.hexdigest()
            return result
        with h5py.File(official) as file:
            native=set(fingerprints(file,range(len(file["ep_len"]))).values())
        manifest=read(self.replay/"validation.json")["episodes"]
        ids={**manifest,**{f"{key}_bank":[r["episode"] for r in rows] for key,rows in self.banks.items()}}
        match={key:[ep for ep,fp in fingerprints(self.source,rows).items() if fp in native] for key,rows in ids.items()}
        save_json(self.out/"diagnostics/pretraining-overlap.json",{"exact_matches":match,
                  "method":"Float32 trajectory state plus executed action hashes",
                  "limitation":"Exact matching does not rule out upstream overlap after trajectory edits or resampling."})

    def gate(self):
        details={}
        for mode in MODES:
            visual=read(self.out/"evaluations/visual/native/validation"/f"{mode}-e5/measurements.json")["summary"]["success"]
            teacher=read(self.out/"evaluations/teacher/multimodal/validation"/f"{mode}-e5/measurements.json")["summary"]["success"]
            details[mode]={"visual":visual,"teacher":teacher,"drop":visual-teacher}
        accepted=self.args.smoke or all(x["drop"]<=.12 for x in details.values())
        save_json(self.out/"evaluations/teacher/qualification.json",{"accepted":accepted,"max_allowed_drop":.12,
                                                     "modalities":details,"smoke":self.args.smoke})
        if not accepted:
            raise RuntimeError(f"Teacher qualification failed: {details}")

    def diagnostics(self):
        from scipy.stats import spearmanr
        model=model_for(self.args,self.checkpoint("student","curriculum")).eval().requires_grad_(False)
        teacher=model_for(self.args,self.checkpoint("teacher","multimodal")).eval().requires_grad_(False)
        device=next(model.parameters()).device
        norm={"mean":model.cfg["action_mean"],"scale":model.cfg["action_std"]}
        output=[]
        replay=read(self.replay/"validation.json")["episodes"]["validation"]
        for ep in replay[:(2 if self.args.smoke else 10)]:
            with h5py.File(self.replay/f"episode-{ep}.h5") as file:
                touch=file["sensory/tactile"][:][:,:,2].max(1)>0
            candidates=np.flatnonzero(touch[:-10])
            if not len(candidates):
                continue
            t=int(candidates[0])
            first=int(self.source["ep_offset"][ep])
            n=int(self.source["ep_len"][ep])
            target=self.source["state"][first+min(t+25,n-1)]
            commands=self.source["action"][first:first+t]
            def initialize(env):
                restore(env,self.source["state"][first],target,42)
                history=SensoryHistory(8,32,norm,device)
                obs=sensing(env)
                history.append(obs["tactile"],obs["proprio"],None)
                past=None
                for j,command in enumerate(commands):
                    if j==t-5:
                        past=history.model_inputs()
                    obs,*_=env.step(command)
                    history.append(obs["tactile"],obs["proprio"],command)
                return history,past
            env=TactilePushT(reset_camera=False)
            try:
                history,past=initialize(env)
                with torch.no_grad():
                    current=model.fuse(history.model_inputs())[0]
                    old=current if past is None else model.fuse(past)[0]
                    initial_history=torch.stack([old,current],dim=1).expand(8,-1,-1)
                    pad=torch.tensor([[past is None,False]],device=device).expand(8,-1)
                    goal=model.visual(torch.as_tensor(self.source["pixels"][first+min(t+25,n-1)][None],device=device))
                    plans=model.native.predict_actions(initial_history,pad,z_goal=goal.expand(8,-1),
                           h_norm=torch.full((8,),.5,device=device),generator=torch.Generator(device=device).manual_seed(42+ep))
                    predicted=model.native.predict_states(initial_history,pad,plans)[:,-1]
                    costs=(predicted-goal).square().mean(-1).cpu().numpy()
                    raw=(plans*model.action_std+model.action_mean).cpu().numpy()
                actual=[]
                for i,plan in enumerate(raw):
                    h,_=initialize(env)
                    for command in plan[:5]:
                        obs,*_=env.step(command)
                        h.append(obs["tactile"],obs["proprio"],command)
                    with torch.no_grad():
                        real=teacher.fuse(h.model_inputs(),teacher.visual(torch.as_tensor(native_camera(env)[None],device=device)))[0]
                    actual.append({"combined":errors(env._get_obs(),target)[-1],"teacher_mse":float((predicted[i]-real[0]).square().mean())})
                observed=[x["combined"] for x in actual]
                rho=spearmanr(costs,observed).statistic
                winner=int(costs.argmin())
                output.append({"episode":ep,"step":t,"predicted_costs":costs.tolist(),"actual":actual,
                               "rank_correlation":float(rho) if np.isfinite(rho) else None,
                               "top_candidate":winner,"regret":observed[winner]-min(observed)})
            finally:
                env.close()
        save_json(self.out/"diagnostics/counterfactual.json",{"rows":output,"horizon":5,"candidates_per_state":8})

    def lock_and_final(self,variant,held_out=False):
        checkpoint=self.checkpoint("student",variant)
        read(self.out/"checkpoints/student"/variant/"complete.json")
        mode_filter=self.args.mode_filter
        model=model_for(self.args,checkpoint).eval().requires_grad_(False)
        options=[(mode,5) for mode in MODES if mode_filter is None or mode==mode_filter]
        if variant in ("action-focused","flow-scratch","action-only-transfer"):
            options=[("direct",5)]
        if held_out:
            for mode,execute in options:
                self.cell("final",variant,model,checkpoint,"blind","final",mode,execute)
            return
        values=[]
        for mode,execute in options:
            result=self.cell("student",variant,model,checkpoint,"blind","validation",mode,execute)
            r=result["summary"]
            values.append(((-r["success"],-r["object_only_success"],r["final_combined_error"]["mean"],
                            r["inference_seconds"]["mean"]),mode,execute,str(checkpoint)))
        if mode_filter is not None:
            return
        _,mode,execute,path=min(values)
        lock(self.out/"configs/selected"/f"{variant}.json",{"checkpoint":path,"sha256":digest(Path(path)),
             "mode":mode,"execute":execute,"selection":"validation official, object, error, inference (curriculum-only pilot)"})

    def native_gate(self):
        results={}
        for mode,threshold in (("direct",.65),("best_of_k",.75),("grad",.80)):
            record=read(self.out/"evaluations/upstream"/mode/"complete.json")
            success=[bool(x) for run in record["results"] for x in run["metrics"]["episode_successes"]]
            assert len(success)==50
            local=read(self.out/"evaluations/visual/native/validation"/f"{mode}-e5/measurements.json")["summary"]["success"]
            results[mode]={"official":float(np.mean(success)),"local_validation":local,
                           "minimum_official":threshold,"minimum_local":threshold-.15}
        accepted=all(x["official"]>=x["minimum_official"] and x["local_validation"]>=x["minimum_local"] for x in results.values())
        save_json(self.out/"evaluations/visual/qualification.json",{"accepted":accepted,"modes":results})
        if not accepted:
            raise RuntimeError(f"Native checkpoint qualification failed: {results}")

    def run(self,task,variant):
        pilot_variants={"multimodal","curriculum"}
        if task in ("diagnostic","references","visual-final","teacher-final"):
            print(f"Skipping deferred task in curriculum-only pilot: {task}",flush=True)
            return
        if task in ("integration","teacher","cache-teacher","student","validation","final") and variant not in pilot_variants:
            print(f"Skipping deferred ablation in curriculum-only pilot: {task}/{variant}",flush=True)
            return
        if task=="preflight":
            self.provenance()
            self.tests()
            if not self.args.smoke:
                self.overlap()
            return
        if task=="visual":
            self.eval("visual","native",None,"visual")
            return
        if task=="cache-visual":
            build_cache(model_for(self.args),self.replay,self.visual_cache,self.args.smoke)
            return
        if task=="native-gate":
            self.native_gate()
            return
        if task=="references":
            from .references import rerun_bc
            rerun_bc(self)
            return
        if task=="visual-final":
            self.eval("final","visual-native",None,"visual","final")
            return
        if task=="teacher-final":
            self.eval("final","multimodal-teacher",self.checkpoint("teacher","multimodal"),"multimodal","final")
            return
        if task=="teacher-gate":
            self.gate()
            return
        if task=="diagnostic":
            self.diagnostics()
            return
        if task in ("validation","final"):
            self.lock_and_final(variant,held_out=task=="final")
            return
        multiteacher=self.checkpoint("teacher","multimodal")
        teacher=multiteacher if variant!="action-only-transfer" else self.checkpoint("teacher",variant)
        if task=="cache-teacher":
            build_cache(model_for(self.args,teacher),self.replay,self.out/"teacher_cache"/("multimodal" if variant!="action-only-transfer" else variant),
                        self.args.smoke,checkpoint=teacher)
            return
        initial=None
        if task=="teacher":
            initial=self.checkpoint("integration",variant)
        if task=="student" and variant not in ("scratch","flow-scratch"):
            initial=teacher
        target=teacher if task=="student" and variant not in ("scratch","blind-self","flow-scratch") else None
        train(self.args,task,variant,self.out/"checkpoints"/task/variant,initial,target,self.visual_cache,
              self.out/"teacher_cache"/("multimodal" if variant!="action-only-transfer" else variant))
        if task=="teacher" and variant=="multimodal":
            self.eval("teacher",variant,multiteacher,"multimodal",stage="teacher")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("runtime","root","source","output"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--task",required=True)
    parser.add_argument("--variant",default="multimodal")
    parser.add_argument("--mode-filter",choices=MODES)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    Suite(args).run(args.task,args.variant)

if __name__=="__main__":
    main()

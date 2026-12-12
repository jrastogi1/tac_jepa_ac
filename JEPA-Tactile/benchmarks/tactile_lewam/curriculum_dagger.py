"""Stage-synchronous curriculum DAgger for tactile LeWAM."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel

from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.source import save_json
from benchmarks.tactile_pusht.teacher_cache import digest
from benchmarks.tactile_pusht.train import save_checkpoint

from .data import Replay
from .extended_continuations import eval_on_bank
from .flow_imitation import Expert, RUNTIME, cpu_load
from .model import leakage_check
from .train import STUDENT_MASK, model_for

STEPS = (0, 1800, 3600, 5400, 7200, 9000, 12000)
BANKS = {"expert": "pusht-expert-heldout", "ood": "truly-heldout-eval"}


def original(args):
    return args.preparation or args.root / "pusht-lewam-curriculum"


def teacher_path(args):
    return original(args) / "checkpoints/teacher/multimodal/step-3000.pt"


def initial_path(args):
    if args.integration_start:
        return original(args) / "checkpoints/integration/multimodal/step-2000.pt"
    return teacher_path(args)


def snapshot(args, stage):
    return initial_path(args) if stage == 0 else args.output / "checkpoints" / f"step-{bounds(args)[stage]}.pt"


def bounds(args):
    if args.smoke:
        return tuple(range(len(STEPS)))
    return (*STEPS[:-1],15000) if args.integration_start else STEPS


def collection_dir(args, stage):
    return args.output / "dataset" / ("validation" if stage < 0 else f"stage-{stage + 1}")


def collect(args):
    stage, worker = args.stage, args.worker
    split = "validation" if stage < 0 else "train"
    ids = read(args.root / "replay/validation.json")["episodes"][split]
    original_cache = args.visual_cache or original(args) / "teacher_cache/visual"
    banks = {"visual": {ep: cpu_load(original_cache / f"{ep}.pt")["z"].numpy() for ep in ids}}
    expert = Expert(args.root, SimpleNamespace(replay=SimpleNamespace(ids=ids, banks=banks)), checkpoint=teacher_path(args))
    learner = model_for(SimpleNamespace(root=args.root, runtime=RUNTIME), snapshot(args, max(stage, 0))).eval()
    mask = (1., 1.) if stage < 0 or args.smoke or args.abrupt else STUDENT_MASK[stage]
    folder = collection_dir(args, stage)
    folder.mkdir(parents=True, exist_ok=True)
    total = 4 if args.smoke else (20 if stage < 0 else 50)
    offset = 0 if stage < 0 else 20 + stage * 50
    for i in range(worker, total, args.collection_workers):
        row = expert.windows[offset + i]
        seed = 85000 + (args.seed - 42) * 100000 + (stage + 1) * 100 + i
        path = folder / f"episode-{i:03}.pt"
        if not path.exists():
            start = time.perf_counter()
            if args.smoke:
                with patch.object(learner,"visual",side_effect=AssertionError("blind actor received RGB")):
                    data = expert.collect_episode(learner,row,seed,curriculum=mask,environment_seed=args.seed)
                frames = torch.arange(len(data["rgb"]),device="cuda")
                pixels = data["rgb"][frames.cpu()].cuda()
                sensors = {k:v.cuda() for k,v in data["decision_sensors"].items()}
                with torch.no_grad():
                    visual = expert.model.visual(pixels)
                    latent = expert.model.fuse(sensors,visual)[0]
                torch.testing.assert_close(latent.cpu(),data["teacher"],rtol=5e-4,atol=1e-3)
            else:
                data = expert.collect_episode(learner,row,seed,curriculum=mask,environment_seed=args.seed)
            data["stage"] = stage
            data["collection_seconds"] = time.perf_counter() - start
            save_checkpoint(path, data)
            print(f"{split} stage={stage + 1} worker={worker} episode={i} queries={data['queries']}", flush=True)


def merge(args):
    folder = collection_dir(args, args.stage)
    paths = sorted(folder.glob("episode-*.pt"))
    total = 4 if args.smoke else (20 if args.stage < 0 else 50)
    assert len(paths) == total
    split = "validation" if args.stage < 0 else "train"
    ids = set(read(args.root / "replay/validation.json")["episodes"][split])
    rows = []
    for path in paths:
        data = torch.load(path, weights_only=True, mmap=True)
        assert data["stage"] == args.stage and data["window"]["episode"] in ids
        assert len(data["teacher"]) == len(data["rgb"]) == data["queries"] + 1
        assert len(data["learner_actions"]) == 5 * data["queries"]
        contact = data["contacts"]
        losses = [i for i in range(1, len(contact)) if contact[i-1] and not contact[i]]
        recovered = sum(any(contact[i:j]) for i, j in zip(losses, [*losses[1:],len(contact)]))
        rows.append({"file": path.name, "episode": data["window"]["episode"], "seed": data["seed"],
                     "success": any(data["successes"]), "first_contact": next((i + 1 for i,c in enumerate(contact) if c), None),
                     "contact_losses":len(losses),"contacts_recovered":recovered,
                     **{k: data[k] for k in ("interactions", "queries", "expert_simulator_actions",
                                            "expert_seconds", "learner_seconds", "terminal_cache_seconds", "collection_seconds")}})
    assert len({r["episode"] for r in rows}) == len({r["seed"] for r in rows}) == total
    save_json(folder / "manifest.json", {"stage":args.stage,"split":split,"episodes":rows})
    save_json(folder / "cache-manifest.json", {"teacher":str(teacher_path(args)),"teacher_sha256":digest(teacher_path(args)),"dtype":"float32",
              "observations":"actual learner decision states including the final successor","files":[r["file"] for r in rows]})


class Online:
    def __init__(self, folders, model):
        self.model = model
        self.device = model.action_mean.device
        self.action_mean = model.action_mean.cpu()
        self.action_std = model.action_std.cpu()
        self.episodes = []
        for folder in folders:
            manifest = read(folder / "manifest.json")
            for row in manifest["episodes"]:
                self.episodes.append(torch.load(folder / row["file"], weights_only=True, mmap=True))
        self.examples = [(ep,t) for ep,item in enumerate(self.episodes) for t in range(item["queries"])]

    def batch(self, n, seed, spatial, drop):
        rng = np.random.default_rng(seed)
        picks = rng.integers(len(self.examples), size=n)
        visible = rng.random(n) >= drop
        rows, images, features = [], [], []
        for show, pick in zip(visible, picks):
            ep, t = self.examples[pick]
            item = self.episodes[ep]
            frames = [max(t-1,0),t,t+1]
            target = item["samples"]["actions"][t]
            raw = item["learner_actions"][t*5:t*5+10]
            executed = torch.zeros_like(target)
            executed[:len(raw)] = (raw-self.action_mean)/self.action_std
            rows.append({
                "sensors": {k:v[frames] for k,v in item["decision_sensors"].items()},
                "actions": executed, "expert_actions":target,
                "valid_state":torch.tensor([len(raw)>=5]),
                "teacher":item["teacher"][frames],
                **{k:item["samples"][k][t] for k in ("goal","horizon","history_pad","valid_actions")},
            })
            if show:
                if spatial:
                    images.append(item["rgb"][frames[:2]])
                else:
                    features.append(item["visual"][frames[:2]])
        def assemble(key):
            return torch.stack([x[key] for x in rows]).to(self.device)
        batch = {k:assemble(k) for k in rows[0] if k != "sensors"}
        batch["sensors"] = {k:torch.stack([x["sensors"][k] for x in rows]).to(self.device) for k in rows[0]["sensors"]}
        batch["visible"] = torch.as_tensor(visible, device=self.device)
        batch["visual"] = None
        if visible.any():
            z = torch.zeros(n,2,192,device=self.device)
            value = (self.model.visual(torch.cat(images).pin_memory().to(self.device,non_blocking=True),spatial)
                     if spatial else torch.cat(features).to(self.device))
            z[batch["visible"]] = value.reshape(-1,2,192)
            batch["visual"] = z.flatten(0,1)
        return batch


def mix(offline, online):
    offline["expert_actions"] = offline["actions"]
    n = len(offline["actions"])
    def visual(batch):
        if batch["visual"] is None:
            return batch["actions"].new_zeros(n*2,192)
        return batch["visual"]
    keys = ("actions","expert_actions","valid_actions","valid_state","history_pad","goal","horizon","teacher","visible")
    result = {k:torch.cat((offline[k],online[k])) for k in keys}
    result["visual"] = torch.cat((visual(offline),visual(online))) if result["visible"].any() else None
    result["sensors"] = {k:torch.cat((v,online["sensors"][k])) for k,v in offline["sensors"].items()}
    return result


def train(args):
    stage = args.stage
    rank, world = int(os.environ.get("LOCAL_RANK",0)), int(os.environ.get("WORLD_SIZE",1))
    torch.cuda.set_device(rank)
    if world > 1:
        torch.distributed.init_process_group("nccl")
    torch.manual_seed(args.seed)
    ckpt = args.output / "checkpoints"
    ckpt.mkdir(parents=True,exist_ok=True)
    latest = ckpt / "latest.pt"
    resume = None if args.benchmark else latest if latest.exists() else args.resume_from
    model = model_for(SimpleNamespace(root=args.root,runtime=RUNTIME),None if resume else initial_path(args))
    opt = torch.optim.AdamW([{"params":list(model.sensory.parameters()),"lr":1e-4},
                            {"params":[p for p in model.native.parameters() if p.requires_grad],"lr":1e-5}],
                            weight_decay=1e-4,fused=True)
    scheduler = torch.optim.lr_scheduler.ConstantLR(opt,factor=1.)
    stop = args.stop_step or bounds(args)[stage+1]
    begin = 1
    optimization_seconds = 0.
    if resume is not None:
        state = cpu_load(resume)
        if args.resume_from and resume == args.resume_from:
            if not STEPS[-1] <= state["step"] < stop or state["stage"] != len(STUDENT_MASK)-1:
                raise ValueError("Continuation requires a fully blind checkpoint below the target step")
        if state["step"] >= stop:
            if rank == 0 and not (ckpt / f"step-{stop}.pt").exists() and state["step"] == stop:
                save_checkpoint(ckpt / f"step-{stop}.pt",state)
            if world > 1:
                torch.distributed.destroy_process_group()
            return
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.random.set_rng_state(state["rng_cpu"])
        torch.cuda.set_rng_state(state["rng_cuda"])
        begin = state["step"]+1
        optimization_seconds = state["optimization_seconds"]
    if rank == 0 and args.smoke:
        save_json(args.output/"leakage.json",leakage_check(model,"cuda"))
    def replay(split):
        data = Replay(args.root/"replay",model,split,args.smoke)
        for key,folder in (("visual","visual"),("teacher","multimodal")):
            data.set_cache(key, (args.visual_cache if key == "visual" else None) or original(args)/"teacher_cache"/folder)
        return data
    offline = replay("train")
    rgb_store = args.rgb_store or original(args)/"rgb-store"
    if not args.abrupt and stage < 5 and (rgb_store/"manifest.json").exists():
        offline.enable_rgb_store(rgb_store)
    online = Online([collection_dir(args,i) for i in range(stage+1)],model)
    if rank == 0 and not args.benchmark:
        validation = replay("validation")
        online_val = Online([collection_dir(args,-1)],model)
    if args.smoke:
        probe = offline.batch(4,991,drop=1.)
        with torch.no_grad(),torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            model.eval()
            torch.manual_seed(1729)
            original_loss = model(probe)[0]
            probe["expert_actions"] = probe["actions"]
            torch.manual_seed(1729)
            split_loss = model(probe)[0]
        torch.testing.assert_close(original_loss,split_loss,atol=0,rtol=0)
    wrapped = DistributedDataParallel(model,device_ids=[rank],find_unused_parameters=True) if world > 1 else model
    amp = torch.cuda.is_bf16_supported()
    half = (8 if args.smoke else 64)//world//2
    spatial,drop = (1.,1.) if args.smoke or args.abrupt else STUDENT_MASK[stage]
    if args.benchmark:
        begin,stop = 1,12
        spatial,drop = STUDENT_MASK[2]
    model.train()
    train_started = time.perf_counter()
    elapsed = 0.
    for step in range(begin,stop+1):
        torch.manual_seed(args.seed+step*13+rank*100000)
        seed = args.seed+step+rank*100000
        tick = time.perf_counter()
        batch = mix(offline.batch(half,seed,spatial,drop),online.batch(half,seed+30000,spatial,drop))
        if stage < 5 and step < stop:
            offline.prefetch(half,seed+1,spatial,drop)
        load = time.perf_counter()-tick
        batch.update(distributed=world>1,regularizer_seed=44000+args.seed-42+step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
            loss,terms,_ = wrapped(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite step {step}: {terms}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.)
        if not torch.isfinite(grad):
            raise FloatingPointError(f"nonfinite gradient at step {step}")
        opt.step()
        scheduler.step()
        if args.benchmark:
            if step == 4:
                torch.cuda.synchronize()
                train_started = time.perf_counter()
            continue
        if step == stop or step == 10000 or step % 100 == 0 or step == begin:
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-train_started
            if rank == 0:
                model.eval()
                with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
                    probes = {"offline_validation":validation.batch(8 if args.smoke else 64,216,drop=1.),
                              "learner_validation":online_val.batch(8 if args.smoke else 64,216,0.,1.),
                              "offline_training":offline.batch(half,991,drop=1.),
                              "online_training":online.batch(half,991,0.,1.)}
                    record = {}
                    for name, probe in probes.items():
                        torch.manual_seed(1729)
                        val,parts,hist = model.losses(probe,None,probe["teacher"],probe["visible"],"student","curriculum",mask=0.)
                        record.update({f"{name}_{k}":float(v) for k,v in {"total":val,**parts}.items()})
                        if name == "offline_validation":
                            matrix = hist.flatten(0,1).float()
                            spectrum = torch.linalg.svdvals(matrix-matrix.mean(0)).square()
                            prob = spectrum/spectrum.sum().clamp_min(1e-12)
                            record["effective_rank"] = float(torch.exp(-(prob*prob.clamp_min(1e-12).log()).sum()))
                            record["latent_variance"] = float(matrix.var(0,unbiased=False).mean())
                model.train()
                state = {"model":model.state_dict(),"optimizer":opt.state_dict(),"scheduler":scheduler.state_dict(),
                         "rng_cpu":torch.random.get_rng_state(),"rng_cuda":torch.cuda.get_rng_state(),"step":step,
                         "stage":stage,"optimization_seconds":optimization_seconds+elapsed,
                         "manifests":[str(collection_dir(args,i)/"manifest.json") for i in range(stage+1)]}
                save_json(args.output/"metrics"/f"{step:05}.json",
                          {"step":step,"stage":stage,"total":float(loss),**{k:float(v) for k,v in terms.items()},
                           **record,"grad_norm":float(grad),"load_seconds":load,"training_gpus":world,
                           "steps_per_second":(step-begin+1)/max(elapsed,.001)})
                save_checkpoint(latest,state)
                if step == stop or step == 10000:
                    if not (ckpt/f"step-{step}.pt").exists():
                        (ckpt/f"step-{step}.pt").hardlink_to(latest)
                print(f"stage={stage+1} step={step} loss={float(loss):.4f}",flush=True)
            if world > 1:
                torch.distributed.barrier()
            train_started = time.perf_counter()
    if args.benchmark:
        torch.cuda.synchronize()
        seconds = time.perf_counter()-train_started
        if rank == 0:
            save_json(args.output/"profiling"/f"ddp-{world}.json",{"gpus":world,"steps_per_second":8/seconds})
    if world > 1:
        torch.distributed.destroy_process_group()


def evaluate(args):
    checkpoint = (args.output / "checkpoints" / f"step-{args.eval_step}.pt"
                  if args.eval_step else snapshot(args,6))
    model = model_for(SimpleNamespace(root=args.root,runtime=RUNTIME),checkpoint).eval()
    bank = args.root/BANKS[args.bank]
    started = time.perf_counter()
    trajectories = "heldout_100.h5" if args.bank == "ood" else "trajectories.h5"
    eval_on_bank(model,bank/"bank.json",bank/trajectories,args.output/"evaluations"/args.bank,
                 modes=(args.mode,),execute=5,smoke=args.smoke)
    save_json(args.output/"profiling"/f"eval-{args.bank}-{args.mode}.json",{"gpu_seconds":time.perf_counter()-started})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task",choices=("collect","merge","train","evaluate","config"))
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--stage",type=int,default=0)
    p.add_argument("--worker",type=int,default=0)
    p.add_argument("--benchmark",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--bank",choices=BANKS)
    p.add_argument("--mode",choices=("direct","best_of_k","grad"))
    p.add_argument("--resume-from",type=Path)
    p.add_argument("--stop-step",type=int)
    p.add_argument("--eval-step",type=int)
    p.add_argument("--integration-start",action="store_true")
    p.add_argument("--abrupt", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preparation", type=Path)
    p.add_argument("--visual-cache", type=Path)
    p.add_argument("--rgb-store", type=Path)
    p.add_argument("--collection-workers", type=int, default=4)
    args = p.parse_args()
    if args.resume_from is not None or args.stop_step is not None:
        if (args.task != "train" or args.stage != len(STUDENT_MASK)-1 or args.smoke or args.benchmark
                or args.resume_from is None or args.stop_step is None or args.stop_step <= STEPS[-1]):
            p.error("A continuation requires the final blind stage, --resume-from, and --stop-step above 12000")
    if args.task == "config":
        source = read(original(args)/"checkpoints/student/curriculum/resolved.json")
        assert Path(source["initial"]).resolve() == teacher_path(args).resolve()
        assert source["teacher_sha256"] == digest(teacher_path(args))
        save_json(args.output/"configs/resolved.json",{"original":source,"stage_boundaries":bounds(args),
                  "initial":str(initial_path(args)),"initial_sha256":digest(initial_path(args)),
                  "teacher":str(teacher_path(args)),
                  "masks":STUDENT_MASK,"episodes_per_stage":50,"offline_fraction":.5,"collection_gpus":4,
                  "experts":"Qualified privileged visual LeWAM best-of-K with two native five-action replans"})
    else:
        globals()[args.task](args)


if __name__ == "__main__":
    main()

"""Resumable LeWAM adaptation and masked world-action distillation."""

import time
import os
from pathlib import Path

import numpy as np
import torch
from lewam.models.lewam import build_model

from benchmarks.tactile_pusht.followup import read
from benchmarks.tactile_pusht.generalization import lock
from benchmarks.tactile_pusht.source import save_json
from benchmarks.tactile_pusht.teacher_cache import digest
from benchmarks.tactile_pusht.train import save_checkpoint

from .data import Replay
from .model import WorldAction, leakage_check, load_native

BOUNDARIES=(1800,3600,5400,7200,9000,10000,11000,12000)
STUDENT_MASK=((0.,0.),(.25,.10),(.50,.25),(.75,.50),(.90,.75),(1.,1.))
STEPS={"integration":2000,"teacher":3000,"student":12000}
BLIND={"abrupt","scratch","blind-self","flow-scratch"}


def settings(step,variant,smoke=False):
    if variant in BLIND:
        return 1.,1.
    if smoke:
        return (.5,.25) if step==1 else (1.,1.)
    return STUDENT_MASK[min((step-1)//1800,5)]


def model_for(args,checkpoint=None,random=False):
    native,cfg=load_native(args.runtime)
    stats=read(args.root/"replay/validation.json")["normalization"]
    if random:
        pretrained_encoder=native.encoder
        native=build_model(cfg)
        native.encoder=pretrained_encoder
    model=WorldAction(native,cfg,stats).cuda()
    if checkpoint:
        state=torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True)
        model.load_state_dict(state["model"],strict=True)
    return model


def verify_gradients(model,losses):
    groups={
        "sensory_from_dynamics":(losses["dynamics"],tuple(model.sensory.parameters())),
        "sensory_from_flow":(losses["flow"],tuple(model.sensory.parameters())),
        "sensory_from_alignment":(losses["alignment"],tuple(model.sensory.parameters())),
        "dynamics_output":(losses["dynamics"],tuple(model.native.state_out.parameters())),
        "action_output":(losses["flow"],tuple(model.native.action_out.parameters())),
    }
    norms={}
    for name,(loss,params) in groups.items():
        grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        norm=float(sum(x.detach().float().square().sum() for x in grads if x is not None).sqrt())
        assert np.isfinite(norm) and norm>0, name
        norms[name]=norm
    return norms


@torch.no_grad()
def check_cache(model,teacher,replay,batch,folder,variant):
    if (folder/"cache-equivalence.json").exists():
        return
    images=np.concatenate([replay.get_pixels(ep)[steps] for ep,steps in batch["records"]])
    inputs={k:v.flatten(0,1) for k,v in batch["sensors"].items()}
    started=time.perf_counter()
    vision=teacher.visual(torch.as_tensor(images,device="cuda"))
    target=teacher.fuse(inputs,vision)[0].reshape(-1,3,192)
    torch.cuda.synchronize()
    online=time.perf_counter()-started
    # A live minibatch and the cache's episode chunks select different
    # cuDNN convolution kernels. Bound absolute drift in addition to loss.
    torch.testing.assert_close(target,batch["teacher"],rtol=5e-4,atol=1e-3)
    model.eval()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(12)
        a=model.losses(batch,None,batch["teacher"],None,"student",variant,mask=0)[0]
        torch.manual_seed(12)
        b=model.losses(batch,None,target,None,"student",variant,mask=0)[0]
    torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-4)
    before=time.perf_counter()
    for _ in range(8):
        trial=replay.batch(len(target),42,drop=1.,teacher=True)
        assert trial["visual"] is None
    torch.cuda.synchronize()
    save_json(folder/"cache-equivalence.json",{"max_latent_difference":float((target-batch["teacher"]).abs().max()),
                 "loss_difference":float((a-b).abs()),"online_teacher_encoding_seconds":online,
                 "tolerance":{"latent_atol":.001,"latent_rtol":.0005,"loss_atol":.0001,"loss_rtol":.0001},
                 "cached_blind_batch_assembly_seconds":(time.perf_counter()-before)/8,
                 "scope":"Full cached batch assembly versus online teacher forward, with pixels already read"})


@torch.no_grad()
def profile(model,data,folder,variant):
    model.eval()
    batch=data.batch(16,416,drop=1.,teacher=True)
    times={}
    for enabled in (False,torch.cuda.is_bf16_supported()):
        if enabled and not torch.cuda.is_bf16_supported():
            continue
        key="bf16" if enabled else "fp32"
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=enabled):
            model.losses(batch,None,batch["teacher"],None,"student",variant,mask=0)
            torch.cuda.synchronize()
            start=time.perf_counter()
            for _ in range(4):
                model.losses(batch,None,batch["teacher"],None,"student",variant,mask=0)
            torch.cuda.synchronize()
            times[key]=(time.perf_counter()-start)/4
    save_json(folder/"profile.json",{"blind_loss_forward_seconds":times,"batch":16,
                  "bf16_speedup":times["fp32"]/times["bf16"] if "bf16" in times else None,
                  "compilation":"eager; no compilation benefit established"})
    model.train()


def train(args,stage,variant,output,initial,teacher_path,visual_cache,teacher_cache):
    output.mkdir(parents=True,exist_ok=True)
    steps=(3 if stage=="student" else 2) if args.smoke else STEPS[stage]
    boundaries=(1,steps) if args.smoke else BOUNDARIES if stage=="student" else (steps,)
    batch_size=4 if args.smoke else 64
    seed = getattr(args, "seed", 42)
    torch.manual_seed(seed)
    model=model_for(args,initial,random=variant in ("scratch","flow-scratch"))
    metadata={"stage":stage,"variant":variant,"updates":steps,"batch":batch_size,"seed":seed,
              "initial":str(initial) if initial else None,"teacher":str(teacher_path) if teacher_path else None,
              "teacher_sha256":digest(teacher_path) if teacher_path else None,"replay_sha256":digest(args.root/"replay/validation.json"),
              "amp":"BF16 when supported","vision_crop":"deterministic center","mask_rate":.12,
              "learning_rates":{"new":1e-4,"inherited":1e-5},"dynamics":0 if variant in (
                  "action-focused","flow-scratch","action-only-transfer") else 1,
              "flow":1,"sigreg":.04,"alignment":.5,"action_normalization":{"mean":model.cfg["action_mean"],"std":model.cfg["action_std"]}}
    lock(output/"resolved.json",metadata)
    final=output/f"step-{steps}.pt"
    if (output/"complete.json").exists():
        assert final.exists()
        return
    model.train()
    if stage=="integration":
        model.native.eval().requires_grad_(False)
    groups=[{"params":list(model.sensory.parameters()),"lr":1e-4}]
    if stage!="integration":
        groups.append({"params":[p for p in model.native.parameters() if p.requires_grad],"lr":1e-5})
    optim=torch.optim.AdamW(groups,weight_decay=1e-4,fused=True)
    scheduler=torch.optim.lr_scheduler.ConstantLR(optim,factor=1.)
    train_replay,validation=(Replay(args.root/"replay",model,s,args.smoke) for s in ("train","validation"))
    for data in (train_replay,validation):
        data.set_cache("visual",visual_cache)
        if teacher_path:
            data.set_cache("teacher",teacher_cache)
    latest=output/"latest.pt"
    begin,prior_wall=1,0.
    if latest.exists():
        checkpoint=torch.load(latest,map_location="cpu",weights_only=True)
        model.load_state_dict(checkpoint["model"],strict=True)
        optim.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        torch.random.set_rng_state(checkpoint["rng_cpu"])
        torch.cuda.set_rng_state(checkpoint["rng_cuda"])
        begin,prior_wall=checkpoint["step"]+1,checkpoint["wall_seconds"]
    rgb_store=os.environ.get("LEWAM_RGB_STORE")
    shared_store = getattr(args, "shared_rgb_store", None)
    if shared_store is not None and begin <= 9000 and (shared_store / "manifest.json").exists():
        train_replay.enable_rgb_store(shared_store)
        train_replay.prefetch(batch_size, seed + begin, *settings(begin, variant, args.smoke))
    if rgb_store and stage=="student" and variant=="curriculum" and begin<=9000:
        from .rgb_verify import benchmark
        benchmark(model,train_replay,optim,Path(rgb_store),output,begin,batch_size)
        if not hasattr(train_replay,"rgb_store"):
            train_replay.enable_rgb_store(Path(rgb_store))
        train_replay.prefetch(batch_size,seed+begin,*settings(begin,variant,args.smoke))
    if os.environ.get("LEWAM_VERIFY_ONLY"):
        if not latest.exists() or not (output/"rgb-profile.json").exists():
            raise RuntimeError("The RGB verification requires a resumable masked curriculum checkpoint")
        return
    if rgb_store and stage=="student" and variant=="curriculum" and not (output/"rgb-handoff.json").exists():
        save_json(output/"rgb-handoff.json",{"step":begin-1,"prior_wall_seconds":prior_wall})
    if teacher_path and not (output/"cache-equivalence.json").exists():
        teacher=model_for(args,teacher_path).eval().requires_grad_(False)
        probe=train_replay.batch(4,991,drop=1.,teacher=True)
        check_cache(model,teacher,train_replay,probe,output,variant)
        del teacher
        if variant=="curriculum":
            profile(model,train_replay,output,variant)
        model.train()
    amp=torch.cuda.is_bf16_supported()
    total_start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for step in range(begin,steps+1):
        torch.manual_seed(seed+step*13)
        spatial,drop=settings(step,variant,args.smoke) if stage=="student" else (0.,0.)
        tick=time.perf_counter()
        batch=train_replay.batch(batch_size,seed+step,spatial,drop,stage,teacher_path is not None)
        load_seconds=time.perf_counter()-tick
        if stage=="student" and step<steps:
            train_replay.prefetch(batch_size,seed+step+1,*settings(step+1,variant,args.smoke))
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
            loss,terms,states=model.losses(batch,batch["visual"],batch.get("teacher"),batch["visible"],stage,variant)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at {stage}/{variant} {step}")
        if stage=="student" and teacher_path and step==1 and variant=="curriculum":
            save_json(output/"gradient-test.json",verify_gradients(model,terms))
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad),1.)
        optim.step()
        scheduler.step()
        if step==1 or step in boundaries or step%100==0:
            torch.cuda.synchronize()
            wall=prior_wall+time.perf_counter()-total_start
            model.eval()
            with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16,enabled=amp):
                torch.manual_seed(1729)
                val=validation.batch(4 if args.smoke else 64,216,0.,1. if stage=="student" else 0.,
                                     stage,teacher_path is not None)
                vloss,vterms,vstate=model.losses(val,val["visual"],val.get("teacher"),val["visible"],stage,variant,mask=0.)
                matrix=vstate.flatten(0,1).float()
                spectrum=torch.linalg.svdvals(matrix-matrix.mean(0)).square()
                prob=spectrum/spectrum.sum().clamp_min(1e-12)
                rank=torch.exp(-(prob*prob.clamp_min(1e-12).log()).sum())
            model.train()
            if stage=="integration":
                model.native.eval()
            loss_metrics={k:float(v.detach()) for k,v in terms.items()}
            record={"step":step,"total":float(loss.detach()),**loss_metrics,
                    "validation_total":float(vloss),**{f"validation_{k}":float(v) for k,v in vterms.items()},
                    "validation_latent_variance":float(matrix.var(0,unbiased=False).mean()),"effective_rank":float(rank),
                    "gradient_norm":float(grad),"spatial_mask":spatial,"vision_dropout_probability":drop,
                    "realized_vision_dropout":1.-float(batch["visible"].float().mean()),
                    "data_loading_seconds":load_seconds,"rgb_forward_and_io_seconds":batch["rgb_access_seconds"],
                    "wall_seconds":wall,"allocated_gpu_hours":wall/3600,"samples_per_second":step*batch_size/max(wall,.001),
                    "peak_gpu_bytes":torch.cuda.max_memory_allocated()}
            save_json(output/"metrics"/f"{step:05}.json",record)
            state={"model":model.state_dict(),"step":step,"wall_seconds":wall,"optimizer":optim.state_dict(),
                   "scheduler":scheduler.state_dict(),"rng_cpu":torch.random.get_rng_state(),"rng_cuda":torch.cuda.get_rng_state()}
            save_checkpoint(latest,state)
            if step in boundaries or step == steps:
                save_checkpoint(output/f"step-{step}.pt",{"model":state["model"],"step":step})
            print(f"{stage}/{variant} step={step}/{steps} loss={record['total']:.4f}",flush=True)
    assert not teacher_path or digest(teacher_path)==metadata["teacher_sha256"]
    save_json(output/"complete.json",{"steps":steps,"final":str(final),"checkpoint_sha256":digest(final)})
    if rgb_store and stage=="student" and variant=="curriculum":
        from .rgb_report import main as report_rgb
        report_rgb(args.output)

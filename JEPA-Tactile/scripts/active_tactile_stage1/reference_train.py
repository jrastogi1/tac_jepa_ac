"""Train T0-R or T2 with 16 persistent episode lanes and resumable masks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from data import load as episode
from reference_eval import predictiveness, score
from reference_model import ReferenceTeacher, combined, ema_coefficient, masks, reduce_losses
from stage1_paths import atomic, read, sha, MODALITIES
from train import batches, write_pt

LANES, CHUNK, SEED = 16, 64, 78212


def accumulate_lanes(net, batch, reference, hidden, visual, tactile, step):
    """Reduce over all valid examples while retaining one eight-lane graph at a time."""
    valid = batch["valid"]
    temporal = valid & ~batch["reset"]
    cells = visual.flatten(-3)
    missing_touch = tactile.any(-1)
    counts = {k:valid.sum().clamp_min(1) for k in ("geometric","position","angular","linear")}
    counts.update(accum=temporal.sum().clamp_min(1),increment=temporal.sum().clamp_min(1),
                  jepa_state=(temporal & (cells.any(-1)|missing_touch)).sum().clamp_min(1),
                  jepa_visual_mask=(temporal[...,None] & cells).sum().clamp_min(1),
                  jepa_visual_visible=(temporal[...,None] & ~cells).sum().clamp_min(1),
                  jepa_touch=(temporal & missing_touch).sum().clamp_min(1))
    losses, states = {}, []
    for start in range(0, len(valid), 8):
        lanes = slice(start,start+8)
        totals, state = net({k:x[lanes] for k,x in batch.items()},
                            {k:x[lanes] for k,x in reference.items()},
                            {k:x[lanes] for k,x in hidden.items()},visual[lanes],tactile[lanes])
        partial = {k:part[0,0]/counts[k] for k,part in totals.items()}
        combined(partial,step).backward()
        states.append(state)
        for key,value in partial.items():
            losses[key] = losses.get(key,0) + value.detach()
    return losses,{k:torch.cat([state[k] for state in states]) for k in hidden}


def gradient_check(net, batch, ref, hidden, device):
    """Measure on one lane outside DataParallel so no replica hooks are involved."""
    b = {k:v[:1,:8] for k,v in batch.items()}
    r = {k:v[:1] for k,v in ref.items()}
    h = {k:v[:1] for k,v in hidden.items()}
    vm, tm = masks(b["valid"].cpu().numpy(), b["reset"].cpu().numpy(), np.random.default_rng(541), "exteroceptive_dropout")
    v = torch.as_tensor(vm,device=device)
    t = torch.as_tensor(tm,device=device)
    totals, _ = net(b, r, h, v, t)
    losses = reduce_losses(totals)
    objectives = {"physical":combined(losses,0)}
    objectives.update({k:x for k,x in losses.items() if k.startswith("jepa") and totals[k][0,1].item()})
    params = list(net.online.parameters())
    norms = {}
    for name, value in objectives.items():
        grads = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
        norms[name] = math.sqrt(sum(float(g.float().square().sum()) for g in grads if g is not None))
    if not all(math.isfinite(v) and v>0 for v in norms.values()):
        raise RuntimeError(f"Encoder gradient check failed: {norms}")
    return norms


def mask_preview(output, batch, vm, tm):
    from PIL import Image
    row = np.argwhere(vm.any(axis=(-1,-2,-3)) | tm.any(axis=-1))
    if not len(row): return
    lane,t = row[0]
    rgb = batch["rgb"][lane,t].cpu().numpy()
    pixels = vm[lane,t].repeat(32,axis=-2).repeat(32,axis=-1)
    frame = rgb.copy()
    frame[pixels]=[130,130,130]
    Image.fromarray(np.concatenate((np.concatenate(tuple(rgb),1),np.concatenate(tuple(frame),1)),0)).save(output/"mask-preview.png")
    atomic(output/"mask-preview.json",dict(visual_grid=vm[lane,t].tolist(),tactile_links=tm[lane,t].tolist(),
                                           lane=int(lane),decision=int(t)))


def train(args):
    torch.set_num_threads(2)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = "cpu" if args.gpus==0 else "cuda"
    if args.gpus and torch.cuda.device_count()!=args.gpus:
        raise RuntimeError(f"Expected {args.gpus} allocated GPUs, found {torch.cuda.device_count()}")
    single_gpu_t2 = args.variant=="T2" and args.gpus==1
    sampling = np.random.default_rng(SEED)
    masking = np.random.default_rng(SEED+719)
    records = read(args.dataset/"train-split.json")
    validation = read(args.dataset/"validation-split.json")
    if args.phase=="smoke":
        records=records[:16]
        validation=records[:4]
    info = read(args.dataset/"stats.json")
    net = ReferenceTeacher(info, args.variant=="T2").to(device)
    init_fingerprint=hashlib.sha256()
    for name, p in net.named_parameters():
        if name.startswith(("online.","heads.")):
            init_fingerprint.update(p.detach().cpu().numpy().tobytes())
    if args.gpus:
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("The fast trainer requires CUDA BF16 support")
        net.optimize()
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=3e-4,weight_decay=1e-4,fused=bool(args.gpus))
    worker = torch.nn.DataParallel(net,device_ids=list(range(args.gpus))) if args.gpus>1 else net
    args.output.mkdir(parents=True,exist_ok=True)
    config=dict(variant=args.variant,phase=args.phase,updates=args.updates,seed=SEED,lanes=LANES,chunk=CHUNK,
        dataset_manifest=sha(args.dataset/"complete.json"),stats_hash=sha(args.dataset/"stats.json"),
        train_hash=sha(args.dataset/"train-split.json"),initialization=init_fingerprint.hexdigest(),
        learning_rate=dict(peak=.0003,final=.00003,warmup=500,decay="cosine"),optimizer="AdamW",
        weight_decay=.0001,gradient_clip=1.,ema=dict(start=.996,end=.9995,shape="cosine"),
        jepa_weight=dict(warmup=1000,final=1.))
    meta=args.output/"manifest.json"
    if meta.exists() and read(meta)!=config:
        raise RuntimeError("Training configuration differs from checkpoint")
    if (args.output/"complete.json").exists(): return
    if not args.trial_updates: atomic(meta,config)
    names=sampling.choice(len(records),LANES).tolist()
    offsets=[0]*LANES
    hidden={k:torch.zeros(LANES,1,256,device=device) for k in (("clean","masked","target") if net.predictive else ("clean",))}
    start,best,best_step=0,None,None
    latest=args.output/"latest.pt"
    if latest.exists():
        checkpoint=torch.load(latest,map_location="cpu",weights_only=True)
        if checkpoint["config"]!=config:
            raise RuntimeError("Checkpoint configuration mismatch")
        net.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        names,offsets=checkpoint["streams"],checkpoint["offsets"]
        hidden={k:v.to(device) for k,v in checkpoint["hidden"].items()}
        start,best,best_step=checkpoint["update"],checkpoint["best"],checkpoint["best_step"]
        sampling.bit_generator.state=checkpoint["sampling"]
        masking.bit_generator.state=checkpoint["masking"]
        random.setstate(checkpoint["python_rng"])
        state=checkpoint["numpy_rng"]
        np.random.set_state((state[0],np.asarray(state[1],dtype=np.uint32),*state[2:]))
        torch.set_rng_state(checkpoint["torch_rng"])
        if args.gpus and len(checkpoint["cuda_rng"])==args.gpus:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        elif args.gpus==1 and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"][0],device=0)
        if start==args.updates and not (args.output/"final.pt").exists():
            write_pt(args.output/"final.pt",checkpoint)
        del checkpoint
    log=args.output/"training.jsonl"
    if args.trial_updates and not start:
        raise RuntimeError("Trial requires a saved checkpoint")
    if log.exists() and not args.trial_updates:
        pending=log.with_suffix(".pending")
        pending.write_text("".join(l+"\n" for l in log.read_text().splitlines() if json.loads(l)["update"]<=start))
        pending.replace(log)
    wall=time.monotonic()
    io_seconds=0.
    def load(index):
        return episode(records[index]["path"])
    with ThreadPoolExecutor(max_workers=2) as pool:
        streams=list(pool.map(load,names))
        queued={}
        finish = min(start+args.trial_updates,args.updates) if args.trial_updates else args.updates
        for step in range(start+1,finish+1):
            net.train()
            if net.predictive: net.target.eval()
            io_start=time.monotonic()
            for lane in range(LANES):
                if offsets[lane]>=len(streams[lane]["valid"]):
                    if lane in queued:
                        names[lane],future=queued.pop(lane)
                        streams[lane]=future.result()
                    else:
                        names[lane]=int(sampling.integers(len(records)))
                        streams[lane]=load(names[lane])
                    offsets[lane]=0
                    for state in hidden.values(): state[lane].zero_()
            b=batches(streams,offsets,CHUNK,device)
            ref={k:v for k,v in batches(streams,[0]*LANES,1,device).items() if k in MODALITIES}
            size=b["valid"].shape[1]
            if net.predictive:
                valid=np.zeros((LANES,size),bool)
                reset=np.zeros_like(valid)
                for lane,(stream,offset) in enumerate(zip(streams,offsets)):
                    for k,dest in (("valid",valid),("reset",reset)):
                        data=stream[k][offset:offset+size]
                        dest[lane,:len(data)]=data
                vm,tm=masks(valid,reset,masking)
                if not args.trial_updates and (args.phase=="smoke" or step in (1,25,100)) and not (args.output/"mask-preview.png").exists():
                    mask_preview(args.output,b,vm,tm)
                visual_mask=torch.as_tensor(vm,device=device)
                touch_mask=torch.as_tensor(tm,device=device)
            else:
                visual_mask=touch_mask=None
            offsets=[value+size for value in offsets]
            dataset_state=sampling.bit_generator.state
            if step<args.updates:
                for lane in range(LANES):
                    if offsets[lane]>=len(streams[lane]["valid"]):
                        index=int(sampling.integers(len(records)))
                        queued[lane]=(index,pool.submit(load,index))
            io_seconds+=time.monotonic()-io_start
            diag=gradient_check(net,b,ref,hidden,device) if step in (1,100,1000) or step%5000==0 else None
            opt.zero_grad(set_to_none=True)
            if single_gpu_t2:
                losses,hidden=accumulate_lanes(net,b,ref,hidden,visual_mask,touch_mask,step)
                loss=combined(losses,step)
            else:
                totals,hidden=worker(b,ref,hidden,visual_mask,touch_mask)
                losses=reduce_losses(totals)
                loss=combined(losses,step)
                loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            lr=(3e-5+2.7e-4*(1+math.cos(math.pi*max(0,step-500)/max(args.updates-500,1)))/2)*min(1.,step/500)
            opt.param_groups[0]["lr"]=lr
            opt.step()
            tau=ema_coefficient(step,args.updates)
            if net.predictive: net.update_target(tau)
            if args.trial_updates: continue
            if step%25==0 or diag is not None or step==args.updates:
                objective,grad,*values=torch.stack([loss.detach(),norm,*[v.detach() for v in losses.values()]]).tolist()
                row=dict(update=step,job=os.environ.get("SLURM_JOB_ID"),gpus=args.gpus,loss=objective,
                         losses=dict(zip(losses,values)),grad=grad,gradient_contributions=diag,
                         lr=lr,ema=tau if net.predictive else None,jepa_weight=min(1.,step/1000),
                         seconds=time.monotonic()-wall,loader_seconds=io_seconds,
                         accumulation_microbatches=2 if single_gpu_t2 else 1,
                         peak_gpu_bytes=[torch.cuda.max_memory_allocated(i) for i in range(args.gpus)])
                with log.open("a") as f: f.write(json.dumps(row,allow_nan=False)+"\n")
                print(json.dumps(row,allow_nan=False),flush=True)
            validate=step==1 or step==args.updates or step%1000==0
            if validate:
                fast=net.online.fast
                net.online.fast=False
                result=score(net,validation,device)
                net.online.fast=fast
                value=result["groups"]["all"]["accum"]["mean"]
                improved=best is None or value<best
                if improved: best,best_step=value,step
                atomic(args.output/f"validation-{step:05}.json",result)
            else:
                improved=False
            if improved or step%100==0 or step==args.updates or (args.phase=="smoke" and step==args.updates//2):
                numpy_state=np.random.get_state()
                state=dict(model=net.state_dict(),stats=info,optimizer=opt.state_dict(),config=config,
                           update=step,streams=names,offsets=offsets,hidden=hidden,reference="initial frame of each stream",
                           sampling=dataset_state,masking=masking.bit_generator.state,active_mask="chunk-local",
                           python_rng=random.getstate(),numpy_rng=(numpy_state[0],numpy_state[1].tolist(),*numpy_state[2:]),
                           torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if args.gpus else [],
                           best=best,best_step=best_step, schedules=dict(lr=lr,ema=tau,jepa=min(1.,step/1000)))
                if improved: write_pt(args.output/"best.pt",state)
                if step%100==0 or step==args.updates or (args.phase=="smoke" and step==args.updates//2): write_pt(latest,state)
                if step==args.updates:
                    write_pt(args.output/"final.pt",state)
    if args.trial_updates:
        print(json.dumps(dict(start=start,finish=finish,gpus=args.gpus,seconds=time.monotonic()-wall,
                              peak_gpu_bytes=[torch.cuda.max_memory_allocated(i) for i in range(args.gpus)])),flush=True)
        return
    if args.phase=="smoke":
        initial=read(args.output/"validation-00001.json")["groups"]["all"]["accum"]["mean"]
        if best>=initial*.9: raise RuntimeError(f"Small-data fit failed to improve by 10%: {initial:.3f} to {best:.3f}")
    if net.predictive and args.phase=="pilot":
        atomic(args.output/"collapse.json",predictiveness(net.eval(),validation,device))
    atomic(args.output/"complete.json",dict(updates=args.updates,best_deg=best,best_step=best_step,
        gpus=args.gpus,checkpoint=str(args.output/"best.pt"),final=str(args.output/"final.pt"),
        hours=(time.monotonic()-wall)/3600))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant",choices=("T0-R","T2"),required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--updates",type=int,required=True)
    p.add_argument("--gpus",type=int,required=True)
    p.add_argument("--trial-updates",type=int,default=0)
    p.add_argument("--phase",choices=("smoke","pilot","production"),required=True)
    train(p.parse_args())

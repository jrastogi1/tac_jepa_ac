"""Campaign entry point. Each arm owns one A4000."""
import argparse
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import copy
from pathlib import Path
import time

import torch

from scripts.progressive_masking_lewm.offline import DATA, atomic, read, write_pt, log
from scripts.active_tactile_stage1.model import mlp, symmetry
from scripts.ap_teacher.runtime import PRIOR
from .model import Encoder, Heads, losses, jepa, masks
from .data import Lanes, tensor_batch, labels
from .evaluate import evaluate, validate


def inputs(batch,mask):
    return (batch["rgb"],batch["f6"],torch.cat([batch[k] for k in ("joint_pos","joint_vel","previous")],-1),mask)


def reset_hidden(hidden, new):
    if hidden is not None:
        return hidden.detach()*torch.as_tensor([not x for x in new],device=hidden.device)[None,:,None]


def main(args):
    torch.set_num_threads(2)
    torch.manual_seed(731831)
    torch.set_float32_matmul_precision("high")
    stats=read(DATA/"stats.json")
    prior=torch.load(PRIOR,weights_only=True,map_location="cpu")["model"]
    enc=Encoder(stats,prior).cuda()
    heads=Heads(True).cuda()
    predictor=mlp(128,256,256,128).cuda()
    distilled=args.arm!="S0"
    physical=args.arm!="J0"
    ema=copy.deepcopy(enc).eval().requires_grad_(False) if distilled else None
    visual=list(enc.visual.parameters())
    other=[p for name,p in enc.named_parameters() if not name.startswith("visual.")]
    if physical:
        other+=list(heads.parameters())
    if distilled:
        other+=list(predictor.parameters())
    optimizer=torch.optim.AdamW([{"params":visual},{"params":other}],lr=3e-4,weight_decay=1e-4,fused=True)
    lanes=Lanes()
    sym=symmetry().cuda()
    from scripts.active_perception_jepa.teacher import cubic
    from scripts.active_tactile_stage1.model import rotation
    r=rotation(torch.randn(12,4,device="cuda"))
    torch.testing.assert_close(cubic(r[:,None]@sym),cubic(r)[:,None].expand(-1,24,-1),atol=2e-6,rtol=2e-6)
    root=args.output/args.arm
    root.mkdir(parents=True,exist_ok=True)
    atomic(root/"config.json",dict(arm=args.arm,updates=args.updates,lr=.0003,visual_lr=.00003,clip=1,
           weight_decay=.0001,warmup=250,lanes=16,tbptt=64,mask_probabilities=[.2]*5,
           precision="bf16",prior=str(PRIOR),job=os.getenv("SLURM_JOB_ID"),gpu=torch.cuda.get_device_name(),
           seed=731831,e3="Recorded E3 replay lacks both RGB streams and is excluded from matched full-information training"))
    started=time.time()
    memories=[[None]*4 for _ in range(3)]
    def checkpoint(step):
        write_pt(root/f"step-{step:05}.pt",dict(model=enc.state_dict(),
                 physical=heads.state_dict() if physical else None,
                 ema=ema.state_dict() if distilled else None,
                 predictor=predictor.state_dict() if distilled else None,step=step))

    if not args.integration:
        checkpoint(0)
        evaluate(root,0,enc,predictor if distilled else None,ema,stats)
    for step in range(1,args.updates+1):
        optimizer.param_groups[0]["lr"]=3e-5*min(step/250,1)
        optimizer.param_groups[1]["lr"]=3e-4*min(step/250,1)
        items,offsets,new,levels=lanes.next()
        optimizer.zero_grad(set_to_none=True)
        totals={}
        for group,start in enumerate(range(0,16,4)):
            stop=start+4
            batch,valid=tensor_batch(items[start:stop],offsets[start:stop],64,"cuda")
            seeds,rates=zip(*levels[start:stop])
            full=masks(seeds,[0]*4,"cuda")
            masked=masks(seeds,rates,"cuda")
            h=[reset_hidden(m[group],new[start:stop]) for m in memories]
            errors={}
            with torch.autocast("cuda",dtype=torch.bfloat16):
                if physical:
                    clean,memories[0][group]=enc(*inputs(batch,full),h[0])
                    errors.update(losses(heads(clean),labels(batch),valid,stats,sym))
                if distilled:
                    context,memories[1][group]=enc(*inputs(batch,masked),h[1])
                    with torch.no_grad():
                        target,memories[2][group]=ema(*inputs(batch,full),h[2])
                    je,shuffled=jepa(predictor(context),target,valid)
                if physical:
                    phys=sum(errors.values())
                weight=.1+.4*min((step-1)/999,1)
                total=(phys if physical else 0)+(je*(weight if physical else 1) if distilled else 0)
            if args.arm=="J1" and group==0 and (step==1 or step%50==0):
                for name,obj in (("physical_gradient",phys),("jepa_gradient",je),("weighted_jepa_gradient",weight*je)):
                    # Both objectives reach the shared GRU and latent projection.
                    g=torch.autograd.grad(obj,tuple(enc.gru.parameters())+tuple(enc.latent.parameters()),retain_graph=True)
                    totals[name]=float(sum(v.float().square().sum() for v in g).sqrt())
            (total/4).backward()
            if distilled:
                errors.update(jepa=je,shuffled=shuffled)
            for k,v in errors.items():
                totals[k]=totals.get(k,0)+float(v.detach())/4
        norm=torch.nn.utils.clip_grad_norm_(visual+other,1,error_if_nonfinite=True)
        optimizer.step()
        if distilled:
            momentum=.996+.0035*min(step/max(args.updates,1),1)
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(enc.parameters()),1-momentum)
        if step==1 or step%10==0:
            log(root/"train.jsonl",dict(step=step,gradient=float(norm),elapsed=time.time()-started,**totals))
            print(step,totals,flush=True)
        if not args.integration and step%500==0:
            checkpoint(step)
            validate(root,step,enc,heads if physical else None,predictor if distilled else None,ema,stats)
            for m in (enc,heads,predictor): m.train()
        if not args.integration and step in (500,1000,2000,3000,4000,5000):
            evaluate(root,step,enc,predictor if distilled else None,ema,stats)
            if step==2000:
                atomic(root/"early-ready.json",{"step":step})
                if all((args.output/a/"early-ready.json").exists() for a in ("S0","J0","J1")):
                    try:
                        (args.output/"early-report.lock").mkdir()
                    except FileExistsError:
                        pass
                    else:
                        from .report import compare
                        compare(args.output,early=True)
    atomic(root/"complete.json",dict(steps=args.updates,elapsed=time.time()-started))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=("S0","J0","J1"))
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--updates",type=int,default=5000)
    p.add_argument("--integration",action="store_true")
    main(p.parse_args())

"""Train, select, and evaluate the Stage 1 teacher on complete histories."""
import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from data import load as episode,split
from model import Teacher,WEIGHTS,PHYSICAL,objective,rotation,degrees
from stage1_paths import HORIZONS,MODALITIES,atomic,read,sha


def write_pt(path,data):
    tmp=path.with_suffix(".pending")
    torch.save(data,tmp)
    tmp.replace(path)


def batches(streams,offsets,length,device):
    size=min(length,max(len(d["valid"])-i for d,i in zip(streams,offsets)))
    batch={}
    for k in (*MODALITIES,*PHYSICAL,"valid","reset"):
        base=streams[0][k]
        buf=np.zeros((len(streams),size,*base.shape[1:]),dtype=base.dtype)
        if k in ("accum","increment","geometric"):
            buf[...,0]=1
        for j,(d,i) in enumerate(zip(streams,offsets)):
            if i<len(d[k]):
                piece=d[k][i:i+size]
                buf[j,:len(piece)]=piece
        batch[k]=torch.as_tensor(buf,device=device)
    return batch


def encode(model,b,h):
    return model(*(b[k] for k in MODALITIES),hidden_prev=h)


class LaneEncoder(torch.nn.Module):
    """Shard complete recurrent lanes and gather the original lane order."""
    def __init__(self, teacher):
        super().__init__()
        self.teacher=teacher

    def forward(self,rgb,f6,position,velocity,previous,hidden):
        latent,next_hidden=self.teacher(rgb,f6,position,velocity,previous,hidden.transpose(0,1).contiguous())
        return latent,next_hidden.transpose(0,1).contiguous()


class LaneObjective(torch.nn.Module):
    """Run the reconstruction and physical heads on each lane shard."""
    def __init__(self,teacher):
        super().__init__()
        self.teacher=teacher

    def forward(self,batch,hidden):
        z,hidden=encode(self.teacher,batch,hidden.transpose(0,1).contiguous())
        totals,_=objective(self.teacher,z,batch,return_totals=True)
        return totals,hidden.transpose(0,1).contiguous()


def parallel_loss(encoder,batch,hidden):
    totals,hidden=encoder(batch,hidden.transpose(0,1).contiguous())
    losses={}
    for name,values in totals.items():
        total,count=values.sum(0).unbind()
        losses[name]=total/count.clamp_min(1)
    losses["tactile"]=.5*(losses.pop("contact")+losses.pop("quiet"))
    return losses,hidden.transpose(0,1).contiguous()


def parallel_encode(encoder,b,hidden):
    latent,next_hidden=encoder(*(b[k] for k in MODALITIES),hidden.transpose(0,1).contiguous())
    return latent,next_hidden.transpose(0,1).contiguous()


def validation_episodes(records,fast):
    if not fast:
        for row in records:
            yield row,episode(row["path"])
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        todo=iter(records)
        pending=collections.deque()
        for _ in range(2):
            row=next(todo,None)
            if row is not None:pending.append((row,pool.submit(episode,row["path"])))
        while pending:
            row,future=pending.popleft()
            following=next(todo,None)
            if following is not None:pending.append((following,pool.submit(episode,following["path"])))
            yield row,future.result()


def stats(values):
    x=np.asarray(values)
    if not len(x):
        return {"n":0}
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),
                p90=float(np.quantile(x,.90)),p95=float(np.quantile(x,.95)),
                within={str(t):float((x<=t).mean()) for t in (2,5,10,20)})


@torch.inference_mode()
def evaluate(model,records,device,images=None):
    model.eval()
    groups=collections.defaultdict(lambda:collections.defaultdict(list))
    horizon=collections.defaultdict(list)
    tracks=[]
    baseline=collections.defaultdict(list)
    latent_sum=latent_square=None
    seen=0
    identity=torch.eye(3,device=device)
    for row,data in validation_episodes(records,model.fast_visual):
        n=row["frames"]
        hidden=None
        histories=collections.defaultdict(list)
        sampled=len(tracks)<12
        for t in range(0,n,64):
            b=batches([data],[t],64,device)
            z,hidden=encode(model,b,hidden)
            _,v=objective(model,z,b,want_metrics=True)
            for k,x in v.items():
                histories[k].extend(x.float().flatten().cpu().tolist())
            if sampled:
                from model import matrix
                pred=matrix(model.heads["accum"](z))[0]
                histories["predicted_rotation_matrix"].extend(pred.cpu().tolist())
            zz=z[0].float().cpu().numpy()
            latent_sum=zz.sum(0) if latent_sum is None else latent_sum+zz.sum(0)
            latent_square=np.square(zz).sum(0) if latent_square is None else latent_square+np.square(zz).sum(0)
            seen+=len(zz)
            for k in ("accum","increment"):
                x=degrees(identity,rotation(b[k]))[0]
                if k=="increment" and t==0:x=x[1:]
                baseline[k].extend(x.cpu().tolist())
            baseline["position"].extend((b["position"][0]-model.position_mean).square().mean(-1).cpu().tolist())
            if images is not None and model.reconstruct and t==0 and len(tracks)<6:
                from PIL import Image
                i=min(15,z.shape[1]-1)
                pic=model.image_head(model.image_seed(z[:,:1+i][:,-1]).reshape(-1,64,8,8))[0]
                y=(pic.reshape(2,3,128,128).permute(0,2,3,1).clamp(0,1)*255).byte().cpu().numpy()
                x=data["rgb"][i]
                frame=np.concatenate((np.concatenate(tuple(x),1),np.concatenate(tuple(y),1)),0)
                Image.fromarray(frame).save(images/f"reconstruction-{row['episode']}.png")
        histories["increment"]=histories["increment"][1:]
        tags=["all",row["group"]]
        if row["angle"]>179.999:tags.append("half_turn")
        if row["drop"]:tags.append("dropped")
        for tag in tags:
            for k,v in histories.items():
                if k!="predicted_rotation_matrix":groups[tag][k].extend(v)
        contact=data["f6"].reshape(n,144,4)[...,3]>.5
        changes=np.flatnonzero((contact[1:]!=contact[:-1]).any(1))+1
        for k in ("accum","geometric","position","angular","linear"):
            groups["contact_transition"][k].extend(np.asarray(histories[k])[changes].tolist())
        for t in HORIZONS:
            if t<n:horizon[str(t)].append(histories["accum"][t])
        horizon["final"].append(histories["accum"][-1])
        if len(tracks)<12:
            tracks.append(dict(episode=row["episode"],group=row["group"],accum_error=histories["accum"],
                               incremental_error=histories["increment"],predicted_rotation=histories["predicted_rotation_matrix"],true_rotation_wxyz=data["accum"].tolist()))
    def summary(m):
        out={k:stats(m[k]) for k in ("accum","increment","geometric")}
        for k in ("position","angular","linear","visual","tactile","contact_mse","quiet_mse"):
            if not m[k]:continue
            avg=float(np.mean(m[k]))
            if k=="visual":
                out.update(rgb_mse=avg,rgb_psnr=float(-10*np.log10(max(1e-12,avg))))
            else:
                out[k+("_rmse_cm" if k=="position" else "_rmse")]=math.sqrt(avg)*(100 if k=="position" else 1)
        return out
    mean=latent_sum/seen
    return dict(episodes=len(records),groups={k:summary(v) for k,v in groups.items()},horizon={k:stats(v) for k,v in horizon.items()},
                trajectory_diagnostics=tracks,baselines=dict(identity=stats(baseline["accum"]),zero_increment=stats(baseline["increment"]),
                    mean_position_rmse_cm=100*float(np.sqrt(np.mean(baseline["position"])))),
                latent=dict(mean=mean.tolist(),std=np.sqrt(np.maximum(latent_square/seen-mean**2,0)).tolist(),frames=seen))


def diagnostics(model,loss):
    branches={k:list(getattr(model,k).parameters()) for k in ("visual","touch","proprio","gru")}
    params=[p for v in branches.values() for p in v]
    physical=sum(WEIGHTS[k]*loss[k] for k in PHYSICAL)
    rows={}
    for k,value in dict(physical=physical,accum=loss["accum"],**{k:loss[k] for k in ("visual","tactile") if k in loss}).items():
        grad=torch.autograd.grad(value,params,retain_graph=True,allow_unused=True)
        rows[k]=sum(float(g.float().square().sum()) for g in grad if g is not None)**.5
        if k=="physical":
            offset=0
            for name,values in branches.items():
                part=grad[offset:offset+len(values)]
                rows[f"physical_{name}"]=sum(float(g.float().square().sum()) for g in part if g is not None)**.5
                offset+=len(values)
    if any(not np.isfinite(x) or x<=0 for x in rows.values()):
        raise RuntimeError(f"Invalid encoder gradient paths {rows}")
    return rows


def train(a,pool=None):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    if not (a.dataset/"train-split.json").is_file():split(a.dataset)
    records=read(a.dataset/"train-split.json")
    validation=read(a.dataset/"validation-split.json")
    if a.smoke:
        records=records[:16]
        validation=records[:4]
    info=read(a.dataset/"stats.json")
    device="cuda"
    if not 1<=a.gpus<=torch.cuda.device_count():
        raise RuntimeError(f"Requested {a.gpus} GPUs, found {torch.cuda.device_count()}")
    if a.gpus>1 and (not a.fast or a.smoke or a.gpus>min(16,len(records))):
        raise ValueError("Parallel training requires --fast, at least one lane per GPU, and a full run")
    if a.fast and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Fast visual training requires native CUDA bfloat16")
    net=Teacher(info,a.model=="T1").to(device)
    if a.fast:net.optimize_training()
    parallel_module=LaneObjective(net) if net.reconstruct else LaneEncoder(net)
    encoder=torch.nn.DataParallel(parallel_module,device_ids=list(range(a.gpus))) if a.gpus>1 else None
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-4,fused=a.fast)
    a.output.mkdir(parents=True,exist_ok=True)
    provenance=dict(model=a.model,seed=a.seed,updates=a.updates,smoke=a.smoke,stats_sha256=sha(a.dataset/"stats.json"),
                    episodes_sha256=sha(a.dataset/"train-split.json"),batch=16,chunk=64)
    meta=a.output/"manifest.json"
    if meta.is_file() and read(meta)!=provenance:
        raise RuntimeError("Training configuration differs from checkpoint")
    if not a.benchmark_updates:atomic(meta,provenance)
    path=a.output/"latest.pt"
    n=min(16,len(records))
    names=rng.choice(len(records),n).tolist()
    offsets=[0]*n
    hidden=net.initial(n)
    start=0
    best=None
    if path.exists():
        state=torch.load(path,map_location=device,weights_only=True)
        # Optimizer state dictionaries include constructor options from the prior job.
        state["optimizer"]["param_groups"][0].update(fused=a.fast,foreach=False if a.fast else None)
        net.load_state_dict(state["model"]); opt.load_state_dict(state["optimizer"])
        for param,value in opt.state.items():
            for key in ("exp_avg","exp_avg_sq"):
                if value[key].stride()!=param.stride():
                    value[key]=torch.empty_like(param).copy_(value[key])
        names,offsets,hidden=state["streams"],state["offsets"],state["hidden"]
        start,best=state["updates"],state["best"]
        rng.bit_generator.state=json.loads(state["rng"])
    if a.benchmark_updates and not path.exists():
        raise RuntimeError("Benchmark requires an existing checkpoint")
    log=a.output/"training.jsonl"
    if start and log.exists() and not a.benchmark_updates:
        rows=[line for line in log.read_text().splitlines() if json.loads(line)["update"]<=start]
        tmp=log.with_suffix(".pending")
        tmp.write_text("".join(line+"\n" for line in rows))
        tmp.replace(log)
    # Reuse prefetched replacements for one update and keep the checkpoint RNG
    # at the current update, so resumes sample the same sequence of episodes.
    def load_record(index):
        return episode(records[index]["path"])

    data=list(pool.map(load_record,names)) if pool else [load_record(i) for i in names]
    pending={}
    finish=min(start+a.benchmark_updates,a.updates) if a.benchmark_updates else a.updates
    if a.benchmark_updates and finish<=start:raise RuntimeError("No training updates left to benchmark")
    wall=time.monotonic()
    for step in range(start+1,finish+1):
        net.train()
        for lane in range(n):
            if offsets[lane]>=len(data[lane]["valid"]):
                if lane in pending:
                    idx,future=pending.pop(lane)
                    data[lane]=future.result()
                else:
                    idx=int(rng.integers(len(records)))
                    data[lane]=load_record(idx)
                names[lane]=idx
                offsets[lane]=0
                hidden[:,lane]=0
        b=batches(data,offsets,64,device)
        offsets=[i+b["valid"].shape[1] for i in offsets]
        checkpoint_due=(step%100==0 or step in (1,a.updates) or (a.smoke and step%250==0))
        rng_state=json.dumps(rng.bit_generator.state) if checkpoint_due and not a.benchmark_updates else None
        if pool and step<finish:
            for lane in range(n):
                if offsets[lane]>=len(data[lane]["valid"]):
                    idx=int(rng.integers(len(records)))
                    pending[lane]=(idx,pool.submit(load_record,idx))
        opt.zero_grad(set_to_none=True)
        if encoder is not None and net.reconstruct and step not in (1,100):
            losses,hidden=parallel_loss(encoder,b,hidden)
        else:
            z,hidden=parallel_encode(encoder,b,hidden) if encoder is not None and not net.reconstruct else encode(net,b,hidden)
            losses,_=objective(net,z,b)
        loss=sum(WEIGHTS[k]*v for k,v in losses.items())
        monitored=diagnostics(net,losses) if step in (1,100) else None
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        lr=(3e-5+2.7e-4*(1+math.cos(math.pi*max(0,step-500)/max(a.updates-500,1)))/2)*min(1.,step/500)
        opt.param_groups[0]["lr"]=lr
        opt.step()
        hidden=hidden.detach().float()
        if a.benchmark_updates:continue
        if step%25==0 or step==1:
            total,gradient,*components=torch.stack([loss.detach(),norm,*[v.detach() for v in losses.values()]]).tolist()
            unweighted=dict(zip(losses,components))
            row=dict(update=step,loss=total,unweighted=unweighted,
                weighted={k:v*WEIGHTS[k] for k,v in unweighted.items()},grad=gradient,lr=lr,
                encoder_gradients=monitored,seconds=time.monotonic()-wall,peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                peak_bytes_by_gpu=[torch.cuda.max_memory_allocated(i) for i in range(a.gpus)],
                job=os.environ.get("SLURM_JOB_ID"),gpus=a.gpus,fast=a.fast)
            with log.open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n")
        if not checkpoint_due:continue
        checkpoint=dict(model=net.state_dict(),optimizer=opt.state_dict(),stats=info,reconstruct=net.reconstruct,
                    updates=step,streams=names,offsets=offsets,hidden=hidden,rng=rng_state,best=best)
        if step%1000==0 or step in (1,a.updates) or (a.smoke and step%250==0):
            result=evaluate(net,validation,device)
            atomic(a.output/f"validation-{step:05d}.json",result)
            score=result["groups"]["all"]["accum"]["mean"]
            if best is None or score<best:
                best=score;checkpoint["best"]=best
                write_pt(a.output/"best.pt",checkpoint)
            if step%1000==0 or step==a.updates:
                write_pt(a.output/f"update-{step:05d}.pt",checkpoint)
            print(a.model,step,score,flush=True)
        if step%100==0 or step==a.updates:
            write_pt(path,checkpoint)
    if a.benchmark_updates:
        elapsed=time.monotonic()-wall
        print(json.dumps(dict(model=a.model,gpus=a.gpus,fast=a.fast,start=start,finish=finish,
            elapsed=elapsed,seconds_per_update=elapsed/(finish-start),loss=float(loss.detach()))),flush=True)
        return
    if a.smoke:
        initial=read(a.output/"validation-00001.json")["groups"]["all"]["accum"]["mean"]
        if best>=.9*initial:
            raise RuntimeError(f"Smoke fit did not improve rotation error by 10%: {initial:.4f} to {best:.4f}")
        saved=torch.load(path,map_location=device,weights_only=True)
        if saved["updates"]!=a.updates or not saved["optimizer"]["state"]:
            raise RuntimeError("Cannot restore the final smoke training state")
        restored=Teacher(info,net.reconstruct).to(device)
        restored.load_state_dict(saved["model"])
        for k,value in net.state_dict().items():
            torch.testing.assert_close(value,restored.state_dict()[k],atol=0,rtol=0)
    atomic(a.output/"complete.json",dict(updates=a.updates,best_deg=best,checkpoint=str(a.output/"best.pt"),
                                       final=str(a.output/f"update-{a.updates:05d}.pt")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True); p.add_argument("--output",type=Path,required=True)
    p.add_argument("--model",choices=("T0","T1"),required=True)
    p.add_argument("--seed",type=int,default=78212);p.add_argument("--updates",type=int,default=25000)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--gpus",type=int,default=1)
    p.add_argument("--fast",action="store_true")
    p.add_argument("--benchmark-updates",type=int,default=0)
    args=p.parse_args()
    if args.benchmark_updates<0:p.error("--benchmark-updates cannot be negative")
    if args.fast:
        with ThreadPoolExecutor(max_workers=2) as pool:
            train(args,pool)
    else:
        train(args)

"""Causal offline evaluation with physical baselines and failure calibration."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from scripts.active_tactile_stage1.model import degrees, rotation
from scripts.progressive_masking_lewm.offline import deadline, stats
from .model import CONTEXT,SENSORS,WIDTH
from .train import batch,episode,windows


@torch.no_grad()
def evaluate(model,rows,*,load_episode=episode,world_reference=False):
    model.eval()
    device=next(model.parameters()).device
    pair=device.type=="cuda" and torch.cuda.device_count()==2
    encoder=torch.nn.DataParallel(model.encoder,[0,1]) if pair else model.encoder
    values=defaultdict(list)
    scores,labels,latents=[],[],[]
    identity=torch.eye(3,device=device)
    with ThreadPoolExecutor(max_workers=4) as loader:
        for start in range(0,len(rows),4):
            if deadline():
                raise SystemExit(75)
            data=list(loader.map(load_episode,rows[start:start+4]))
            lengths=[len(x["valid"]) for x in data]
            hidden=model.encoder.initial(len(data))
            pieces=[]
            for offset in range(0,max(lengths),32):
                b=batch(data,[offset]*len(data),min(32,max(lengths)-offset),device)
                z,hidden=encoder(*(b[k] for k in SENSORS),hidden)
                pieces.append(z)
            those=torch.cat(pieces,1)
            for lane,(d,n) in enumerate(zip(data,lengths)):
                if n<2:
                    continue
                z=those[lane,:n]
                latents.append(z[::8].cpu())
                action=torch.as_tensor(d["action"],device=device)
                acc=rotation(torch.as_tensor(d["accum"],device=device))
                inc=rotation(torch.as_tensor(d["increment"],device=device))
                pred=model.decode(z,torch.as_tensor(d["reset"],device=device))
                values["accum"].extend(degrees(pred["accum"],acc).cpu().tolist())
                if world_reference:
                    estimated=pred["accum"] @ pred["accum"][0].T
                    reference=acc @ acc[0].T
                    values["reset_relative"].extend(degrees(estimated,reference).cpu().tolist())
                values["increment"].extend(degrees(pred["increment"][1:],inc[1:]).cpu().tolist())
                pos=torch.as_tensor(d["position"],device=device)
                values["position_squared_m"].extend(((pred["position"]*model.encoder.position_std+
                       model.encoder.position_mean-pos).square().mean(-1)).cpu().tolist())
                if d["excursion_valid"].all():
                    excursion=torch.as_tensor(d["excursion"],device=device)
                    values["excursion_squared_m"].extend(((pred["excursion"]*.1-excursion).square()).cpu().tolist())
                zv=torch.cat((z.new_zeros(CONTEXT-1,WIDTH),z))
                av=torch.cat((action.new_zeros(CONTEXT-1,16),action))
                valid=torch.arange(len(zv),device=device)>=CONTEXT-1
                zw,aw,vw=(windows(x[None])[0] for x in (zv,av,valid))
                nextz=model.dynamics(zw,aw,vw)
                wrong=model.dynamics(zw,aw.roll(n//2,0),vw)
                decoded=model.decode(nextz)
                scores.extend(decoded["fail"].sigmoid().cpu().tolist())
                labels.extend(d["drop"].tolist())
                values["latent_mse"].extend((nextz[:-1]-z[1:]).square().mean(-1).cpu().tolist())
                values["predicted_rotation"].extend(degrees(decoded["accum"][:-1],acc[1:]).cpu().tolist())
                values["shuffled_rotation"].extend(degrees(model.decode(wrong[:-1])["accum"],acc[1:]).cpu().tolist())
                values["composition_error"].extend(degrees(decoded["accum"][:-1],
                     decoded["increment"][:-1] @ pred["accum"][:-1]).cpu().tolist())
                anchors=torch.arange(0,n-16,32,device=device) if n>16 else torch.empty(0,dtype=torch.long,device=device)
                if not len(anchors):
                    continue
                target=anchors[:,None]+torch.arange(16,device=device)
                roll=model.decode(model.imagine(zw[anchors],aw[anchors,:-1],vw[anchors],action[target]))
                for h in (1,2,4,8,16):
                    estimated=roll["accum"][:,h-1] @ pred["accum"][anchors].transpose(-1,-2)
                    actual=acc[anchors+h] @ acc[anchors].transpose(-1,-2)
                    values[f"relative_{h}"].extend(degrees(estimated,actual).cpu().tolist())
                    values[f"persistence_{h}"].extend(degrees(identity,actual).cpu().tolist())
    report={k:stats(v) for k,v in values.items()}
    for k in ("position_squared_m","excursion_squared_m"):
        if k in values:
            report[k.replace("squared","rmse")]=float(np.sqrt(np.mean(values[k])))
    y,p=np.asarray(labels),np.asarray(scores)
    order=np.argsort(-p)
    tp=np.cumsum(y[order])
    precision=tp/np.arange(1,len(tp)+1)
    recall=tp/max(1,int(y.sum()))
    calibration=[]
    for lo,hi in zip(np.arange(0,1,.1),np.arange(.1,1.01,.1)):
        mask=(p>=lo)&(p<hi)
        if mask.any():
            calibration.append(dict(n=int(mask.sum()),probability=float(p[mask].mean()),observed=float(y[mask].mean())))
    report["fail"]=dict(count=len(y),positives=int(y.sum()),prevalence=float(y.mean()),brier=float(((p-y)**2).mean()),
                        average_precision=float(precision[y[order]].sum()/y.sum()) if y.any() else None,
                        calibration=calibration,pr_curve=np.column_stack((recall[::64],precision[::64])).tolist())
    z=torch.cat(latents).float()
    cov=torch.cov(z.T)
    eigen=torch.linalg.eigvalsh(cov).clamp_min(0)
    prob=eigen/eigen.sum().clamp_min(1e-12)
    report["latent"]=dict(rank=float(torch.exp(-torch.special.xlogy(prob,prob).sum())),spectrum=eigen.tolist(),mean=z.mean(0).tolist())
    return report

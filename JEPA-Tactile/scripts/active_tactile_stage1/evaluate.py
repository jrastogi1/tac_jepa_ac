"""Evaluate frozen Stage 1 encoders and train independent representation probes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import load as episode
from model import chord,degrees,load,matrix,mlp,rotation
from stage1_paths import atomic,read
from train import batches,encode,evaluate,stats,write_pt

ROTS=("accum_linear","accum_mlp","increment")


@torch.inference_mode()
def extract(net,records,device):
    columns={k:[] for k in ("z","accum","position","increment","reset")}
    for record in records:
        row=episode(record["path"])
        h=None
        for t in range(0,record["frames"],64):
            b=batches([row],[t],64,device)
            z,h=encode(net,b,h)
            columns["z"].append(z[0].float().cpu())
            for k in ("accum","position","increment","reset"):
                columns[k].append(b[k][0].cpu())
    return {k:torch.cat(v) for k,v in columns.items()}


def probes(train,test,net,device,steps,geometric=False):
    torch.manual_seed(7401)
    rng=torch.Generator().manual_seed(41712)
    models=nn.ModuleDict(dict(accum_linear=nn.Linear(128,6),accum_mlp=mlp(128,128,6),
                             increment=mlp(128,128,6),position=mlp(128,128,3))).to(device)
    if geometric:
        models["geometric"]=mlp(128,128,6).to(device)
    rotation_heads=(*ROTS,"geometric") if geometric else ROTS
    for k in rotation_heads:
        last=models[k] if k=="accum_linear" else models[k][-1]
        with torch.no_grad():
            last.bias.copy_(last.bias.new_tensor([1,0,0,0,1,0]))
    core_params=[param for name,model in models.items() if name!="geometric" for param in model.parameters()]
    opt=torch.optim.AdamW(core_params,lr=.0003,weight_decay=.0001)
    geometry_opt=torch.optim.AdamW(models["geometric"].parameters(),lr=.0003,weight_decay=.0001) if geometric else None
    for _ in range(steps):
        ids=torch.randint(len(train["z"]),(1024,),generator=rng)
        b={k:x[ids].to(device) for k,x in train.items()}
        pred={k:h(b["z"]) for k,h in models.items()}
        loss=0
        for k in rotation_heads:
            target=k if k in ("increment","geometric") else "accum"
            mask=~b["reset"] if target=="increment" else slice(None)
            sym=net.cube_symmetries if k=="geometric" else None
            loss=loss+chord(matrix(pred[k][mask]),rotation(b[target][mask]),sym).mean()
        loss=loss+(pred["position"]-net.norm("position",b["position"])).square().mean()
        opt.zero_grad(set_to_none=True)
        if geometry_opt is not None: geometry_opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(core_params,1.,error_if_nonfinite=True)
        opt.step()
        if geometry_opt is not None:
            nn.utils.clip_grad_norm_(models["geometric"].parameters(),1.,error_if_nonfinite=True)
            geometry_opt.step()
    by_task={k:[] for k in models}
    with torch.inference_mode():
        for ids in torch.arange(len(test["z"])).split(4096):
            b={k:x[ids].to(device) for k,x in test.items()}
            for k in rotation_heads:
                target=k if k in ("increment","geometric") else "accum"
                mask=~b["reset"] if target=="increment" else slice(None)
                sym=net.cube_symmetries if k=="geometric" else None
                by_task[k].extend(degrees(matrix(models[k](b["z"])[mask]),rotation(b[target][mask]),sym).cpu().tolist())
            err=((models["position"](b["z"])*net.position_std+net.position_mean)-b["position"]).square().mean(-1)
            by_task["position"].extend(err.cpu().tolist())
    return dict(updates=steps,metrics={k:stats(by_task[k]) for k in rotation_heads},
                position_rmse_cm=100*float(np.sqrt(np.mean(by_task["position"])))),models


def run(a):
    torch.set_num_threads(2)
    device="cuda"
    a.output.mkdir(parents=True,exist_ok=True)
    trained=read(a.training/"complete.json")
    if trained["updates"]!=25000:
        raise ValueError("Held-out testing requires the completed 25,000-update fit")
    path=Path(trained["checkpoint"])
    model=load(path,device)
    records=read(a.dataset/"test-split.json")
    report_path=a.output/"heldout.json"
    if report_path.is_file():
        result=read(report_path)
    else:
        result=evaluate(model,records,device,a.output)
        core=result["groups"]["all"]["accum"]
        explore=result["groups"].get("explore",{}).get("accum",{})
        end=result["horizon"]["final"]
        result["qualification"]=dict(median_at_most_3=core["median"]<=3,within_5_at_least_80pct=core["within"]["5"]>=.8,
            p90_at_most_10=core["p90"]<=10,exploratory_median_at_most_5=explore.get("median",1e9)<=5,
            final_median_at_most_5=end["median"]<=5,privileged_inputs=False)
        result["qualified"]=all(v for k,v in result["qualification"].items() if k!="privileged_inputs")
        atomic(report_path,result)
    training=extract(model,read(a.dataset/"train-split.json"),device)
    test=extract(model,records,device)
    score,net=probes(training,test,model,device,a.updates)
    atomic(a.output/"probes.json",score)
    write_pt(a.output/"probes.pt",net.state_dict())
    state=torch.load(path,map_location="cpu",weights_only=True)
    portable={k:v for k,v in state["model"].items() if not k.startswith(("image_seed.","image_head.","touch_head."))}
    norm=dict(mean=training["z"].mean(0).tolist(),std=training["z"].std(0,unbiased=False).tolist(),frames=len(training["z"]))
    write_pt(a.output/"encoder.pt",dict(model=portable,stats=state["stats"],reconstruct=False,
             latent_stats=norm,source=str(path),input_order=["rgb","f6","joint_pos","joint_vel","previous"]))
    write_pt(a.output/"physical-heads.pt",model.heads.cpu().state_dict())
    atomic(a.output/"latent-statistics.json",norm)
    atomic(a.output/"complete.json",dict(episodes=len(records),probe_updates=a.updates,qualified=result["qualified"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training",type=Path,required=True); p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True); p.add_argument("--updates",type=int,default=5000)
    run(p.parse_args())

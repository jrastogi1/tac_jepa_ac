"""Rank locked comparisons and publish matched experiments from verified artifacts."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def summarize(rows):
    valid=[r for r in rows if r.get("initialization_valid",True)]
    good=lambda r: not r["dropped"] and r.get("active_ticks",600)>=599
    out=dict(trials=len(rows),valid_initializations=len(valid),retained=sum(good(r) for r in valid),
             strict=sum(r["strict"] for r in valid))
    out["terminal"]={str(t):sum(good(r) and r["final_active_error_deg"]<=t for r in valid) for t in (5,7.5,10,15,20,30,45)}
    out["median_progress"]=float(np.median([1-r["final_active_error_deg"]/r["angle"] for r in valid if r["angle"]>=5])) if any(r["angle"]>=5 for r in valid) else 0.
    if any("original_to_settled_deg" in r for r in rows):
        out["median_original_to_settled_deg"]=float(np.median([r["original_to_settled_deg"] for r in rows]))
        out["joint_readiness"]={str(t):sum(r["initialization_valid"] and r["first_precontact_tick"]>=0 and r["rotation_at_precontact_deg"]<=t for r in rows)/len(rows)
                                 for t in (1,2,5,10)}
    if any("first_informative_contact_tick" in r for r in rows):
        out["joint_readiness"]={str(t):sum(r.get("initialization_valid",True) and r["retained_initial_30"]
                                             and r["first_informative_contact_tick"]>=0
                                             and r["rotation_at_informative_contact_deg"]<=t for r in rows)/len(rows)
                                for t in (1,2,5,10)}
        out["two_direction_proxy_rate"]=sum(r["two_direction_proxy_tick"]>=0 for r in rows)/len(rows)
        out["early_retention"]=sum(r["retained_initial_30"] for r in rows)/len(rows)
    for key in ("residual_rms_target_rad","residual_branch_saturation","combined_command_clipping"):
        if key in rows[0]:
            out[key]=float(np.mean([r[key] for r in rows]))
    out["rank"]=[out["terminal"][str(t)]/len(rows) for t in (5,10,20)]+[out["median_progress"],out["strict"]/len(rows),out["retained"]/len(rows)]
    return out


def first_action(trace):
    with np.load(trace) as data:
        if "initial_touch" not in data:
            return None
        touch=data["initial_touch"].reshape(-1,16,9,4).sum(2).reshape(-1,64)
        prev=data["previous_command"]
        request=data["requested_quaternion"]
        x=np.concatenate((touch,prev*.1),-1)
        shape=np.square(x).sum(-1)
        sensor_distance=np.maximum(shape[:,None]+shape[None,:]-2*x@x.T,0.)
        distance=sensor_distance+.1*(1-np.abs(request@request.T))
        np.fill_diagonal(distance,np.inf)
        knot=distance.argmin(1)
        action=data["action"][0]
        delta=np.sqrt(np.square(action-action[knot]).mean(-1))
        return dict(median_pair_action_rms=float(np.median(delta)),
                    p90_pair_action_rms=float(np.quantile(delta,.9)),
                    mean_pair_goal_distance_deg=float((2*np.arccos(np.clip(np.abs(
                        (request*request[knot]).sum(-1)),0,1))*180/np.pi).mean()),
                    paired_lanes=len(knot))


def run(a):
    config=read(a.config)
    mode=config["mode"]
    results={}
    for key,path in config["inputs"].items():
        if not Path(path).is_file():
            results[key]={"conditional_result":"not triggered"}
            continue
        data=read(path)
        if "episodes" in data and data["episodes"] and "final_active_error_deg" in data["episodes"][0]:
            treated=summarize(data["episodes"])
            panels={k:[r for r in data["episodes"] if r["panel"]==k] for k in set(r["panel"] for r in data["episodes"])}
            treated["panels"]={p:summarize(rows) for p,rows in panels.items()}
            if key.startswith("A6-"):
                treated["first_action_neighbor_disagreement"]=first_action(Path(path).with_name("trace.npz"))
            results[key]=treated
        elif "episodes" in data:
            rows=data["episodes"]
            results[key]={"trials":len(rows),"terminal":sum(bool(r.get("terminal")) for r in rows),
                          "strict":sum(bool(r.get("strict",r.get("verified"))) for r in rows),
                          "drops":sum(bool(r.get("dropped",r.get("drop"))) for r in rows),
                          "counts":data.get("counts",data.get("summary",{}))}
        else:
            results[key]=data
    answer=dict(aggregate=len(results),inputs=config["inputs"],results=results)
    if mode=="rank":
        best=sorted(results,key=lambda arm:(results[arm]["rank"],arm),reverse=True)[:2]
        answer.update({f"arm{i}":key for i,key in enumerate(best)})
        for i,key in enumerate(best):
            answer[f"checkpoint{i}"]=config["checkpoints"][key]
            if key.startswith("@"):
                report,field=key[1:].split(":",1)
                answer[f"value{i}"]=read(a.output.with_name(report+".json"))[field]
            else:
                answer[f"value{i}"]=key
            answer[f"qualified{i}"]=results[key]["rank"][0]>=.5 and results[key]["retained"]/results[key]["trials"]>=.65
    elif mode=="improvement":
        first,last=results["start"],results["end"]
        answer["extend"]=last["median_progress"]>first["median_progress"] and last["terminal"]["20"]>first["terminal"]["20"] and last["retained"]/last["trials"]>=.7
    elif mode=="coarse":
        answer["extend"]=any(x["terminal"]["20"]/x["trials"]>=.05 and x["median_progress"]>.1 and x["retained"]/x["trials"]>=.7 for x in results.values())
    elif mode=="noise":
        clean,robust=results["clean-main"],results["noise-main"]
        comparisons=[(results[k],results[k.replace("clean-","noise-",1)]) for k in results if k.startswith("clean-") and k!="clean-main"]
        answer["extend"]=robust["rank"][0]>=.9*clean["rank"][0] and sum(b["terminal"]["5"] for _,b in comparisons)>sum(a["terminal"]["5"] for a,_ in comparisons)
    elif mode=="collapse":
        labels=sorted((int(k),v["rank"][0]) for k,v in results.items() if k.isdecimal())
        offset=next((labels[i][0] for i in range(1,len(labels)) if labels[i-1][1]-labels[i][1]>=.15),None)
        answer.update(regression_offset=offset,series=labels)
        if offset is not None:
            prior=next(k for i,(x,_) in enumerate(labels) if x==offset for k,_ in [labels[i-1]])
            for key,n in (("before",prior),("after",offset)):
                answer[key]=str(Path(config["checkpoints"]["directory"])/f"update-{382+n:05d}.pt")
        answer["extend"]=offset is not None
        from replay_check import check
        check(answer,config["checkpoints"]["directory"])
    elif mode=="qualify":
        rank=results["rank"]
        answer.update(checkpoint=rank["checkpoint0"] if rank["qualified0"] else config["checkpoint"],
                      value=rank["value0"] if rank["qualified0"] else config["value"],
                      qualified=rank["qualified0"])
    elif mode!="aggregate":
        raise ValueError(mode)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.output.with_suffix(".pending")
    tmp.write_text(json.dumps(answer,indent=2,allow_nan=False))
    tmp.replace(a.output)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--config",type=Path,required=True)
    run(p.parse_args())

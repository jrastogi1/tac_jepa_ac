"""AP-JEPA full-information teacher measurement and qualification."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from scripts.progressive_masking_lewm.offline import DATA, atomic, read, sha, stats
from scripts.active_tactile_stage1.data import load
from scripts.active_tactile_stage1.model import degrees, rotation, symmetry
from scripts.reorientation_diagnostics.geometry import fit_hue_map
from scripts.reorientation_diagnostics.sensor_rollout import SensorReadout
from scripts.reorientation_diagnostics.probe import DIVERSE

DIAG=Path("/fs/nexus-scratch/shane10j/r-lewm-diagnostics")
INDICES=tuple(itertools.combinations_with_replacement(range(3),4))


def cubic(r):
    """15 independent components of the symmetric fourth-order axis tensor."""
    return torch.stack([(r[...,i,:]*r[...,j,:]*r[...,k,:]*r[...,l,:]).sum(-1)
                        for i,j,k,l in INDICES],-1)


def columns(r):
    return r[...,:2].transpose(-1,-2).flatten(-2)


def descriptors(current, reset, previous, palm, position):
    geometry=cubic(palm.transpose(-1,-2)@current)
    return geometry,torch.cat((columns(current@reset.transpose(-1,-2)),geometry,position,
                               columns(current@previous.transpose(-1,-2))),-1)


def bank():
    rng=np.random.default_rng(3825344)
    historical=read(DATA/"test-split.json")
    diverse=read(DIVERSE)["test"]
    cohorts={
        "expert":[r for r in historical if r["group"]=="broad"],
        "exploratory_proxy":[r for r in historical if r["group"]=="explore"],
        "action_diverse":[r for r in diverse if r["group"]!="perturbed"],
        "active_rotation":[r for r in historical if r["group"]=="broad" and r["angle"]>=120],
    }
    return [(key,r) for key,rows in cohorts.items() for r in rng.choice(rows,min(12,len(rows)),replace=False)]


@torch.inference_mode()
def measure(args):
    from scripts.progressive_masking_lewm.online import Simulation
    from isaaclab.utils.math import quat_apply,quat_apply_inverse
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    ckpt=DIAG/"absolute-diverse"/"best.pt"
    fit_rows=list(np.random.default_rng(477812).choice(read(DATA/"train-split.json"),36,replace=False))
    normals,_=fit_hue_map(fit_rows)
    sim=Simulation(4,3825344)
    env=sim.env
    env.scene.write_data_to_sim()
    env.sim.forward()
    palm_quat=env.hand.data.body_link_quat_w[:,sim.palm].clone()
    palm_pos=(env.hand.data.body_link_pos_w[:,sim.palm]-env.scene.env_origins).clone()
    palm=rotation(palm_quat)
    s=symmetry().cuda(0)
    probe=rotation(torch.randn((16,4),device=env.device))
    torch.testing.assert_close(cubic(probe[:,None]@s),cubic(probe)[:,None].expand(-1,24,-1),atol=2e-6,rtol=2e-6)
    selected=bank()[args.shard::3]
    reports=[]
    for start in range(0,len(selected),4):
        marker=out/f"shard-{args.shard}-batch-{start:03d}.json"
        if marker.exists():
            reports.extend(read(marker))
            continue
        sample=selected[start:start+4]
        items=[load(r["path"]) for _,r in sample]
        lengths=[min(120,len(x["world"])) for x in items]
        solver=SensorReadout(env.device,ckpt,normals,4,True,.008)
        reset=None
        diag=[[] for _ in items]
        for tick in range(max(lengths)):
            ids=[min(tick,n-1) for n in lengths]
            data=[(d,t) for d,t in zip(items,ids)]
            data+= [data[-1]]*(4-len(data))
            def get(k):
                return torch.as_tensor(np.stack([d[k][t] for d,t in data]),device=env.device)
            kin=torch.cat(tuple(get(k) for k in ("joint_pos","joint_vel","previous")),-1)
            active=np.array([tick<n for n in lengths]+[False]*(4-len(items)))
            q,p,_,_,confidence=solver.measure(get("rgb"),get("f6"),kin,active)
            r=rotation(q)
            if tick==0:
                reset=r
                previous=r
            rel=r@reset.transpose(-1,-2)
            pos=quat_apply_inverse(palm_quat,p-palm_pos)
            descriptor,cur=descriptors(r,reset,previous,palm,pos)
            truth_geometry=palm.transpose(-1,-2)@rotation(get("world"))
            for i,(episode,index) in enumerate(data):
                if "geometric" in episode:
                    truth_geometry[i]=rotation(torch.as_tensor(episode["geometric"][index],device=env.device))
            geometry=degrees(palm.transpose(-1,-2)@r,truth_geometry,s)
            accumulated=degrees(rel,rotation(get("accum")))
            position=(pos-get("position")).norm(dim=-1)
            previous=r
            values=torch.stack((geometry,accumulated,position),-1).cpu().tolist()
            for i,valid in enumerate(active[:len(items)]):
                if valid:
                    diag[i].append(dict(tick=tick,geometric=values[i][0],accumulated=values[i][1],
                          position_m=values[i][2],reliable=confidence[i] is not None and confidence[i]<=.008))
        solver.close()
        rows=[dict(cohort=cohort,episode=row["episode"],seed=row["reset_seed"],values=d)
              for (cohort,row),d in zip(sample,diag)]
        atomic(marker,rows)
        reports.extend(rows)
        print(f"GPU shard {args.shard}, evaluated {len(reports)} episodes",flush=True)
    atomic(out/f"shard-{args.shard}.json",dict(source=str(ckpt),sha256=sha(ckpt),rows=reports,symmetry=True))


def finalize(out):
    shards=[read(out/f"shard-{i}.json") for i in range(3)]
    assert len({d["sha256"] for d in shards})==1
    rows=[r for d in shards for r in d["rows"]]
    all_frames=[v for r in rows for v in r["values"]]
    initial=[r["values"][0] for r in rows]
    def metrics(frames):
        return dict(geometric=stats([v["geometric"] for v in frames]),
                    accumulated=stats([v["accumulated"] for v in frames]),
                    position_rmse_mm=float(np.sqrt(np.mean([v["position_m"]**2 for v in frames]))*1000),
                    coverage=float(np.mean([v["reliable"] for v in frames])))
    i=metrics(initial)
    v=metrics(all_frames)
    exploration=dict(initial_median=i["geometric"]["median"]<=5,initial_p90=i["geometric"]["p90"]<=15,
                     current_geometry=v["geometric"]["median"]<=8,position=v["position_rmse_mm"]<=5,
                     coverage=v["coverage"]>=.9,symmetry=all(d["symmetry"] for d in shards))
    motion=dict(accumulated_median=v["accumulated"]["median"]<=10,accumulated_p90=v["accumulated"]["p90"]<=25)
    # Offline measurements alone cannot authorize a student arm. The requested
    # independent live teacher qualification and frozen embeddings are separate.
    result=dict(exploration_offline_passed=all(exploration.values()),downstream_offline_passed=all(motion.values()),
                exploration=exploration,downstream=motion,initial=i,current=v,
                cohorts={k:metrics([v for r in rows if r["cohort"]==k for v in r["values"]])
                         for k in sorted({r["cohort"] for r in rows})},
                accepted_current=metrics([v for v in all_frames if v["reliable"]]) if any(v["reliable"] for v in all_frames) else None,
                live_independent_completed=False,production_authorized=False,n=len(rows))
    atomic(out/"qualification.json",result)
    state="offline teacher gate failed" if not result["exploration_offline_passed"] else "independent live qualification pending"
    (out/"report.md").write_text(f"# AP-JEPA teacher audit\n\n{state.capitalize()}.\n\n"
        f"Current position RMSE {v['position_rmse_mm']:.2f} mm. Confidence coverage {v['coverage']:.1%}. "
        f"Accumulated median {v['accumulated']['median']:.2f}°.\n")
    atomic(out/"audit-complete.json",dict(state=state))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("measure","finalize"))
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--shard",type=int)
    a=p.parse_args()
    if a.stage=="measure":
        from scripts.tactile_gawm.sim import launch
        launch(measure,a)
    else:
        finalize(a.output)

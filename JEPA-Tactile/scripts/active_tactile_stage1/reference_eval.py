"""Causal full-episode scoring, motion diagnostics, and frozen teacher export."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from data import load as episode
from evaluate import probes
from model import degrees, load as load_old, rotation
from reference_model import CONDITIONS, ReferenceTeacher, load_reference, masks, mask_tensors, feature_error, normalize
from stage1_paths import atomic, read, MODALITIES
from train import batches, stats, validation_episodes, write_pt

HORIZONS = (*range(33), 64, 128, 256, 512)


def latent_statistics(features):
    x = np.asarray(features, dtype=np.float64)
    cov = np.cov(x, rowvar=False)
    eig = np.linalg.eigvalsh(cov).clip(0)
    prob = eig/eig.sum() if eig.sum() else eig
    norm = np.linalg.norm(x, axis=1)
    unit = x/np.maximum(norm[:, None], 1e-12)
    cosine = (np.square(unit.sum(0)).sum()-np.square(unit).sum())/max(1, len(x)*(len(x)-1))
    return dict(mean=x.mean(0).tolist(), std=x.std(0).tolist(), mean_norm=float(norm.mean()),
                effective_rank=float(np.exp(-np.sum(prob*np.log(prob.clip(1e-30))))),
                mean_pairwise_cosine=float(cosine), covariance=cov.tolist())


def trajectory(model, data, device, rng, condition="clean"):
    is_reference = isinstance(model, ReferenceTeacher)
    n = len(data["valid"])
    ref = model.initialize_reference(batches([data], [0], 1, device)) if is_reference else None
    complete_masks = masks(data["valid"][None],data["reset"][None],rng,condition) if condition=="single_camera" else None
    hidden = torch.zeros(1, 1, 256, device=device) if is_reference else None
    parts = defaultdict(list)
    for offset in range(0, n, 64):
        b = batches([data], [offset], 64, device)
        if is_reference:
            end = offset+b["valid"].shape[1]
            if complete_masks is not None:
                vm,tm=(torch.as_tensor(x[:,offset:end],device=device) for x in complete_masks)
            else:
                vm,tm=mask_tensors(data["valid"][None, offset:end], data["reset"][None, offset:end], rng, device, condition)
            z, hidden = model.encode(b, ref, hidden, vm, tm)
            pred = model.predict_physical_state(z, b["reset"])
            parts["missing"].append((vm.flatten(-3).any(-1) | tm.any(-1))[0].cpu())
        else:
            z, hidden = model(*(b[k] for k in MODALITIES), hidden_prev=hidden)
            pred = model.predictions(z)
            parts["missing"].append(torch.zeros(z.shape[1], dtype=torch.bool))
        parts["z"].append(z[0].float().cpu())
        for name, values in pred.items():
            parts[name].append(values[0].float().cpu())
    return {k:torch.cat(v) for k,v in parts.items()}


@torch.inference_mode()
def score(model, records, device, condition="clean", detail=False, correct_legacy_reset=False, previews=None):
    model.eval()
    groups = defaultdict(lambda:defaultdict(list))
    horizons, bins, intervals = defaultdict(list), defaultdict(list), defaultdict(list)
    rows, tracks, latents, recovery = [], [], [], defaultdict(list)
    identity = torch.eye(3)
    for record, data in validation_episodes(records, True):
        n = len(data["valid"])
        rng = np.random.default_rng(7801+record["episode"])
        p = trajectory(model, data, device, rng, condition)
        if correct_legacy_reset:
            p["accum"][0] = identity
        truth = {k:rotation(torch.from_numpy(data[k])) for k in ("accum", "increment", "geometric")}
        truth["accum"][0] = identity
        accum = degrees(p["accum"], truth["accum"]).numpy()
        inc = degrees(p["increment"][1:], truth["increment"][1:]).numpy()
        geometry = degrees(p["geometric"], truth["geometric"], model.cube_symmetries.cpu()).numpy()
        true_motion = degrees(identity, truth["increment"][1:]).numpy()
        pred_motion = degrees(identity, p["increment"][1:]).numpy()
        tags = ["all",record["group"]]
        if record["angle"] >= 179.999: tags.append("half_turn")
        if record["drop"]: tags.append("dropped")
        contact = data["f6"].reshape(n, 144, 4)[...,3] > .5
        changes = np.flatnonzero((contact[1:] != contact[:-1]).any(1))+1
        signals = dict(accum=accum, accum_no_reset=accum[1:], increment=inc, geometric=geometry)
        for k in ("position", "angular", "linear"):
            signals[k] = np.square(p[k].numpy()-data[k]).mean(-1)
        for tag in tags:
            for k, v in signals.items(): groups[tag][k].append(v)
        for k, v in signals.items():
            selected = changes-1 if k in ("increment","accum_no_reset") else changes
            groups["contact_transition"][k].append(v[selected])
        for t in HORIZONS:
            if t < n: horizons[str(t)].append(float(accum[t]))
        horizons["final"].append(float(accum[-1]))
        rows.append(dict(episode=record["episode"], seed=record["reset_seed"], group=record["group"], decisions=n,
                         accum=float(accum.mean()), median=float(np.median(accum)), final=float(accum[-1])))
        latents.append(p["z"][::8].numpy())
        missing = p["missing"].numpy()
        groups["masked_frames"]["accum"].append(accum[missing])
        for t in np.flatnonzero(~missing[1:] & missing[:-1])+1:
            for delta in range(9):
                if t+delta>=n or missing[t+delta]: break
                recovery[str(delta)].append(float(accum[t+delta]))
        if not detail:
            continue
        for lo, hi in zip((0,.25,.5,1,2),(.25,.5,1,2,np.inf)):
            keep=(true_motion>=lo) & (true_motion<hi)
            bins[f"{lo:g}-{hi:g}"].append(np.stack((inc[keep],pred_motion[keep],true_motion[keep]),1))
        integrated = [identity]
        for update in p["increment"][1:]:
            integrated.append(update @ integrated[-1])
        integrated = torch.stack(integrated)
        intervals["integrated_absolute"].append(degrees(integrated,truth["accum"]).numpy())
        intervals["adjacent_consistency"].append(degrees(p["accum"][1:],p["increment"][1:]@p["accum"][:-1]).numpy())
        for k in (4,8,16):
            if n<=k: continue
            g = truth["accum"][k:] @ truth["accum"][:-k].transpose(-1,-2)
            for name,x in (("increments",integrated),("direct",p["accum"])):
                relative = x[k:] @ x[:-k].transpose(-1,-2)
                intervals[f"{name}_{k}"].append(degrees(relative,g).numpy())
        if len(tracks)<12:
            tracks.append(dict(episode=record["episode"], group=record["group"], error=accum.tolist(),
                true_accum=truth["accum"].tolist(), predicted_accum=p["accum"].tolist(),
                true_increment=truth["increment"].tolist(), predicted_increment=p["increment"].tolist(),
                integrated=integrated.tolist()))
            if previews is not None:
                from PIL import Image
                for index in (0, min(8,n-1), min(16,n-1), min(32,n-1), n-1):
                    Image.fromarray(np.concatenate(tuple(data["rgb"][index]), axis=1)).save(
                        previews/f"{record['episode']}-{index:03}.png")
    by_group = {}
    for tag, values in groups.items():
        by_group[tag] = {}
        for k, seq in values.items():
            x = np.concatenate(seq)
            if k in ("position","angular","linear"):
                if len(x):
                    by_group[tag][k+("_rmse_cm" if k=="position" else "_rmse")] = float(np.sqrt(x.mean()))*(100 if k=="position" else 1)
            else:
                by_group[tag][k] = stats(x)
    by_bin={}
    for key, values in bins.items():
        x=np.concatenate(values)
        if len(x):
            err,pred,true=x.mean(0)
            by_bin[key]=dict(n=len(x),error=float(err),prediction=float(pred),truth=float(true),
                             improvement_over_zero=float((true-err)/true) if true else None)
        else: by_bin[key]={"n":0}
    x=np.concatenate(latents)
    latent = latent_statistics(x) if detail else dict(std=x.std(0).tolist(),mean_norm=float(np.linalg.norm(x,axis=1).mean()))
    return dict(episodes=len(rows), groups=by_group, horizon={k:stats(v) for k,v in horizons.items()},
                episode_scores=rows, trajectory_diagnostics=tracks, incremental_bins=by_bin,
                motion_intervals={k:stats(np.concatenate(v)) for k,v in intervals.items()},
                recovery={k:stats(v) for k,v in recovery.items()}, latent=latent)


@torch.inference_mode()
def extract(model, records, device):
    output = defaultdict(list)
    for r, d in validation_episodes(records, True):
        output["z"].append(trajectory(model,d,device,None)["z"])
        for key in ("accum","position","increment","geometric","reset"):
            output[key].append(torch.from_numpy(d[key]))
    return {k:torch.cat(v) for k,v in output.items()}


@torch.inference_mode()
def predictiveness(net, records, device):
    """Matched context, unrelated context and a constant target comparison."""
    if not net.predictive:
        return {}
    rng=np.random.default_rng(113)
    predictions, shuffled, targets, validities = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    temporal, orientation, episode_means = [], [], []
    online_latents, context_latents = [], []
    chosen = sorted(records,key=lambda r:r["episode"])[::max(1,len(records)//16)][:16]
    data = [episode(r["path"]) for r in chosen]
    for start in range(0,len(data),4):
        streams=data[start:start+4]
        if len(streams)<2: continue
        hs=torch.zeros(len(streams),1,256, device=device)
        batch=batches(streams,[0]*len(streams),64,device)
        raw=batches(streams,[0]*len(streams),1,device)
        vm,tm=mask_tensors(batch["valid"].cpu().numpy(),batch["reset"].cpu().numpy(),rng,device,"exteroceptive_dropout")
        valid=batch["valid"] & ~batch["reset"]
        context=net.encode(batch,net.initialize_reference(raw),hs,vm,tm)[0]
        unmasked=net.encode(batch,net.initialize_reference(raw),hs)[0]
        unmasked=unmasked.float()
        online_latents.append(unmasked[valid].cpu().numpy())
        context_latents.append(context[valid].float().cpu().numpy())
        episode_means.extend(unmasked[i,valid[i]].mean(0).cpu().numpy() for i in range(len(streams)) if valid[i].any())
        temporal.append((unmasked[:,1:]-unmasked[:,:-1]).norm(dim=-1)[valid[:,1:]].cpu().numpy())
        orientation.append(degrees(torch.eye(3,device=device),rotation(batch["accum"]))[valid].cpu().numpy())
        y,_,tokens,touch=net.target.encode(batch,net.target.initialize_reference(raw),hs)
        pm=net.predict_features(context,vm,tm)
        ps=net.predict_features(context.roll(1,0),vm,tm)
        for name,p,s,t,k in zip(("state","visual","touch"),pm,ps,(y,tokens,touch),
                                (valid & (vm.flatten(-3).any(-1)|tm.any(-1)),
                                 valid[...,None] & vm.flatten(-3),valid & tm.any(-1))):
            predictions[name].append(p.cpu()); shuffled[name].append(s.cpu())
            targets[name].append(t.float().cpu()); validities[name].append(k.cpu())
    out={}
    for name in predictions:
        y=torch.cat(targets[name]); k=torch.cat(validities[name])
        p=torch.cat(predictions[name]); s=torch.cat(shuffled[name])
        if not k.any(): continue
        truth=y[k]
        means=truth.mean(0).expand_as(truth)
        out[name]=dict(matched=float(feature_error(p[k],truth).mean()),
                       shuffled=float(feature_error(s[k],truth).mean()),
                       mean_target=float(feature_error(means,truth).mean()),
                       target=latent_statistics(truth.numpy()), prediction=latent_statistics(p[k].numpy()),
                       normalized_target=latent_statistics(normalize(truth).numpy()),
                       normalized_prediction=latent_statistics(normalize(p[k]).numpy()))
    if temporal:
        angle=np.concatenate(orientation)
        clean=np.concatenate(online_latents)
        out["temporal_variation"]=stats(np.concatenate(temporal))
        out["orientation_coverage_deg"]=stats(angle)
        out["online_clean"]=latent_statistics(clean)
        out["online_masked"]=latent_statistics(np.concatenate(context_latents))
        out["between_episode_mean_std"]=np.std(np.asarray(episode_means),axis=0).tolist()
        out["orientation_bands"]={}
        for lo,hi in ((0,15),(15,45),(45,90),(90,181)):
            selected=clean[(angle>=lo)&(angle<hi)]
            if len(selected):
                out["orientation_bands"][f"{lo}-{hi}"]=dict(frames=len(selected),
                    mean=selected.mean(0).tolist(),std=selected.std(0).tolist())
    return out


def evaluate(args):
    heldout=read(args.dataset/"test-split.json")
    args.output.mkdir(parents=True,exist_ok=True)
    marker=args.output/"complete.json"
    if marker.exists(): return
    if args.legacy:
        model=load_old(args.checkpoint,"cuda")
        atomic(args.output/"reset-corrected.json",score(model,heldout,"cuda",correct_legacy_reset=True))
        atomic(marker,{"episodes":len(heldout)})
        return
    model=load_reference(args.checkpoint,"cuda")
    result_path=args.output/"heldout.json"
    if not result_path.exists():
        previews=args.output/"trajectories"; previews.mkdir(exist_ok=True)
        result=score(model,heldout,"cuda",detail=True,previews=previews)
        core=result["groups"]["all"]["accum"]
        result["qualification"]=dict(median_at_most_3=core["median"]<=3,within_5_at_least_80pct=core["within"]["5"]>=.8,
            p90_at_most_10=core["p90"]<=10,exploratory_median_at_most_5=result["groups"]["explore"]["accum"]["median"]<=5,
            final_median_at_most_5=result["horizon"]["final"]["median"]<=5)
        result["qualified"]=all(result["qualification"].values())
        atomic(result_path,result)
    for condition in CONDITIONS[1:]:
        path=args.output/f"masked-{condition}.json"
        if not path.exists():
            atomic(path,score(model,heldout,"cuda",condition))
    checkpoint=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    if checkpoint["config"]["variant"]=="T2" and not (args.output/"collapse.json").exists():
        teacher=ReferenceTeacher(checkpoint["stats"],True).to("cuda")
        teacher.load_state_dict(checkpoint["model"])
        atomic(args.output/"collapse.json",predictiveness(teacher.eval(),heldout,"cuda"))
        del teacher
    if not (args.output/"probes.json").exists() or not (args.output/"encoder.pt").exists():
        train=extract(model,read(args.dataset/"train-split.json"),"cuda")
        test=extract(model,heldout,"cuda")
        result, heads=probes(train,test,model,"cuda",5000,geometric=True)
        atomic(args.output/"probes.json",result)
        write_pt(args.output/"probes.pt",heads.state_dict())
        norm=dict(mean=train["z"].mean(0).tolist(),std=train["z"].std(0,unbiased=False).tolist(),frames=len(train["z"]))
        write_pt(args.output/"encoder.pt",dict(model=model.cpu().state_dict(),stats=checkpoint["stats"],
            latent_stats=norm,config=checkpoint["config"],source=str(args.checkpoint),input_order=MODALITIES,
            reference="initialize_reference on reset observation; cache for episode",
            rotation="scalar-first targets; reset-relative D_t = R_t @ R_0.T"))
        write_pt(args.output/"physical-heads.pt",model.heads.state_dict())
        atomic(args.output/"latent-statistics.json",norm)
    atomic(marker,dict(episodes=len(heldout),probe_updates=5000,qualified=read(result_path)["qualified"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--legacy",action="store_true")
    torch.set_num_threads(2)
    evaluate(p.parse_args())

"""Position selection, calibration, and learned readout fitting."""
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.active_perception_jepa.teacher import DATA, columns, cubic, read
from scripts.active_tactile_stage1.model import degrees
from scripts.progressive_masking_lewm.offline import atomic, sha, write_pt
from .runtime import (COHORTS, GROUPS, LATENTS, LIMITS, POSITIONS, POSITION_MODES as MODES, POSITION_PRIOR, PRIOR,
                      WIDTHS, PhysicalGroup, Position, Reliability, group_error, modes, quality_inputs)


def rmse(error):
    return float(error.square().mean().sqrt())


def position_report(predictions, data):
    errors = (predictions-data["true_pos"][:,None]).norm(dim=-1)*1000
    return {mode: dict(all=rmse(errors[:,i]),
                       reset=rmse(errors[data["tick"]==0,i]),
                       **{name: rmse(errors[data["cohort"]==j,i]) for j,name in enumerate(COHORTS)})
            for i,mode in enumerate(MODES)}


def balanced_sampler(data):
    pools = [(data["cohort"] == i).nonzero().flatten() for i in range(len(COHORTS))]
    def sample(size):
        return torch.cat([p[torch.randint(len(p), (size,), device=p.device)] for p in pools])
    return sample


def position_init(device="cuda"):
    stats = read(DATA/"stats.json")
    model = Position(stats).to(device)
    prior = torch.load(POSITION_PRIOR, weights_only=True, map_location=device)
    model.learned.load_state_dict(prior["model"])
    return stats, model


def fit_position(root, train, validation):
    _, model = position_init()
    optim = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    sample = balanced_sampler(train)
    logs = []
    best = float("inf")
    best_step = 0
    chosen = {}
    location = root/"position.pt"
    with torch.no_grad():
        original = modes(model(validation["feature"], validation["pos"]), validation["quality"])
        warm_start = position_report(original, validation)
    for step in range(1, 5001):
        indices = sample(96)
        prediction = model(train["feature"][indices], train["pos"][indices])[:,1:]
        target = train["true_pos"][indices,None].expand_as(prediction)
        loss = F.smooth_l1_loss(prediction*100, target*100, beta=.65)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if step % 100:
            continue
        with torch.no_grad():
            candidates = modes(model(validation["feature"], validation["pos"]), validation["quality"])
            report = position_report(candidates, validation)
        row = dict(step=step, loss=float(loss.detach()), rmse_mm=report)
        logs.append(row)
        i = min(range(4), key=lambda k: report[MODES[k]]["all"])
        metric = report[MODES[i]]["all"]
        if metric < best - .005:
            best, best_step = metric, step
            chosen = dict(step=step, position_mode=i,
                          reset_position_mode=min(range(4), key=lambda k: report[MODES[k]]["reset"]),
                          validation=report)
            write_pt(location, dict(model=model.state_dict(), **chosen))
        atomic(root/"position-progress.json", dict(warm_start=warm_start, history=logs, best=chosen))
        print(json.dumps(row), flush=True)
        if step == 1000 and best_step < 800:
            break
        if step > 1000 and step-best_step >= 500:
            break
    with torch.no_grad():
        baseline = (validation["pos"]-validation["true_pos"]).norm(dim=-1) * 1000
        quality = validation["quality"]
        failure_reason = {}
        selections = {"geometry_accepted":quality[:,5].bool(),
                      "no_geometric_solution": quality[:,2].bool(),
                      "residual_exceeds_cutoff": ~quality[:,5].bool() & ~quality[:,2].bool()}
        for key, mask in selections.items():
            failure_reason[key] = {"count": int(mask.sum()), "rmse_mm": rmse(baseline[mask]) if mask.any() else None}
        raw = (validation["true_pos"]-validation["pos"]).norm(dim=-1)*1000
        quarter = validation["tick"]//30
        temporal = {str(i): rmse(raw[quarter==i]) for i in quarter.unique().tolist()}
    atomic(root/"position-complete.json", dict(warm_start=warm_start, history=logs, selected=chosen,
                                              original_rejection_breakdown=failure_reason,
                                              original_temporal_rmse_mm=temporal,
                                              orientation_path_modified=False))


def data_groups(data, candidates, position_mode, reset_mode):
    geo = cubic(data["geom"])
    sources = (geo, candidates[:,reset_mode], geo, columns(data["acc"]), columns(data["inc"]),
               candidates[:,position_mode])
    for i,(name, source) in enumerate(zip(("geom","pos","geom","acc","inc","pos"), sources)):
        target = data[f"true_{name}"]
        physical = cubic(target) if i in (0,2) else columns(target) if i in (3,4) else target
        mask = data["tick"]==0 if i<2 else torch.ones_like(data["tick"],dtype=torch.bool)
        yield i, mask, source, target, physical


def score_stats(error):
    if not len(error):
        return dict(n=0, median=None, p90=None, rmse=None)
    error = error.float()
    return dict(n=len(error), median=float(torch.quantile(error,.5)), p90=float(torch.quantile(error,.9)),
                rmse=rmse(error))


def report_selection(error, selected, limit):
    return dict(coverage=float(selected.float().mean()), all=score_stats(error),
                accepted=score_stats(error[selected]), rejected=score_stats(error[~selected]),
                accepted_good_fraction=float((error[selected]<=limit).float().mean()) if selected.any() else None)


def calibration_partitions(data):
    # Keep complete reset batches on one side while balancing both episodes
    # and frames. A reset batch can contain multiple interaction cohorts.
    seeds, seed_index = data["seed"].unique(sorted=True,return_inverse=True)
    cohort_count = len(COHORTS)
    bins = (seed_index*cohort_count+data["cohort"]).cpu()
    reset_bins = bins[data["tick"].cpu()==0]
    episodes = np.bincount(reset_bins,minlength=len(seeds)*cohort_count).reshape(-1,cohort_count)
    frames = np.bincount(bins,minlength=len(seeds)*cohort_count).reshape(-1,cohort_count)
    rng = np.random.default_rng(786126)
    candidates = rng.random((8192,len(seeds))) < .5
    episode_ratios = (candidates @ episodes)/episodes.sum(0)
    frame_ratios = (candidates @ frames)/frames.sum(0)
    feasible = ((episode_ratios>=.25) & (episode_ratios<=.75)).all(1)
    if not feasible.any():
        raise ValueError("No reset-disjoint calibration split has adequate representation in each cohort")
    imbalance = np.square(episode_ratios-.5).sum(1)+.25*np.square(frame_ratios-.5).sum(1)
    chosen = np.argmin(np.where(feasible,imbalance,np.inf))
    return torch.as_tensor(candidates[chosen],device=seeds.device)[seed_index]


def constrained(index, error):
    if not len(error):
        return False
    if index in POSITIONS:
        return rmse(error) <= LIMITS[index]
    median_limits = {0:5,2:8,3:10}
    if index in median_limits and float(error.quantile(.5)) > median_limits[index]:
        return False
    if index == 2:
        return True
    return float(error.quantile(.9)) <= LIMITS[index]


def calibrate(data, candidate, position_mode=0, reset_mode=0, embeddings=None):
    device = data["pos"].device
    fit = calibration_partitions(data)
    models = nn.ModuleList()
    reports = {}
    baseline_reject = ~data["quality"][:,5].bool()
    for i, mask, source, truth, _ in data_groups(data, candidate, position_mode, reset_mode):
        kind = GROUPS[i]
        with torch.no_grad():
            physical = source if embeddings is None else embeddings[i].decode(embeddings[i](source))
            error = group_error(i, physical[mask], truth[mask])
        train = fit[mask]
        x = quality_inputs(data["quality"], candidate, i)[mask]
        model = Reliability(x.shape[-1]).to(device)
        model.mean.copy_(x[train].mean(0))
        model.scale.copy_(x[train].std(0,unbiased=False).clamp_min(.001))
        y = (error<=LIMITS[i]).float()
        optimizer = torch.optim.AdamW(model.parameters(),lr=.003)
        pool = train.nonzero().flatten()
        for _ in range(260):
            j = pool[torch.randint(len(pool),(min(256,len(pool)),),device=device)]
            p,_ = model(x[j])
            loss = F.binary_cross_entropy(p,y[j])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            p,_ = model(x)
            p, e = p[~train], error[~train]
            thresholds = torch.cat((p.new_tensor([0., 1.01]), p.quantile(torch.linspace(0,1,101,device=device)))).unique()
            curve = []
            for t in thresholds.tolist():
                active = p>=t
                curve.append(dict(threshold=t, meets_accuracy=constrained(i,e[active]),
                                  **report_selection(e, active, LIMITS[i])))
            feasible = [item for item in curve if item["meets_accuracy"]]
            threshold = max(feasible,key=lambda c:c["coverage"])["threshold"] if feasible else 1.01
            model.threshold.fill_(threshold)
            residual = ~baseline_reject[mask][~train]
            reject = baseline_reject[mask][~train]
            missing = data["quality"][mask][~train, 2].bool()
            reports[kind] = dict(selected_threshold=threshold, limit=LIMITS[i], curve=curve,
                                 calibrated=report_selection(e,p>=threshold,LIMITS[i]),
                                 original_filter=report_selection(e,residual,LIMITS[i]),
                                 missing_solve=int((reject & missing).sum()),
                                 above_residual_cutoff=int((reject & ~missing).sum()),
                                 validation_cohorts={c: report_selection(e[data["cohort"][mask][~train]==j],
                                     (p>=threshold)[data["cohort"][mask][~train]==j],LIMITS[i])
                                     for j,c in enumerate(COHORTS)})
        models.append(model.eval())
    return models, reports


def fit_embeddings(train, valid, train_preds, valid_preds, mode, reset_mode):
    embeddings = nn.ModuleList()
    report = {}
    train_groups = data_groups(train, train_preds, mode, reset_mode)
    validation_groups = data_groups(valid, valid_preds, mode, reset_mode)
    for train_group, validation_group in zip(train_groups,validation_groups):
        i, mask, source, _, label = train_group
        _, val_mask, val_source, truth, _ = validation_group
        x, y, u, truth = source[mask], label[mask], val_source[val_mask], truth[val_mask]
        group = PhysicalGroup(WIDTHS[i],LATENTS[i]).to(x.device)
        group.source_mean.copy_(x.mean(0))
        group.source_scale.copy_(x.std(0,unbiased=False).clamp_min(.001))
        opt = torch.optim.AdamW(group.parameters(),lr=.001)
        for _ in range(450):
            k = torch.randint(len(x),(min(256,len(x)),),device=x.device)
            embedding = group(x[k])
            prediction = group.decode(embedding)
            residual = (prediction-y[k])/group.source_scale
            keep = (prediction-x[k])/group.source_scale
            loss = residual.square().mean()+2*keep.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            before = score_stats(group_error(i,u,truth))
            learned = score_stats(group_error(i,group.decode(group(u)),truth))
            # Keep learned features even when the calibrated physical readout must
            # retain its source-coordinate skip to preserve physical accuracy.
            if any(learned[k] > before[k]+.01 for k in ("rmse","median","p90")):
                group.correction.zero_()
            latent = group.raw_latent(x)
            group.latent_mean.copy_(latent.mean(0))
            group.latent_scale.copy_(latent.std(0,unbiased=False).clamp_min(.001))
            after = score_stats(group_error(i,group.decode(group(u)),truth))
        report[GROUPS[i]] = dict(before=before, learned=learned, selected=after,
                                 learned_readout_correction=bool(group.correction))
        embeddings.append(group.eval())
    return embeddings, report


def integrate(root, train, valid, normal_map):
    state = torch.load(root/"position.pt", weights_only=True)
    stats, model = position_init()
    pilot = read(root/"position-complete.json")
    warm = pilot["warm_start"]
    warm_mode = min(range(len(MODES)),key=lambda k: warm[MODES[k]]["all"])
    mode = state["position_mode"]
    if warm[MODES[warm_mode]]["all"] < state["validation"][MODES[mode]]["all"]:
        mode = warm_mode
        reset_mode = min(range(len(MODES)),key=lambda k: warm[MODES[k]]["reset"])
        selection = dict(step=0, position_mode=mode, reset_position_mode=reset_mode, validation=warm)
    else:
        model.load_state_dict(state["model"])
        reset_mode = state["reset_position_mode"]
        selection = pilot["selected"]
    atomic(root/"position-selection.json",selection)
    baseline = (valid["pos"]-valid["true_pos"]).norm(dim=-1)*1000
    quality = valid["quality"]
    moving = degrees(valid["true_inc"], torch.eye(3,device=baseline.device))>=3
    breakdown = {}
    for i,g in enumerate(COHORTS):
        mask = valid["cohort"]==i
        breakdown[g] = {name: score_stats(baseline[mask & subdivision])
                         for name,subdivision in {
                             "geometric_fit_accepted":quality[:,5].bool(),
                             "geometric_fit_missing":quality[:,2].bool(),
                             "geometric_fit_high_residual":~quality[:,5].bool() & ~quality[:,2].bool(),
                             "true_increment_below_three_degrees":~moving,
                             "true_increment_at_least_three_degrees":moving,
                         }.items()}
    atomic(root/"position-diagnostics.json",breakdown)
    with torch.no_grad():
        train_preds = modes(model(train["feature"],train["pos"]),train["quality"])
        valid_preds = modes(model(valid["feature"],valid["pos"]),valid["quality"])
    embeddings, report = fit_embeddings(train, valid, train_preds, valid_preds, mode, reset_mode)
    calibrated, curves = calibrate(valid, valid_preds, mode, reset_mode, embeddings)
    orientation = torch.load(PRIOR,weights_only=True,map_location="cpu")["model"]
    state = dict(position=model.state_dict(), position_mode=mode, reset_position_mode=reset_mode, stats=stats,
                 orientation=orientation, embeddings=embeddings.state_dict(),
                 calibration=calibrated.state_dict(), normals=torch.tensor(normal_map.tolist()),
                 qualification="pending", groups=list(GROUPS), latent_widths=list(LATENTS),
                 orientation_sha256=sha(PRIOR), position_prior_sha256=sha(POSITION_PRIOR))
    write_pt(root/"teacher-candidate.pt",state)
    atomic(root/"integrated-calibration.json", curves)
    atomic(root/"embedding-validation.json", report)

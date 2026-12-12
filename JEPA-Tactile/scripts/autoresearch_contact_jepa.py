"""Matched frozen-encoder tactile generalization experiment; no simulator import."""
import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from jepa_tactile.reorientation.models import OutcomeModel
from jepa_tactile.reorientation.temporal import ActionTemporalPredictor, regularization, update_ema
from jepa_tactile.reorientation.predictive_memory import PredictiveMemoryActor
from jepa_tactile.reorientation.contact_jepa import ARMS, CONDITIONS, contact_mask, augment, corrupt
from jepa_tactile.reorientation.progress import angular_error, relative_goal


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def endpoint(x):
    return x[:, -1:].expand_as(x)


CLIP_ARMS = ('clip', 'endpoint_long', 'endpoint_short', 'reconstruct', 'random')


def extend_rows(rows, horizon):
    result = np.full((len(rows), horizon), -1, dtype=rows.dtype)
    result[:, :rows.shape[1]] = rows
    successor = rows[:, 1]
    for t in range(rows.shape[1], horizon):
        previous = result[:, t - 1]
        available = previous >= 0
        result[available, t] = successor[previous[available]]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--arm', choices=tuple(ARMS) + tuple(arm for arm in CLIP_ARMS if arm not in ARMS), required=True)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--updates', type=int, default=750)
    p.add_argument('--bc-updates', type=int, default=750)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--clip-study', action='store_true', help='Use matched support through step 20')
    p.add_argument('--data', type=Path, default=ROOT/'data/reorientation-shared-v1/transitions.npz')
    p.add_argument('--index', type=Path, default=ROOT/'data/reorientation-temporal-v1/index.npz')
    p.add_argument('--train-demonstrations', type=Path)
    a = p.parse_args()
    if (a.clip_study and a.arm not in CLIP_ARMS) or (not a.clip_study and a.arm in CLIP_ARMS[:-1]):
        p.error('Use --clip-study with a clip-study arm')
    horizons = (10, 20) if a.clip_study and a.arm != 'endpoint_short' else (1, 3, 5)
    support = 20 if a.clip_study else 5
    a.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    started = time.monotonic()
    device = a.device
    source_files = [Path(__file__), ROOT/'jepa_tactile/reorientation/contact_jepa.py',
                    ROOT/'jepa_tactile/reorientation/models.py',
                    ROOT/'jepa_tactile/reorientation/temporal.py',
                    ROOT/'jepa_tactile/reorientation/predictive_memory.py',
                    ROOT/'jepa_tactile/reorientation/tactile_ppo.py',
                    ROOT/'docs/contact-jepa-protocol.md']
    source_hashes = {str(f.relative_to(ROOT)): digest(f) for f in source_files}
    for f in source_files:
        (a.output/f.name).write_bytes(f.read_bytes())
    data_path = a.data.resolve()
    index_path = a.index.resolve()
    index_audit = json.loads(index_path.with_name('audit.json').read_text())
    assert digest(data_path) == index_audit['dataset_sha256']
    with np.load(data_path, allow_pickle=False) as f:
        data = {key: f[key] for key in ('observations', 'next_observations', 'actions', 'split', 'grasp_id', 'episode_id')}
    with np.load(index_path, allow_pickle=False) as f:
        rows = f['action_rows']
    if a.clip_study:
        rows = extend_rows(rows, support)
    train = np.flatnonzero((data['split'] == 'train') & (rows[:, support - 1] >= 0))
    valid = np.flatnonzero((data['split'] == 'validation') & (rows[:, support - 1] >= 0))
    assert set(data['grasp_id'][train]).isdisjoint(data['grasp_id'][valid])
    for selection in (train, valid):
        assert np.all(data['split'][rows[selection]] == data['split'][selection, None])
        assert np.all(data['episode_id'][rows[selection]] == data['episode_id'][selection, None])
    if a.clip_study:
        for h in horizons:
            if a.arm in ('clip', 'reconstruct'):
                for selection in (train, valid):
                    target_rows = rows[selection, h - 1]
                    assert np.array_equal(data['next_observations'][target_rows][:, 0],
                                          data['next_observations'][rows[selection, h - 10]][:, -1])
    # Retain raw tactile/action arrays only; never load privileged state fields.
    raw = torch.as_tensor(data['observations'], device=device)
    future = torch.as_tensor(data['next_observations'], device=device)
    actions = torch.as_tensor(data['actions'], device=device)
    if not len(train) or not len(valid):
        raise ValueError('No eligible temporal windows in train or validation')
    model = OutcomeModel('jepa_contact').to(device)
    logged = torch.sign(raw[train]) * torch.log1p(raw[train].abs())
    model.input_mean.copy_(logged.mean((0, 1)))
    model.input_std.copy_(logged.std((0, 1)).clamp_min(.1))
    force_scale = raw[train].std((0, 1)).clamp_min(.01)
    teacher = copy.deepcopy(model.encoder).eval().requires_grad_(False)
    predictor = ActionTemporalPredictor(max_horizon=support).to(device)
    # Construct identical module inventory before choosing the objective.
    decoder = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Linear(128, 48)).to(device)
    if a.clip_study:
        decoder = nn.Sequential(nn.Linear(32, 128), nn.GELU(), nn.Linear(128, 480)).to(device)
    params = list(model.encoder.parameters()) + list(predictor.parameters()) + list(decoder.parameters())
    opt = torch.optim.AdamW(params, lr=3e-4)
    sampling = np.random.default_rng(a.seed)
    masks = torch.Generator(device=device).manual_seed(20000 + a.seed)
    augmentations = torch.Generator(device=device).manual_seed(25000 + a.seed)
    shuffling = torch.Generator(device=device).manual_seed(30000 + a.seed)
    validation_ids = np.random.default_rng(40123).choice(valid, min(1024, len(valid)), replace=False)
    vrows = rows[validation_ids]
    uses_augmentation = a.arm in ('invariant', 'shuffled', 'mae')
    training_history = []

    def target_values(clean, rr, h):
        actual = model.preprocess(future[rr[:, h - 1]])
        if a.arm == 'reconstruct':
            return actual.flatten(1), endpoint(clean).flatten(1)
        if a.arm == 'mae':
            return actual[:, -1].flatten(1), clean[:, -1].flatten(1)
        with torch.no_grad():
            return teacher(actual if a.arm == 'clip' else endpoint(actual)), teacher(endpoint(clean))

    @torch.no_grad()
    def diagnostics():
        x = model.preprocess(raw[validation_ids])
        z = model.encoder(x)
        eigen = torch.linalg.eigvalsh(torch.cov(z.T).double()).clamp_min(0)
        prob = eigen / eigen.sum().clamp_min(1e-20)
        result = dict(effective_rank=float(torch.exp(-(prob * prob.clamp_min(1e-20).log()).sum())), horizons={})
        for h in horizons:
            seq = actions[vrows[:, :h]]
            target, present = target_values(x, vrows, h)
            correct = predictor(z, seq, h)
            wrong = predictor(z, seq.flip(0), h)
            if a.arm in ('mae', 'reconstruct'):
                correct, wrong = decoder(correct), decoder(wrong)
            shifted = torch.cat((x[:, h:], endpoint(x)[:, -min(h, x.shape[1]):]), dim=1)
            if a.arm == 'reconstruct':
                shifted = shifted.flatten(1)
            elif a.arm == 'mae':
                shifted = shifted[:, -1].flatten(1)
            else:
                shifted = teacher(shifted if a.arm == 'clip' else endpoint(shifted))
            mse = {name: float((value-target).square().mean()) for name, value in
                   [('correct', correct + present), ('shuffled', wrong + present),
                    ('persistence', present), ('history_shift', shifted)]}
            result['horizons'][str(h)] = dict(**mse,
                prediction_over_persistence=mse['correct']/max(mse['persistence'], 1e-12),
                shuffled_over_correct=mse['shuffled']/max(mse['correct'], 1e-12))
        return result

    for update in range(a.updates if a.arm != 'random' else 0):
        ix = sampling.choice(train, a.batch, replace=True)
        rr = rows[ix]
        original = raw[ix]
        view = augment(original, force_scale, augmentations) if uses_augmentation else original
        if a.clip_study or a.arm == 'terminal':
            mask = torch.rand((*original.shape[:-1], 1), device=device, generator=masks) > .5
            context = model.preprocess(view) * mask
        else:
            mask = contact_mask(original, masks)
            context = model.preprocess(view) * mask
        z = model.encoder(context)
        loss = regularization(z)
        clean = model.preprocess(original)
        for h in horizons:
            seq = actions[rr[:, :h]]
            if a.arm == 'shuffled':
                seq = seq[torch.randperm(len(seq), device=device, generator=shuffling)]
            predicted = predictor(z, seq, h)
            target, present = target_values(clean, rr, h)
            if a.arm in ('mae', 'reconstruct'):
                predicted = decoder(predicted)
            loss = loss + F.mse_loss(predicted + present, target) / len(horizons)
        if uses_augmentation:
            with torch.no_grad():
                target_present = teacher(clean)
            loss = loss + .25 * F.mse_loss(model.encoder(model.preprocess(view)), target_present)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 5.)
        opt.step()
        update_ema(teacher, model.encoder)
        if (update+1) % 250 == 0 or update+1 == a.updates:
            record = dict(stage='pretrain', update=update+1, loss=float(loss.detach()), diagnostics=diagnostics())
            training_history.append(record)
            print(json.dumps(record), flush=True)
    with torch.no_grad():
        latents = torch.cat([model.encoder(model.preprocess(raw[chunk])) for chunk in np.array_split(train, 20)])
        model.latent_mean.copy_(latents.mean(0))
        model.latent_std.copy_(latents.std(0).clamp_min(.1))
    torch.save(dict(kind=model.kind, model=model.state_dict(), teacher=teacher.state_dict(),
                    predictor=predictor.state_dict(), decoder=decoder.state_dict()), a.output/'encoder.pt')

    protocol = json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())
    supervision = {}
    dataset_hashes = {str(data_path.relative_to(ROOT)): digest(data_path), str(index_path.relative_to(ROOT)): digest(index_path)}

    def demonstrations(split):
        path = ROOT/f'runs/autoresearch-v1/rotation-paths/{split}/counterfactuals.npz'
        if split == 'train' and a.train_demonstrations:
            path = a.train_demonstrations.resolve()
        metadata = json.loads(path.with_name('results.json').read_text())
        assert metadata['split'] == split
        with np.load(path, allow_pickle=False) as f:
            obs, previous, length, grasp = (f[k] for k in ('prefix_observations', 'prefix_actions', 'length', 'grasp_id'))
            # Privileged future outcomes are training-only imitation labels;
            # they are never actor inputs or representation-learning targets.
            endpoint_q = f['after_quaternion'][:, 0, :, -1]
            retained = f['retained'][:, 0, :, -1]
            initial_q, candidates = f['initial_quaternion'], f['actions']
        assert set(grasp).issubset(protocol['grasp_groups'][split])
        factor = metadata.get('action_scale', .15) / .3
        labels = []
        for angle in (15., -15., 30., -30.):
            target = relative_goal(initial_q, angle)
            cost = angular_error(endpoint_q, np.broadcast_to(target[:, None], endpoint_q.shape)) + 180 * ~retained
            chosen = cost.argmin(1)
            labels.append(candidates[np.arange(len(chosen)), chosen, 0] * factor)
        dataset_hashes[str(path.relative_to(ROOT))] = digest(path)
        supervision[split] = dict(prefixes=len(length), grasps=sorted(set(map(int, grasp))))
        return dict(raw=torch.as_tensor(obs, device=device), previous=torch.as_tensor(previous*factor, device=device),
                    length=torch.as_tensor(length, device=device), targets=torch.as_tensor(np.stack(labels, 1), device=device).clamp(-1, 1),
                    grasp=grasp)

    train_demo, valid_demo = demonstrations('train'), demonstrations('validation')
    assert set(train_demo['grasp']).isdisjoint(valid_demo['grasp'])
    torch.manual_seed(10000 + a.seed)
    actor = PredictiveMemoryActor(model).to(device)
    actor.encoder.requires_grad_(False)
    encoder_before = {key: value.clone() for key, value in actor.encoder.state_dict().items()}
    policy_params = [v for v in actor.parameters() if v.requires_grad]
    policy_opt = torch.optim.Adam(policy_params, lr=3e-4)
    policy_sampling = np.random.default_rng(50000 + a.seed)
    goal_values = torch.tensor([.5, -.5, 1., -1.], device=device)
    for update in range(a.bc_updates):
        ix = torch.as_tensor(policy_sampling.integers(len(train_demo['length']), size=32), device=device)
        gi = torch.as_tensor(policy_sampling.integers(4, size=32), device=device)
        goals = torch.zeros(32, train_demo['raw'].shape[1], 3, device=device)
        goals[:, :, 1] = goal_values[gi, None]
        mean, _ = actor(train_demo['raw'][ix], train_demo['previous'][ix], goals)
        selected = mean[torch.arange(32, device=device), train_demo['length'][ix]-1]
        loss = F.smooth_l1_loss(selected, train_demo['targets'][ix, gi])
        policy_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy_params, 1.)
        policy_opt.step()
        if (update+1) % 250 == 0 or update+1 == a.bc_updates:
            record = dict(stage='policy', update=update+1, loss=float(loss.detach()))
            training_history.append(record)
            print(json.dumps(record), flush=True)
    for key, value in actor.encoder.state_dict().items():
        assert torch.equal(value, encoder_before[key]), 'Frozen representation changed during policy fitting'
    config = json.loads((ROOT/'configs/reorientation-v1.json').read_text())
    config['action_scale'] = .3
    settings = dict(actor_type='goal-free-memory', arm=a.arm, seed=a.seed, decision_interval=5,
                    action_scale=.3, physics=config, frozen_encoder=True, force_scale=force_scale.cpu().tolist(),
                    actor_inputs=['normal contact force history', 'previous self-issued command', 'requested relative goal'],
                    privileged_inputs=False, representation_updates=a.updates if a.arm != 'random' else 0,
                    bc_updates=a.bc_updates, source_hashes=source_hashes,
                    clip_study=a.clip_study, horizons=horizons, support=support)
    actor.eval()
    torch.save(dict(actor=actor.state_dict(), settings=settings), a.output/'actor.pt')
    evaluations = []
    with torch.no_grad():
        for condition in CONDITIONS:
            errors = []
            for start in range(0, len(valid_demo['length']), 32):
                stop = min(start+32, len(valid_demo['length']))
                obs = corrupt(valid_demo['raw'][start:stop], condition, force_scale)
                previous = valid_demo['previous'][start:stop]
                per_goal = []
                for gi in range(4):
                    goals = torch.zeros(stop-start, obs.shape[1], 3, device=device)
                    goals[:, :, 1] = goal_values[gi]
                    mean, _ = actor(obs, previous, goals)
                    selected = mean[torch.arange(stop-start, device=device), valid_demo['length'][start:stop]-1]
                    per_goal.append((selected-valid_demo['targets'][start:stop, gi]).square().mean(-1).cpu().numpy())
                errors.append(np.stack(per_goal, 1))
            errors = np.concatenate(errors)
            np.savez_compressed(a.output/f'imitation-{condition}.npz', error=errors, grasp_id=valid_demo['grasp'])
            evaluations.append(dict(condition=condition, action_mse=float(errors.mean()),
                per_grasp={str(g): float(errors[valid_demo['grasp'] == g].mean()) for g in np.unique(valid_demo['grasp'])}))
    result = dict(arm=a.arm, seed=a.seed, settings=settings, supervision=supervision,
        data_hashes=dataset_hashes, history=training_history, imitation_validation=evaluations,
        pretraining_parameters=sum(v.numel() for v in params), policy_parameters=sum(v.numel() for v in policy_params),
        runtime_seconds=time.monotonic()-started, test_accessed=False,
        limitations='Imitation error is an off-policy diagnostic, not physical task success or novel-task generalization.')
    (a.output/'results.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(stage='complete', arm=a.arm, seed=a.seed, seconds=result['runtime_seconds'], imitation_validation=evaluations)), flush=True)


if __name__ == '__main__':
    main()

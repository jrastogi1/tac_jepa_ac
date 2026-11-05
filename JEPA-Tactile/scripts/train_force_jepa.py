"""Train local force JEPA from random weights, then InfoNCE fusion and AC dynamics."""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    import torch
    from jepa_tactile.learning.force_jepa import ForceJEPA, GeometryMasks
    from jepa_tactile.learning.replay import Replay
    from jepa_tactile.learning.training import pretrain, train_world, replay_manifest
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output', type=Path, default=ROOT / 'runs/force-jepa-v1')
    p.add_argument('--jepa-steps', type=int, default=1000)
    p.add_argument('--fusion-steps', type=int, default=1000)
    p.add_argument('--world-steps', type=int, default=2000)
    args = p.parse_args()
    if min(args.jepa_steps, args.fusion_steps, args.world_steps) < 1:
        p.error('All stage budgets must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    if any((args.output / name).exists() for name in ('tactile.pt', 'fusion.pt', 'world.pt')):
        p.error('Choose a new run directory; existing research checkpoints are not overwritten')
    torch.set_num_threads(4)
    seed = 20261031
    torch.manual_seed(seed)
    np.random.seed(seed)
    directory = ROOT / 'data/proposal-v1'
    fusion_train = Replay(seed=seed).load(directory / 'fusion_replay', 'train')
    fusion_val = Replay(seed=seed + 1).load(directory / 'fusion_replay', 'validation')
    world_train = Replay(seed=seed).load(directory / 'replay', 'train')
    world_val = Replay(seed=seed + 1).load(directory / 'replay', 'validation')
    train_groups = {e['metadata']['split_group'] for e in world_train.episodes}
    assert not train_groups & {e['metadata']['split_group'] for e in world_val.episodes}
    assert all(e['metadata']['split_group'] in train_groups for e in fusion_train.episodes)
    architecture = dict(dim=192, heads=3, depth=4, predictor_depth=2, force_scale=2.)
    model = ForceJEPA(architecture).to(args.device)
    # Statistics exclusively from training contact views, never validation/test.
    total, squared, count = torch.zeros(3), torch.zeros(3), 0
    for e in fusion_train.episodes:
        h = torch.as_tensor(e['history'])
        x = model.context.transform_force(h).reshape(-1, 3)
        total += x.sum(0)
        squared += x.square().sum(0)
        count += len(x)
    mean = total / count
    std = (squared / count - mean.square()).clamp_min(1e-6).sqrt()
    model.context.mean.copy_(mean.to(args.device).view(1, 1, 1, 3))
    model.context.std.copy_(std.to(args.device).view(1, 1, 1, 3))
    model.update_teacher(0.)
    train_masks = GeometryMasks(seed)
    evaluation_batches = [fusion_val.contrastive(4, args.device)[0] for _ in range(4)]
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=.05)
    records = []
    started = time.monotonic()
    status = dict(stage='force_jepa', completed=False, seed=seed,
        budgets=dict(jepa=args.jepa_steps, fusion=args.fusion_steps, world=args.world_steps),
        source='random initialization; local force JEPA; no magnetic checkpoint/calibration',
        architecture=architecture)

    def write_status(**changes):
        status.update(changes)
        status['elapsed_seconds'] = time.monotonic() - started
        (args.output / 'status.json').write_text(json.dumps(status, indent=2) + '\n')

    @torch.no_grad()
    def evaluate():
        model.eval()
        masks = GeometryMasks(seed + 50)
        rows = []
        pooled, tokens = [], []
        for h in evaluation_batches:
            context, targets = masks.sample(args.device)
            target = model.teacher(h)[:, targets]
            rows.append(dict(masked_mse=float((model.predict(h, context, targets) - target).square().mean()),
                zero_context_mse=float((model.predict(torch.zeros_like(h), context, targets) - target).square().mean()),
                shuffled_context_mse=float((model.predict(h.roll(1, 0), context, targets) - target).square().mean())))
            t = model.teacher(h)
            pooled.append(t.mean(1).cpu())
            tokens.append(t.cpu())
        embeddings = torch.cat(pooled)
        centered = embeddings - embeddings.mean(0)
        singular = torch.linalg.svdvals(centered)
        prob = singular.square() / singular.square().sum().clamp_min(1e-12)
        metrics = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        metrics.update(pooled_feature_std=float(embeddings.std(0).mean()),
            same_taxel_cross_sample_std=float(torch.cat(tokens).std(0).mean()),
            pooled_effective_rank=float(torch.exp(-(prob * prob.clamp_min(1e-12).log()).sum())))
        return metrics

    write_status(initial_validation=evaluate())
    for step in range(args.jepa_steps):
        model.train()
        h, _, domain = fusion_train.contrastive(8, args.device)
        assert domain == 'force'
        context, targets = train_masks.sample(args.device)
        loss = model.loss(h, context, targets)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite force JEPA objective')
        lr = 1e-6 + (1e-4 - 1e-6) * .5 * (1 + math.cos(math.pi * step / args.jepa_steps))
        for group in optimizer.param_groups:
            group['lr'] = lr * min(1., (step + 1) / min(50, args.jepa_steps))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        momentum = .994 + .0059 * step / args.jepa_steps
        model.update_teacher(momentum)
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == args.jepa_steps:
            row = dict(step=step + 1, loss=float(loss.detach()), ema=momentum, validation=evaluate())
            records.append(row)
            (args.output / 'jepa-learning.json').write_text(json.dumps(records, indent=2) + '\n')
            write_status(step=step + 1, latest=row)
            print(json.dumps(dict(stage='force_jepa', **row)), flush=True)
    metrics = evaluate()
    if metrics['pooled_feature_std'] < 1e-5 or metrics['same_taxel_cross_sample_std'] < 1e-5:
        write_status(stage='stopped_representation_collapse', final_validation=metrics)
        raise RuntimeError('Collapsed representation; refuse to silently train downstream stages')
    provenance = dict(train=replay_manifest(fusion_train), validation=replay_manifest(fusion_val),
        random_initialization=True, magnetic_weights_used=False, seed=seed, updates=args.jepa_steps,
        normalization_source='training split only', masks='two within-patch geometric regions + two patch-stratified global masks; targets removed before attention',
        scope='Small simulation pilot; new local architecture/objective adaptation, not published checkpoint reproduction')
    torch.save(dict(format='force-jepa-v1', domain='force', architecture=architecture,
        teacher=model.teacher.state_dict(), context=model.context.state_dict(),
        predictor=model.predictor.state_dict(), mask=model.mask.detach(), pred_position=model.pred_position.detach(),
        pred_norm=model.pred_norm.state_dict(), optimizer=optimizer.state_dict(),
        training_provenance=provenance, validation=metrics), args.output / 'tactile.pt')
    del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cfg = json.loads((ROOT / 'configs/pipeline-force-development.json').read_text())
    cfg['model']['encoder_mode'] = 'force_jepa'
    cfg['model']['force_jepa_checkpoint'] = str((args.output / 'tactile.pt').resolve().relative_to(ROOT.resolve()))
    cfg['training']['seed'] = seed
    config_path = args.output / 'config.json'
    config_path.write_text(json.dumps(cfg, indent=2) + '\n')
    write_status(stage='fusion', final_jepa_validation=metrics)
    pretrain(cfg, fusion_train, args.fusion_steps, args.device, args.output / 'fusion.pt')
    write_status(stage='dynamics')
    train_world(cfg, world_train, args.output / 'fusion.pt', args.world_steps, args.device,
                args.output / 'world.pt', world_val)
    write_status(stage='offline_training_complete', completed=True)


if __name__ == '__main__':
    main()

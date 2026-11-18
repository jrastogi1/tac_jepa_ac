"""Held-out prediction, persistence and paired input/action ablations; no updates."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import numpy as np
    import torch
    from jepa_tactile.learning.replay import Replay
    from jepa_tactile.learning.training import load_checkpoint, encode_batch
    from jepa_tactile.learning.world_model import normalize_q
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=ROOT / 'runs/force-jepa-v1')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--batches', type=int, default=32)
    p.add_argument('--horizon', type=int)
    p.add_argument('--extra-replay', type=Path)
    p.add_argument('--report',type=Path)
    p.add_argument('--skip-fusion-check',action='store_true')
    p.add_argument('--no-status',action='store_true')
    args = p.parse_args()
    status_path = args.run / 'status.json'
    if status_path.exists()and not args.no_status:
        status = json.loads(status_path.read_text())
        status.update(stage='heldout_prediction', completed=False)
        status_path.write_text(json.dumps(status, indent=2) + '\n')
    torch.set_num_threads(4)
    torch.manual_seed(20261031)
    ckpt, representation, model = load_checkpoint(args.run / 'world.pt', args.device, require_world=True)
    representation.eval().requires_grad_(False)
    model.eval().requires_grad_(False)
    report = dict(model='force_jepa', trained_steps=ckpt['steps'],
        scope='Paired held-out window errors; not evidence of successful manipulation', splits={})
    sets=[('validation',ROOT/'data/proposal-v1/replay','validation'),('unseen_objects',ROOT/'data/proposal-v1/test_objects','all')]
    if args.extra_replay is not None:sets.append(('progress_validation',args.extra_replay,'validation'))
    for subset,directory,split in sets:
        replay = Replay(seed=1042).load(directory,split)
        horizon=args.horizon or ckpt['config']['training']['horizon']
        if not any(len(e['actions'])>=horizon for e in replay.episodes):
            report['splits'][subset]={'skipped':'No eligible complete windows'};continue
        contrastive = (Replay(seed=1043).load(ROOT / 'data/proposal-v1/fusion_replay', 'validation')
                       if subset == 'validation' else Replay(seed=1043).load(ROOT / 'data/proposal-v1/test_objects', 'all'))
        fusion_losses = {'normal': [], 'zero_tactile': []}
        devices = [torch.device(args.device).index or 0] if args.device.startswith('cuda') else []
        with torch.inference_mode():
            for i in range(0 if args.skip_fusion_check or subset=='progress_validation' else 8):
                h, proprio, domain = contrastive.contrastive(4, args.device)
                for mode in fusion_losses:
                    # Pair the exact same augmentation randomness across ablations.
                    with torch.random.fork_rng(devices=devices):
                        torch.manual_seed(1044 + i)
                        inputs = h if mode == 'normal' else torch.zeros_like(h)
                        fusion_losses[mode].append(float(representation.info_nce(inputs, proprio, domain)))
        rows = {k: [] for k in ('normal', 'zero_tactile', 'zero_proprio_representation', 'shuffled_actions', 'persistence')}
        sensitivity = []
        observable_rows = {'normal': [], 'persistence': []}
        with torch.inference_mode():
            for _ in range(args.batches):
                batch = replay.sample(4, horizon, args.device)
                target = encode_batch(representation, batch)
                q = normalize_q(batch['proprio'][..., :22], batch['bounds'][:, None])
                z = target['z']
                for mode in rows:
                    if mode == 'persistence':
                        tf = z[:, :-1]
                        ar = z[:, :1].expand_as(z[:, 1:])
                        observed_prediction=batch['proprio'][:,:1].expand_as(batch['proprio'][:,1:])
                    else:
                        context_z = z
                        actions = batch['actions']
                        if mode in ('zero_tactile', 'zero_proprio_representation'):
                            ablated = dict(batch)
                            key = 'history' if mode == 'zero_tactile' else 'proprio'
                            ablated[key] = torch.zeros_like(batch[key])
                            context_z = encode_batch(representation, ablated)['z']
                            if mode == 'zero_tactile':
                                sensitivity.append(float((context_z - z).abs().mean()))
                        if mode == 'shuffled_actions':
                            actions = actions.roll(1, 0)
                        tf = model.predict(context_z[:, :-1], actions, q[:, :-1])
                        rollout = model.rollout(context_z[:, 0], q[:, 0], actions, batch['bounds'],initial_proprio=batch['proprio'][:,0])
                        ar = rollout['z']
                        observed_prediction=rollout['proprio']
                    if mode in observable_rows:
                        actual=batch['proprio'][:,1:]
                        position=(observed_prediction[...,44:47]-actual[...,44:47]).norm(dim=-1)
                        joints=(observed_prediction[...,:22]-actual[...,:22]).abs().mean(-1)
                        observable_rows[mode].append((position.mean(0).cpu().numpy(),joints.mean(0).cpu().numpy()))
                    tf_error = (tf - z[:, 1:]).abs().mean(dim=(0, 2)).cpu().numpy()
                    ar_error = (ar - z[:, 1:]).abs().mean(dim=(0, 2)).cpu().numpy()
                    rows[mode].append((tf_error, ar_error))
        metrics = {}
        for mode, records in rows.items():
            a = np.asarray(records)
            metrics[mode] = dict(teacher_forced_l1_by_horizon=a[:, 0].mean(0).tolist(),
                                autoregressive_l1_by_horizon=a[:, 1].mean(0).tolist(),
                                one_step_l1=float(a[:, 0, 0].mean()),
                                multistep_l1=float(a[:, 1].mean()))
        report['splits'][subset] = dict(episodes=len(replay.episodes), window_batches=args.batches,
            horizon=horizon,
            fusion_info_nce={k: float(np.mean(v))if v else None for k, v in fusion_losses.items()},
            fusion_zero_tactile_error_delta=float(np.mean(fusion_losses['zero_tactile']) - np.mean(fusion_losses['normal']))if fusion_losses['normal']else None,
            tactile_ablation_latent_l1=float(np.mean(sensitivity)), errors=metrics,
            observable_errors={mode:dict(palm_position_l2_m_by_horizon=np.asarray(values)[:,0].mean(0).tolist(),
                joint_mae_rad_by_horizon=np.asarray(values)[:,1].mean(0).tolist())for mode,values in observable_rows.items()},
            zero_tactile_multistep_delta=metrics['zero_tactile']['multistep_l1'] - metrics['normal']['multistep_l1'],
            shuffled_action_multistep_delta=metrics['shuffled_actions']['multistep_l1'] - metrics['normal']['multistep_l1'],
            interpretation='Positive error deltas support use of that input; input sensitivity alone does not show task relevance. Proprioception ablation changes representation input only; predictor joint-state conditioning remains observed.')
    (args.report or args.run / 'heldout-prediction.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()

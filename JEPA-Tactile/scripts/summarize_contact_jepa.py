"""Report every arm and paired seed/grasp generalization contrasts, without selection."""
import argparse
import json
from pathlib import Path
import numpy as np

ARMS = ('terminal', 'contact', 'invariant', 'shuffled', 'mae', 'random')
CONDITIONS = ('clean', 'gain_1.4', 'dead_middle', 'delay_2', 'noise_0.02')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('runs/contact-jepa-v1'))
    p.add_argument('--report', type=Path, default=Path('docs/contact-jepa-results.md'))
    p.add_argument('--online', action='store_true', help='Read four-arm frozen-encoder PPO histories instead of imitation results')
    a = p.parse_args()
    arms = ('terminal', 'contact', 'mae', 'random') if a.online else ARMS
    physical, imitation, missing = {}, {}, []
    for seed in (1, 2, 3):
        for arm in arms:
            path = a.root/f'seed-{seed}/{arm}'/('history.json' if a.online else 'results.json')
            if path.exists():
                report = json.loads(path.read_text())
                if a.online:
                    if report[-1]['iteration'] == 100:
                        imitation[seed, arm] = report
                else:
                    assert report['test_accessed'] is False
                    imitation[seed, arm] = report
            else:
                missing.append(str(path))
        path = a.root/f'seed-{seed}/physical/results.json'
        if path.exists():
            report = json.loads(path.read_text())
            assert report['test_accessed'] is False
            for row in report['rows']:
                if not row['repeat']:
                    physical[seed, row['arm'], row['condition']] = row

    lines = ['# Contact-JEPA generalization results', '',
        f'Fixed final checkpoints; three declared training seeds, {len(arms)} arms. All entries are development results on reused validation grasps. Locked test examples were excluded from fitting, normalization, evaluation and selection.', '',
        f'Completed policy fits: {len(imitation)}/{len(arms)*3}. Completed physical arm/condition evaluations: {len(physical)}/{len(arms)*15}.', '',
        '## Continuous physical success', '',
        '| Arm | Seeds | Clean | Gain 1.4 | Dead middle finger | Delay 2 | Noise 0.02 | Shift mean |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm in arms:
        seeds = [s for s in (1, 2, 3) if all((s, arm, c) in physical for c in CONDITIONS)]
        if seeds:
            values = [np.mean([physical[s, arm, c]['success'] for s in seeds]) for c in CONDITIONS]
            lines.append(f'| {arm} | {len(seeds)} | ' + ' | '.join(f'{v:.1%}' for v in values + [np.mean(values[1:])]) + ' |')
    lines += ['', '## Paired physical contrasts', '',
        'Percentage-point differences in mean success across the four sensor shifts. Intervals resample training seeds and grasp clusters independently (10,000 crossed bootstrap draws); only three seeds and ten reused grasps limit interpretation.', '',
        '| Contrast | Seeds | Difference pp | Bootstrap 95% interval pp |',
        '|---|---:|---:|---:|']
    contrasts = []
    for treatment, control in [('terminal', 'mae'), ('terminal', 'random'), ('contact', 'terminal'), ('contact', 'mae'), ('contact', 'random'), ('invariant', 'terminal'), ('invariant', 'mae'), ('invariant', 'random'), ('invariant', 'shuffled')]:
        seeds = [s for s in (1, 2, 3) if all((s, arm, c) in physical for arm in (treatment, control) for c in CONDITIONS)]
        if not seeds:
            continue
        grasps = sorted(set(physical[seeds[0], treatment, 'clean']['per_grasp']))
        delta = np.asarray([[np.mean([physical[s, treatment, c]['per_grasp'][g]['success'] - physical[s, control, c]['per_grasp'][g]['success'] for c in CONDITIONS[1:]]) for g in grasps] for s in seeds])
        rng = np.random.default_rng(63001)
        si = rng.integers(len(seeds), size=(10000, len(seeds)))
        gi = rng.integers(len(grasps), size=(10000, len(grasps)))
        bootstrap = delta[si[:, :, None], gi[:, None, :]].mean((1, 2)) * 100
        low, high = np.percentile(bootstrap, [2.5, 97.5])
        contrast = dict(treatment=treatment, control=control, seeds=seeds, difference_pp=float(delta.mean()*100),
                        interval_pp=[float(low), float(high)], per_seed_pp=(delta.mean(1)*100).tolist())
        contrasts.append(contrast)
        lines.append(f'| {treatment} − {control} | {len(seeds)} | {delta.mean()*100:+.2f} | [{low:+.2f}, {high:+.2f}] |')
    if not a.online:
        lines += ['', '## Off-policy imitation diagnostics', '',
            'Mean action MSE under teacher-history prefixes. This is not continuous control success.', '',
            '| Arm | Seeds | Clean MSE | Mean sensor-shift MSE |', '|---|---:|---:|---:|']
        for arm in arms:
            reports = [imitation[s, arm] for s in (1, 2, 3) if (s, arm) in imitation]
            if reports:
                clean = np.mean([r['imitation_validation'][0]['action_mse'] for r in reports])
                shifted = np.mean([x['action_mse'] for r in reports for x in r['imitation_validation'][1:]])
                lines.append(f'| {arm} | {len(reports)} | {clean:.5f} | {shifted:.5f} |')
        lines += ['', '## Predictor diagnostics', '',
            'Final five-step diagnostics averaged over seeds, within each model’s own target space. Ratios across latent and raw target spaces are not a ranking of representation quality.', '',
            '| Arm | Prediction / persistence | Shuffled / correct action error | Latent effective rank |',
            '|---|---:|---:|---:|']
        for arm in arms:
            reports = [imitation[s, arm] for s in (1, 2, 3) if (s, arm) in imitation]
            diagnostics = [[r for r in report['history'] if r['stage'] == 'pretrain'] for report in reports]
            diagnostics = [history[-1]['diagnostics'] for history in diagnostics if history]
            if diagnostics:
                ratio = np.mean([d['horizons']['5']['prediction_over_persistence'] for d in diagnostics])
                action = np.mean([d['horizons']['5']['shuffled_over_correct'] for d in diagnostics])
                rank = np.mean([d['effective_rank'] for d in diagnostics])
                lines.append(f'| {arm} | {ratio:.3f} | {action:.3f} | {rank:.2f} |')
        lines += ['', 'All arms share encoder and policy architecture/budgets. The predictive-reconstruction control additionally trains a 32→128→48 raw-signal decoder; JEPA has no such decoder loss. The allocated parameter inventory in run metadata includes this module in every arm, but its gradients are active only for reconstruction. Random features receive zero effective pretraining updates.', '']
    else:
        lines += ['', 'Each final policy received 100 PPO iterations / 640,000 additional transitions, with the pretrained encoder frozen, no online JEPA auxiliary, and common training-only imitation anchor. Encoder state is checked unchanged at every saved checkpoint. These are final iteration-100 checkpoints, not validation-selected best checkpoints.', '']
    lines += ['', '## Solver variation and deployment-input audit', '']
    for seed in (1, 2, 3):
        path = a.root/f'seed-{seed}/physical/results.json'
        if path.exists():
            report = json.loads(path.read_text())
            original = [r for r in report['rows'] if r['arm'] == 'terminal' and r['condition'] == 'clean' and not r['repeat']]
            repeats = [r for r in report['rows'] if r['repeat']]
            maximum = max(r['action_replay_max_error'] for r in report['rows'])
            if original and repeats:
                lines.append(f"Seed {seed}: clean reference {original[0]['success']:.1%}, repeat {repeats[0]['success']:.1%}; maximum action reconstruction error from permitted inputs {maximum:.2g}.")
    lines += ['', '## Interpretation', '',
        'The candidate deployment policy uses a JEPA encoder and only tactile histories, self-issued commands, and the requested goal. Privileged teacher labels are training-only and common to every arm. Random and predictive-reconstruction arms are research controls.', '',
        'Low imitation error or latent loss alone cannot establish JEPA superiority. A sensor-shift advantage would apply to these measured conditions; novel-object, friction, cross-task and real-robot generalization remain untested. There is no evidence of universal JEPA superiority from this cycle.', '']
    if a.online:
        lines[-2] = 'The original JEPA has a small mean advantage over predictive reconstruction under sensor shifts; its paired bootstrap interval includes zero. This does not establish a reliable JEPA-over-reconstruction advantage. Physical friction shifts are reported separately in [contact-jepa-friction-results.md](contact-jepa-friction-results.md). Novel-object, cross-task and real-robot transfer remain untested.'
        if (a.report.parent/'contact-jepa-figures/generalization.png').exists():
            lines += ['![Mean success and individual training seeds](contact-jepa-figures/generalization.png)', '']
    if missing:
        lines += ['Missing training results:', ''] + [f'- `{path}`' for path in missing] + ['']
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text('\n'.join(lines))
    json_path = a.report.with_suffix('.json')
    json_path.write_text(json.dumps(dict(completed_policies=len(imitation), completed_physical=len(physical), missing=missing,
        physical=list(physical.values()), contrasts=contrasts), indent=2)+'\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

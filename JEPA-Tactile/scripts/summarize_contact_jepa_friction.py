"""Summarize the prospectively declared two-direction physical friction shift."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ('terminal', 'contact', 'mae', 'random')
rows = {}
initial = {}
complete = []
for seed in (1, 2, 3):
    for friction in ('0.6', '1.4'):
        path = ROOT/f'runs/contact-jepa-online-v1/seed-{seed}/friction-{friction}/results.json'
        if not path.exists():
            continue
        report = json.loads(path.read_text())
        initial[seed, friction] = report['initial_two_contact_fraction']
        for row in report['rows']:
            if not row['repeat']:
                rows[seed, friction, row['arm']] = dict(row, friction=float(friction))
for seed in (1, 2, 3):
    if all((seed, friction, arm) in rows for friction in ('0.6', '1.4') for arm in ARMS):
        complete.append(seed)
lines = ['# Contact-JEPA physical friction generalization', '',
    'Training friction is 1.0. Both test directions were declared before evaluation; no further training or checkpoint selection. These are reused validation grasp clusters, not new objects or tasks.', '',
    f'Complete seeds: {len(complete)}/3. Main policy/friction evaluations: {len(rows)}/24.', '',
    '| Arm | Nominal friction 1.0 | Friction 0.6 | Friction 1.4 | Shift mean |',
    '|---|---:|---:|---:|---:|']
summary = []
if complete:
    for arm in ARMS:
        nominal = []
        for seed in complete:
            r = json.loads((ROOT/f'runs/contact-jepa-online-v1/seed-{seed}/physical/results.json').read_text())
            nominal.append(next(x['success'] for x in r['rows'] if x['arm'] == arm and x['condition'] == 'clean' and not x['repeat']))
        low = np.mean([rows[s, '0.6', arm]['success'] for s in complete])
        high = np.mean([rows[s, '1.4', arm]['success'] for s in complete])
        record = dict(arm=arm, nominal=float(np.mean(nominal)), friction06=float(low), friction14=float(high), mean=float((low+high)/2))
        summary.append(record)
        lines.append(f"| {arm} | {record['nominal']:.1%} | {low:.1%} | {high:.1%} | {(low+high)/2:.1%} |")
lines += ['', '## Paired differences under friction shifts', '',
    'Crossed bootstrap over seeds and grasp clusters, 10,000 draws. Three training seeds limit precision.', '',
    '| Contrast | Difference pp | Bootstrap 95% interval pp | Per-seed difference pp |', '|---|---:|---:|---|']
contrasts = []
if complete:
    grasps = sorted(rows[complete[0], '0.6', 'contact']['per_grasp'])
    for treatment, control in [('terminal', 'mae'), ('terminal', 'random'), ('contact', 'terminal'), ('contact', 'mae'), ('contact', 'random')]:
        delta = np.asarray([[np.mean([rows[s, f, treatment]['per_grasp'][g]['success'] - rows[s, f, control]['per_grasp'][g]['success'] for f in ('0.6', '1.4')]) for g in grasps] for s in complete])
        rng = np.random.default_rng(64001)
        si = rng.integers(len(complete), size=(10000, len(complete)))
        gi = rng.integers(len(grasps), size=(10000, len(grasps)))
        distribution = delta[si[:, :, None], gi[:, None, :]].mean((1, 2))*100
        low, high = np.percentile(distribution, [2.5, 97.5])
        each = (delta.mean(1)*100).tolist()
        contrasts.append(dict(treatment=treatment, control=control, difference_pp=float(delta.mean()*100), interval_pp=[float(low), float(high)], per_seed_pp=each))
        lines.append(f'| {treatment} − {control} | {delta.mean()*100:+.2f} | [{low:+.2f}, {high:+.2f}] | '+', '.join(f'{v:+.2f}' for v in each)+' |')
lines += ['', '## Reset and repeat diagnostics', '']
for (seed, friction), fraction in sorted(initial.items()):
    path = ROOT/f'runs/contact-jepa-online-v1/seed-{seed}/friction-{friction}/results.json'
    report = json.loads(path.read_text())
    baseline = [r['success'] for r in report['rows'] if r['arm'] == 'terminal' and not r['repeat']]
    repeat = [r['success'] for r in report['rows'] if r['repeat']]
    text = f'Seed {seed}, friction {friction}: initially >=2 contacting fingers in {fraction:.1%} of episodes.'
    if baseline and repeat:
        text += f' Reference success {baseline[0]:.1%}, repeat {repeat[0]:.1%}.'
    lines.append(text)
lines += ['', 'No episodes were filtered by initial contact. All policies use matched measured resets within a friction condition; hidden solver caches cannot be restored exactly. JEPA deployment candidates are tactile-only; reconstruction/random actors are research controls. Positive differences here would establish evidence only for these friction shifts, not general superiority.', '']
path = ROOT/'docs/contact-jepa-friction-results.md'
path.write_text('\n'.join(lines))
path.with_suffix('.json').write_text(json.dumps(dict(complete_seeds=complete, summary=summary, contrasts=contrasts, rows=list(rows.values())), indent=2)+'\n')
print('\n'.join(lines))

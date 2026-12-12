"""Audit the preserved stock and precision artifacts before new experiments finish."""
import json
from pathlib import Path
import sys

import numpy as np

BASE = Path('runs/precision-stock-production-20261124')
LOG = BASE/'segment-20000/training.jsonl'


def main(root):
    records = [json.loads(line) for line in LOG.read_text().splitlines()[-250:]]
    train = np.mean([r['reward/action'] for r in records])
    stock = []
    for p in sorted(BASE.glob('eval-*/evaluation.json')):
        d = json.loads(p.read_text())
        if d['protocol']=='native':
            continue
        failures = [r for r in d['episodes'] if not r['terminal']]
        groups = {}
        for r in failures:
            categories = []
            if r['drop']:
                categories.append('drop-after-entry' if r['first_reach_tick'] else 'drop-before-entry')
            if r['first_reach_tick'] is None:
                categories.append('no-entry')
            else:
                if r['first_reach_tick']>d['ticks']-30:
                    categories.append('late-entry')
                if r['longest_dwell']<30:
                    categories.append('short-dwell')
            if 5<r['final_error']<=10:
                categories.append('small-terminal-error')
            for c in categories or ['unknown']:
                groups[c] = groups.get(c,0)+1
        stock.append(dict(source=str(p),n=len(d['episodes']),failures=len(failures),labels=groups))
    p = BASE/'eval-fixed-20000/joint-traces.npz'
    with np.load(p) as f:
        act,clipped,command,applied,position,velocity,tracking = f['values'][f['active']].transpose(1,0,2)
    np.testing.assert_allclose(act.clip(-1,1),clipped,atol=3e-6)
    np.testing.assert_allclose(command,applied,atol=3e-6)
    c = .0002
    result = dict(source=str(p),training_last_250_action_penalty=float(train),
                  implied_training_rms=float(np.sqrt(-train/(16*c))),
                  bounded_16d_max_penalty=16*c,
                  training_last_250_mean_policy_std=float(np.mean([r['action_std'] for r in records])),
                  deterministic_evaluation_raw_rms=float(np.sqrt(np.mean(act**2))),
                  deterministic_evaluation_raw_penalty=float(-c*np.mean(np.sum(act**2,axis=-1))),
                  deterministic_evaluation_clipped_penalty=float(-c*np.mean(np.sum(clipped**2,axis=-1))),
                  deterministic_evaluation_outside_normalized_bounds=float(np.mean(np.abs(act)>1)),
                  action_pipeline='The environment stores raw action. Stock actuator applies affine targets and clips to physical limits. The training reward sums squared raw action over joints, then logs the mean across decisions and environments.',
                  legacy_failures=stock)
    (root/'reference-audit.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))

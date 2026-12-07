"""Audit historical estimator optimizer state and identify missing counters."""
import argparse
import json
from pathlib import Path

import torch


def main(source, output):
    results = {}
    for train in sorted(source.glob('*/training.jsonl')):
        ckpt = train.with_name('latest.pt')
        if not ckpt.is_file() or train.parent.name not in ('E0', 'E1', 'E2', 'E3', 'E5', 'E9'):
            continue
        logs = [json.loads(line) for line in train.read_text().splitlines()]
        state = torch.load(ckpt, map_location='cpu', weights_only=True)
        opt = state.get('belief_optimizer', {})
        steps = sorted(set(int(v['step']) for v in opt.get('state', {}).values() if 'step' in v))
        updates = state.get('update', logs[-1]['updates'])
        last = next(r for r in reversed(logs) if r.get('updates') == updates)
        supervised = len({r['updates'] for r in logs if r['updates'] <= updates and r.get('state_loss') is not None})
        results[train.parent.name] = dict(checkpoint=str(ckpt), ppo_updates=updates,
                                         environment_decisions=last['decisions'],
                                         logged_estimator_loss_updates=supervised,
                                         estimator_adam_step_values=steps,
                                         valid_predictions=None)
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(results, indent=2) + '\n')
    tmp.replace(output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    main(a.source, a.output)

"""Record immutable source identities and the completed reproduction panels."""
import hashlib
import json
from pathlib import Path


ROOT = Path('runs/tactile-literature-followup')
SOURCES = {
    'r87': Path('runs/tactile-tracking-followup/relative-encoding/quat/step-000191.pt'),
    'precision_ppo_25000': Path('runs/precision-ppo-followup-20261126/continuation/training/checkpoints/update-25000.pt'),
}


def read(path):
    return json.loads(path.read_text())


def main():
    references = {}
    for name, path in SOURCES.items():
        with path.open('rb') as checkpoint:
            digest = hashlib.file_digest(checkpoint, 'sha256').hexdigest()
        references[name] = dict(checkpoint=str(path), sha256=digest)
    panels = {}
    for count in (352, 528):
        path = ROOT / f'reproduce-ppo-{count}' / 'evaluation.json'
        data = read(path)
        result = data['horizons'][str(data['ticks'])]
        assert result['n'] == count
        panels[path.parent.name] = dict(result, ticks=data['ticks'], seed=data['seed'], source=str(path))
        panels[path.parent.name].pop('by_angle', None)
    for count in (256, 512):
        paths = [ROOT / 'reproduce-r87' / f'shard-{k:03d}' / 'complete.json' for k in range(count // 128)]
        shards = [read(path) for path in paths]
        totals = {key: sum(r['summary'][key] for r in shards) for key in ('n', 'terminal', 'strict', 'drops')}
        assert totals['n'] == count
        panels[f'reproduce-r87-{count}'] = dict(totals, ticks=shards[0]['ticks'],
                                                seeds=[r['seed'] for r in shards], sources=list(map(str, paths)))
    root = ROOT / 'reference-manifest.json'
    pending = root.with_suffix('.tmp')
    pending.write_text(json.dumps(dict(sources=references, panels=panels), indent=2) + '\n')
    pending.replace(root)
    return panels


if __name__ == '__main__':
    print(json.dumps(main(), indent=2))

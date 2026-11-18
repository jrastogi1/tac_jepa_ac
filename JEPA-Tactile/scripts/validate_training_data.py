"""Read-only loader and force-native forward checks on collected training data."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--directory', type=Path, default=ROOT / 'data/proposal-v1')
args = p.parse_args()

import torch
from jepa_tactile.learning.replay import Replay
from jepa_tactile.learning.representation import Representation

torch.set_num_threads(2)
torch.manual_seed(0)
cfg = json.loads((ROOT / 'configs/pipeline-force-development.json').read_text())
manifest = json.loads((args.directory / 'manifest.json').read_text())
assert manifest['complete'], 'Full collection must pass audit first'
held_out = set(json.loads((ROOT / 'configs/data-collection-v1.json').read_text())['test_objects'])
representation = Representation(cfg['model']).eval().requires_grad_(False)
report = dict(domain='force', model='force_native', training_performed=False,
              magnetic_calibration_available=False, splits={})
groups = {}
for subset in ('train', 'validation'):
    replay = Replay().load(args.directory / 'replay', subset)
    groups[subset] = {e['metadata']['split_group'] for e in replay.episodes}
    assert not any(e['metadata']['object_id'] in held_out for e in replay.episodes)
    batch = replay.sample(4, cfg['training']['horizon'])
    assert batch['domain'] == 'force'
    assert tuple(batch['actions'].shape) == (4, 4, 22)
    assert tuple(batch['history'].shape) == (4, 5, 10, 368, 3)
    assert all(torch.isfinite(v).all() for v in batch.values() if torch.is_tensor(v))
    record = dict(dynamics_episodes=len(replay.episodes), dynamics_batch_shape=list(batch['actions'].shape))
    try:
        fusion = Replay().load(args.directory / 'fusion_replay', subset)
    except ValueError:
        if subset == 'train':
            raise
        record['fusion_warning'] = 'No contact-rich validation episodes'
    else:
        parent_ids = {e['metadata']['episode_id'] for e in replay.episodes}
        assert all(e['metadata']['source_episode_id'] in parent_ids for e in fusion.episodes)
        assert all(e['metadata']['split_group'] in groups[subset] for e in fusion.episodes)
        assert all(e['contact'].max() > .5 for e in fusion.episodes)
        count = min(4, len({e['metadata']['split_group'] for e in fusion.episodes}))
        if subset == 'train':
            assert count == 4, 'Need four independent contact groups for configured InfoNCE batch'
        h, proprio, domain = fusion.contrastive(count)
        with torch.inference_mode():
            result = representation(h, proprio, domain)
        assert all(torch.isfinite(v).all() for v in result.values())
        record.update(fusion_episodes=len(fusion.episodes), latent_shape=list(result['z'].shape))
    report['splits'][subset] = record
assert not groups['train'] & groups['validation'], 'Reset group leakage'
test = Replay().load(args.directory / 'test_objects', 'all')
assert all(e['metadata']['object_id'] in held_out for e in test.episodes)
assert not {e['metadata']['split_group'] for e in test.episodes} & (groups['train'] | groups['validation'])
report['held_out_object_episodes'] = len(test.episodes)
(args.directory / 'training-readiness.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))

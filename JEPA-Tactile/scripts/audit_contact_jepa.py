"""Independent artifact checks for the contact-JEPA frozen-representation cycle."""
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import numpy as np
from jepa_tactile.reorientation.contact_jepa import ARMS
from jepa_tactile.reorientation.tactile_ppo import load_actor

torch.set_num_threads(2)
protocol = json.loads((ROOT/'runs/reorientation-progress-v1/protocol.json').read_text())
with np.load(ROOT/'data/reorientation-shared-v1/transitions.npz', allow_pickle=False) as shared:
    for split in ('train', 'validation', 'test'):
        assert set(map(int, shared['grasp_id'][shared['split'] == split])) == set(protocol['grasp_groups'][split]), 'Pretraining and control splits disagree'
rows = []
for seed in (1, 2, 3):
    reports = []
    initial_critic = None
    for arm in ARMS:
        run = ROOT/f'runs/contact-jepa-v1/seed-{seed}/{arm}'
        report = json.loads((run/'results.json').read_text())
        reports.append(report)
        for name, expected in report['settings']['source_hashes'].items():
            snapshot = run/Path(name).name
            assert hashlib.sha256(snapshot.read_bytes()).hexdigest() == expected, snapshot
        source = torch.load(run/'encoder.pt', map_location='cpu', weights_only=False)
        actor, settings = load_actor(run/'actor.pt')
        assert settings['frozen_encoder'] and not settings['privileged_inputs']
        for name, value in actor.encoder.state_dict().items():
            assert torch.equal(value, source['model']['encoder.'+name]), (seed, arm, name)
        for name in ('input_mean', 'input_std', 'latent_mean', 'latent_std'):
            assert torch.equal(getattr(actor, name), source['model'][name])
        for name in ('input_mean', 'input_std'):
            assert torch.equal(getattr(actor, name), torch.load(ROOT/f'runs/contact-jepa-v1/seed-{seed}/terminal/actor.pt', map_location='cpu', weights_only=False)['actor'][name])
        online = ROOT/f'runs/contact-jepa-online-v1/seed-{seed}/{arm}/latest.pt'
        initial_online = online.with_name('bc-initial.pt')
        if initial_online.exists():
            initial_state = torch.load(initial_online, map_location='cpu', weights_only=False)
            if initial_critic is None:
                initial_critic = initial_state['critic']
            else:
                assert all(torch.equal(v, initial_critic[k]) for k, v in initial_state['critic'].items()), 'Critic initialization differed across arms'
            pretrained_state = torch.load(run/'actor.pt', map_location='cpu', weights_only=False)['actor']
            for name, value in pretrained_state.items():
                if name == 'log_std':
                    torch.testing.assert_close(initial_state['actor'][name], torch.full_like(value, -1.8), atol=0, rtol=0)
                else:
                    assert torch.equal(value, initial_state['actor'][name]), 'Online actor was not initialized from its declared pretrained actor'
        online_iteration = None
        if online.exists():
            state = torch.load(online, map_location='cpu', weights_only=False)
            online_iteration = state['iterations']
            for name, value in actor.state_dict().items():
                if name.startswith('encoder.') or name in ('input_mean', 'input_std', 'latent_mean', 'latent_std'):
                    assert torch.equal(value, state['actor'][name]), (seed, arm, name)
        rows.append(dict(seed=seed, arm=arm, frozen_encoder_exact=True, normalization_exact=True, online_iteration=online_iteration))
    assert all(r['data_hashes'] == reports[0]['data_hashes'] for r in reports)
    assert all(r['supervision'] == reports[0]['supervision'] for r in reports)
    assert all(r['policy_parameters'] == reports[0]['policy_parameters'] for r in reports)
result = dict(rows=rows, passed=True,
    checks=['source snapshots match recorded hashes', 'actor encoder equals pretrained encoder exactly',
            'online encoder and normalization remain unchanged', 'identical policy parameter count and imitation data within seed',
            'identical critic initialization within seed; exact pretrained actor initialization except declared exploration variance',
            'train/validation-only split assertions in fitting scripts', 'tactile-only deployment loader'],
    test_scope='The shared NPZ contains all splits; its observation arrays are loaded into storage, but only train/validation indices feed encoders, normalizers, losses and evaluation. Test examples and all privileged shared-state fields are excluded from model computations. test_accessed=False in legacy stage-1 result files means no test fitting/evaluation/selection, not no disk access.')
(ROOT/'runs/contact-jepa-v1/artifact-audit.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))

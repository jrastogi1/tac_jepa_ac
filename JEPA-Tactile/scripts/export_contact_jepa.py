"""Export final JEPA actors without training critics, predictors, or optimizer."""
import hashlib
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from jepa_tactile.reorientation.tactile_ppo import load_actor

torch.set_num_threads(2)
root = ROOT/'runs/contact-jepa-online-v1'
output = root/'deployment'
output.mkdir(parents=True, exist_ok=True)
entries = []
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(65001)
    raw = torch.randn(3, 8, 10, 16, 3)
    commands = torch.randn(3, 8, 4).clamp(-1, 1)
    goal = torch.randn(3, 8, 3)
    for seed in (1, 2, 3):
        for arm in ('terminal', 'contact'):
            source = root/f'seed-{seed}/{arm}/latest.pt'
            if not source.exists():
                continue
            saved = torch.load(source, map_location='cpu', weights_only=False)
            if saved['iterations'] != 100:
                continue
            settings = saved['settings']
            assert settings['arm'] == arm
            assert settings['frozen_encoder'] and settings['privileged_inputs'] is False
            assert settings['pretraining_origin']['arm'] in ('terminal', 'contact')
            destination = output/f'seed-{seed}-{arm}.pt'
            if not destination.exists():
                torch.save(dict(actor=saved['actor'], settings=settings,
                    deployment=dict(candidate=True, promoted=False, encoder_objective='action-conditioned EMA JEPA',
                        inputs=['tactile history', 'previous self-issued command', 'requested relative goal'],
                        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        note='Fixed final experimental checkpoint, not a demonstrated generalization winner')), destination)
            before, _ = load_actor(source)
            after, _ = load_actor(destination)
            with torch.no_grad():
                expected, _ = before(raw, commands, goal)
                actual, _ = after(raw, commands, goal)
                torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            fields = set(torch.load(destination, map_location='cpu', weights_only=False))
            assert fields == {'actor', 'settings', 'deployment'}
            entries.append(dict(seed=seed, arm=arm, path=str(destination.relative_to(ROOT)),
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest(), inference_roundtrip_exact=True,
                privileged_actor_inputs=False, promoted=False))
(output/'manifest.json').write_text(json.dumps(dict(actors=entries, final_iterations=100,
    status='Unpromoted experimental JEPA actors. Existing historical deployment/best policies are unchanged.'), indent=2)+'\n')
print(json.dumps(dict(exported=len(entries), manifest=str(output/'manifest.json')), indent=2))

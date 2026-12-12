"""Validate masking, causal corruption, deployment isolation, and frozen fitting."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from jepa_tactile.reorientation.contact_jepa import contact_mask, augment, corrupt, CONDITIONS
from jepa_tactile.reorientation.models import OutcomeModel
from jepa_tactile.reorientation.predictive_memory import PredictiveMemoryActor
torch.set_num_threads(2)
torch.manual_seed(17)
raw = torch.zeros(256, 10, 16, 3)
raw[:, :, 6, 0] = 2
mask = contact_mask(raw)
assert mask.shape == (256, 1, 16, 1)
assert mask[:, :, 6].all(), 'Sole measured contact must remain visible'
assert ((mask.sum((1, 2, 3)) >= 8) & (mask.sum((1, 2, 3)) <= 13)).all()
assert torch.isfinite(contact_mask(torch.zeros_like(raw)).float()).all()
scale = torch.ones(16, 3)
aug = augment(raw, scale)
assert aug.shape == raw.shape and torch.isfinite(aug).all()
raw = torch.arange(10.)[None, :, None, None].expand(3, 10, 16, 3).clone()
delay = corrupt(raw, 'delay_2', scale)
torch.testing.assert_close(delay[:, :, 0, 0], torch.tensor([0., 0., 0., 1., 2., 3., 4., 5., 6., 7.])[None].expand(3, -1))
for condition in CONDITIONS:
    result = corrupt(raw, condition, scale)
    assert result.shape == raw.shape
    # A sample's corruption must not depend on other batch members.
    torch.testing.assert_close(result[:1], corrupt(raw[:1], condition, scale), atol=0, rtol=0)
    changed = raw.clone(); changed[:, 7:] += 1000
    torch.testing.assert_close(result[:, :5], corrupt(changed, condition, scale)[:, :5], atol=0, rtol=0)
assert corrupt(raw, 'dead_middle', scale)[:, :, 4:8].count_nonzero() == 0
torch.testing.assert_close(corrupt(raw, 'dead_middle', scale)[:, :, 8:], raw[:, :, 8:])
actor = PredictiveMemoryActor(OutcomeModel('jepa')).eval()
actor.encoder.requires_grad_(False)
before = {k: v.clone() for k, v in actor.encoder.state_dict().items()}
raw = torch.randn(3, 6, 10, 16, 3)
previous = torch.randn(3, 6, 4)
goal = torch.randn(3, 6, 3)
mean, _, belief = actor.with_belief(raw, previous, goal)
_, _, other = actor.with_belief(raw, previous, -goal)
torch.testing.assert_close(belief, other, atol=0, rtol=0)
optimizer = torch.optim.Adam([v for v in actor.parameters() if v.requires_grad], lr=1e-3)
optimizer.zero_grad(); mean.square().mean().backward(); optimizer.step()
assert actor.memory.weight_ih_l0.grad.abs().sum() > 0
assert all(v.grad is None for v in actor.encoder.parameters())
for k, v in actor.encoder.state_dict().items():
    torch.testing.assert_close(v, before[k], atol=0, rtol=0)
print('PASS: contact preservation, history-consistent masks, causal/batch-independent corruption, goal-free memory, frozen-encoder policy updates')

"""CPU checks of PPO isolation, squashed density and reset/time-limit targets."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from jepa_tactile.learning.ppo import Policy, ACTOR_DIM, PRIVILEGED_DIM, actor_observation, advantages, update

torch.set_num_threads(2)
torch.manual_seed(7)
obs = dict(tactile_force=np.zeros((368, 3)), proprioception=np.zeros(69), secret_object_pose=np.ones(13))
a = actor_observation(obs)
obs['secret_object_pose'] *= 100
assert np.array_equal(a, actor_observation(obs))
adv, ret = advantages(torch.tensor([1., 2., 3.]), torch.zeros(3), torch.tensor([10., 20., 30.]),
                      torch.tensor([False, True, False]), torch.tensor([True, True, False]), gamma=.9, lam=.95)
assert torch.allclose(ret, torch.tensor([10., 2., 30.]))
for privileged in (False, True):
    p = Policy(privileged)
    x = torch.randn(8, ACTOR_DIM)
    z = torch.randn(8, PRIVILEGED_DIM)
    action, raw, logp = p.act(x)
    assert (action.abs() <= 1).all()
    # Compare against PyTorch's transformed distribution away from saturation.
    reference = torch.distributions.TransformedDistribution(p.distribution(x), [torch.distributions.TanhTransform(cache_size=1)])
    assert torch.allclose(logp, reference.log_prob(action).sum(-1), atol=1e-4)
    if privileged:
        assert torch.equal(p.distribution(x).mean, p.distribution(x).mean)
        assert not torch.equal(p.value(x, z), p.value(x, z+10))
    with torch.no_grad():
        v = p.value(x, z if privileged else None)
    batch = dict(actor=x, raw=raw, logp=logp, value=v, next_value=v, reward=torch.randn(8),
                 terminated=torch.zeros(8, dtype=torch.bool), ended=torch.zeros(8, dtype=torch.bool))
    if privileged:
        batch['privileged'] = z
    before = p.actor[-1].weight.detach().clone()
    metrics = update(p, torch.optim.Adam(p.parameters(), lr=3e-4), batch, epochs=2, minibatch=4)
    assert np.isfinite(list(metrics.values())).all()
    assert not torch.equal(before, p.actor[-1].weight)
print('PASS: actor input isolation, squashed likelihood, terminal/truncation GAE, both PPO updates')

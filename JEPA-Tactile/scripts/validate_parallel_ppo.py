"""Check independent GAE chains across worker boundaries and pooled PPO update."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from jepa_tactile.learning.ppo import Policy,ACTOR_DIM,PRIVILEGED_DIM,advantages,update
from jepa_tactile.learning.ppo_parallel import pool_rollouts

torch.set_num_threads(1);torch.manual_seed(2)
policy=Policy(True)
rollouts=[];expected=[]
for n in (3,5):
 x=torch.randn(n,ACTOR_DIM);p=torch.randn(n,PRIVILEGED_DIM)
 with torch.no_grad():
  _,raw,logp=policy.act(x);value=policy.value(x,p)
 r=dict(actor=x.numpy(),privileged=p.numpy(),raw=raw.numpy(),logp=logp.numpy(),value=value.numpy(),next_value=np.ones(n,dtype=np.float32),reward=np.arange(n,dtype=np.float32),terminated=np.zeros(n,dtype=bool),ended=np.zeros(n,dtype=bool))
 r['ended'][1]=True;r['terminated'][1]=n==3
 expected.append(advantages(*(torch.as_tensor(r[k])for k in ('reward','value','next_value','terminated','ended')))[0])
 rollouts.append(r)
batch=pool_rollouts(rollouts,'cpu')
actual,_=advantages(*(batch[k]for k in ('reward','value','next_value','terminated','ended')))
assert torch.allclose(actual,torch.cat(expected))
assert not rollouts[0]['ended'][-1] # Pooling does not mutate caller data.
assert len(pool_rollouts([{'reward':np.array([])},rollouts[0]],'cpu')['reward'])==3
before=policy.actor[-1].weight.detach().clone()
metrics=update(policy,torch.optim.Adam(policy.parameters(),lr=3e-4),batch,epochs=2,minibatch=4)
assert not torch.equal(before,policy.actor[-1].weight)
assert np.isfinite(list(metrics.values())).all()
print('PASS: separate worker GAE, truncation/terminal bootstrap, unequal/empty worker rollouts, pooled update')

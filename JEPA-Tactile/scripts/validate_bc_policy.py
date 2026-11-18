"""CPU checks of residual policy identity, serialization and privileged-critic updates."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from jepa_tactile.learning.bc_policy import ResidualJointPolicy,load_policy
from jepa_tactile.learning.bc_ppo import warm_update

torch.set_num_threads(2);torch.manual_seed(5)
bounds=np.load(ROOT/'data/pregrasp-can-bc-v1/joint_bounds.npy')
p=ResidualJointPolicy(bounds)
x=torch.zeros(8,1173);x[:,1104:1126]=torch.tensor(bounds.mean(axis=1))
with torch.no_grad():p.actor[-1].weight.zero_();p.actor[-1].bias.zero_()
assert torch.allclose(p.raw_mean(x).tanh(),torch.zeros(8,22),atol=1e-6)
clone=load_policy(dict(policy_class='ResidualJointPolicy',policy=p.state_dict()))
assert torch.equal(p.raw_mean(x),clone.raw_mean(x))
priv=torch.randn(8,21)
with torch.no_grad():a,raw,logp=p.act(x);v=p.value(x,priv)
batch=dict(actor=x,privileged=priv,raw=raw,logp=logp,value=v,next_value=v,reward=torch.ones(8),terminated=torch.zeros(8,dtype=torch.bool),ended=torch.zeros(8,dtype=torch.bool))
demo=dict(observations=x,actions=torch.zeros(8,22))
optimizer=torch.optim.Adam([{'params':list(p.actor.parameters())+[p.log_std],'lr':1e-5},{'params':p.critic.parameters(),'lr':3e-4}])
before=p.actor[-1].weight.detach().clone();critic_before=p.critic[-1].weight.detach().clone()
r=warm_update(p,optimizer,batch,demo,critic_only=True,minibatch=4)
assert torch.equal(before,p.actor[-1].weight)
assert not torch.equal(critic_before,p.critic[-1].weight)
optimizer.param_groups[0]['lr']=1e-3
r=warm_update(p,optimizer,batch,demo,epochs=1,minibatch=4)
with torch.no_grad():
 delta=p.log_prob(x,raw)-logp;kl=(delta.exp()-1-delta).mean()
assert kl<=.030001,kl
assert r.get('backtracks',0)>0,r
assert all(np.isfinite(v)for k,v in r.items()if isinstance(v,float))
print('PASS: residual identity, checkpoint buffers, critic-only warmup isolation, finite BC-retained PPO update')

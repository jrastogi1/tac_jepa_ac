"""CPU checks for the policy/physical-state contract."""
import math
import torch
from torch.nn import functional as F
from core import Belief,actor_input,angular,components,exp,filter_alpha,initialize,log_jacobian,product,rho

torch.set_num_threads(2)
q=exp(torch.tensor([[0.,math.pi/2,0.],[math.pi,0.,0.]]))
p=torch.zeros(2,3)
s=initialize(p,q)
assert s.shape==(2,45)
torch.testing.assert_close(angular(q,-q),torch.zeros(2))
torch.testing.assert_close(product(exp(torch.zeros_like(p)),q),q)
x=torch.randn(2,80)
model=Belief(x.shape[-1])
old=s
for _ in range(32):
    s=model(x,s)
torch.testing.assert_close(s,old)
target=initialize(p+.01,-q)
loss=components(s,target[:,:13]).mean()
loss.backward()
assert all(torch.isfinite(w.grad).all() for w in model.parameters())
assert [rho(i,1000) for i in (0,250,500,750,1000,4000)]==[1.,.75,.5,.25,0.,0.]
assert abs(filter_alpha(1/30,.2)-.153518)<1e-6
raw=torch.linspace(-5,5,61)
torch.testing.assert_close(log_jacobian(raw),torch.distributions.TanhTransform().log_abs_det_jacobian(raw,raw.tanh()))
dist=torch.distributions.Normal(torch.zeros_like(raw),torch.ones_like(raw))
trans=torch.distributions.TransformedDistribution(dist,torch.distributions.TanhTransform(cache_size=1))
torch.testing.assert_close(dist.log_prob(raw)-log_jacobian(raw),trans.log_prob(trans.transforms[0](raw)))
a=actor_input(x,old,q,p)
b=actor_input(x,torch.cat((old[:,:7],torch.randn_like(old[:,7:])),1),q,p)
torch.testing.assert_close(a,b)
torch.testing.assert_close(a,actor_input(x,old,-q,p))
half=torch.tensor([[0.,-1.,0.,0.],[0.,0.,1.,0.]])
torch.testing.assert_close(actor_input(x,old,half,p),actor_input(x,old,-half,p))
print('SO(3), recursive gradients, actor masking, decay, filter and transformed likelihood passed')

# Fit a known world-frame rotation under the same recursive unroll used on-policy.
torch.manual_seed(884)
model=Belief(4)
optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4)
p=torch.zeros(4,3)
identity=exp(p)
delta=torch.tensor([[.018,.025,-.035]]).expand_as(p)
sensor=torch.ones(4,4)
initial=initialize(p,identity)
goal=[]
truth=identity
for _ in range(8):
    truth=product(exp(delta),truth)
    goal.append(truth)
for update in range(40):
    state=initial
    errors=[]
    for truth in goal:
        state=model(sensor,state)
        errors.append(angular(state[:,3:7],truth).square().mean())
    objective=torch.stack(errors).mean()
    if update==0:
        baseline=float(objective.detach())
    optimizer.zero_grad(set_to_none=True)
    objective.backward()
    optimizer.step()
assert float(objective.detach())<.03*baseline
print('Synthetic rotation fit reduced recursive trajectory loss by more than 97%')

"""Numerical contract checks for E3 before simulator training."""
import numpy as np
import torch

from estimator import DATA, INPUTS, ROOT, Estimator, atomic, batch, load_episode, read
from model import chord, rotation


def verify():
    from online import ActorCritic, actuator, error, labels, observations, reward
    torch.set_num_threads(2)
    model=Estimator(read(DATA/"stats.json"))
    rows=read(DATA/"train-split.json")[:2]
    x=batch([load_episode(row["path"]) for row in rows],"cpu")
    obs={k:x[k][:,:5] for k in INPUTS}
    ref=model.initialize_reference({k:v[:,0] for k,v in obs.items()})
    z,h=model(obs,ref)
    partial,h0=model({k:v[:,:3] for k,v in obs.items()},ref)
    rest,h1=model({k:v[:,3:] for k,v in obs.items()},ref,h0)
    torch.testing.assert_close(torch.cat((partial,rest),1),z,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(h1,h)
    changed={k:v.clone() for k,v in obs.items()}
    changed["f6"][:,3:]+=10
    causal,_=model(changed,ref)
    torch.testing.assert_close(causal[:,:3],z[:,:3])
    p=model.predictions(z,x["reset"][:,:5])
    torch.testing.assert_close(p["accum"][:,0],torch.eye(3).expand(2,3,3),atol=0,rtol=0)
    q=torch.tensor([[1.,0,0,0],[0,1.,0,0]])
    torch.testing.assert_close(rotation(q),rotation(-q))
    torch.testing.assert_close(chord(torch.eye(3),rotation(q[1]),model.symmetry),torch.tensor(0.))
    torch.testing.assert_close(x["initial_position"],x["initial_position"][:,:1].expand_as(x["initial_position"]))
    torch.testing.assert_close(x["initial_orientation"],x["initial_orientation"][:,:1].expand_as(x["initial_orientation"]))
    assert set(obs)==set(INPUTS)
    policy=ActorCritic()
    feature=observations(model,z[:,0],{k:v[:,0] for k,v in obs.items()},0)
    assert feature.shape==(2,177) and torch.isfinite(feature).all()
    dist=policy.distribution(feature)
    raw=dist.sample()
    old=dist.log_prob(raw).sum(-1)
    torch.testing.assert_close(old,policy.distribution(feature).log_prob(raw).sum(-1),atol=0,rtol=0)
    u=actuator(raw,obs["previous"][:,0])
    assert u.abs().max()<=1 and (u-obs["previous"][:,0]).abs().max()<.10001
    e=torch.tensor([.75,.3,.5])
    final=torch.tensor([.25,.1,.8])
    failed=torch.tensor([False,True,False])
    torch.testing.assert_close(reward(e,final,failed),torch.tensor([.5,-1.7,-.3]))
    initial=torch.tensor([.8]); middle=torch.tensor([.4]); end=torch.tensor([.3])
    false=torch.tensor([False])
    torch.testing.assert_close(reward(initial,middle,false)+reward(middle,end,false),initial-end)
    y=labels(dict(world=q,geometric=q,position=torch.zeros(2,3),angular=torch.zeros(2,3),linear=torch.zeros(2,3)),
             dict(world=q,geometric=q,position=torch.zeros(2,3)),dict(world=q))
    torch.testing.assert_close(rotation(y["accum"]),torch.eye(3).expand(2,3,3))
    losses=model.loss({k:v[:,:5] for k,v in x.items()})
    sum(losses.values()).backward()
    assert all(any(p.grad is not None and torch.isfinite(p.grad).all() for p in layer.parameters())
               for layer in (model.touch,model.hand,model.fuse,model.condition,model.gru,model.project,*model.heads.values()))
    atomic(ROOT/"numerical-tests.json",dict(verified=True,causality=True,recurrent_continuity=True,reset_identity=True,
           action_bound=True,log_probability=True,rotation_symmetry=True,reward_telescope=True,failure_penalty=True,
           initial_labels_fixed=True,encoder_gradients=True))
    print("Verified E3 numerical contracts",flush=True)


if __name__=="__main__": verify()

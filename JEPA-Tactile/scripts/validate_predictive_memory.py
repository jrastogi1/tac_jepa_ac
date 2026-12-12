"""Check goal isolation, temporal alignment and gradient paths for memory JEPA."""
import sys
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from jepa_tactile.reorientation.models import OutcomeModel
from jepa_tactile.reorientation.predictive_memory import PredictiveMemoryActor,MemoryPredictor,sample_predictions
from jepa_tactile.reorientation.tactile_ppo import load_actor
torch.set_num_threads(2)
torch.manual_seed(17)
actor=PredictiveMemoryActor(OutcomeModel('jepa')).eval()
predictor=MemoryPredictor()
raw=torch.randn(3,12,10,16,3)
previous=torch.randn(3,12,4)
goal=torch.randn(3,12,3)
mean,hidden,belief=actor.with_belief(raw,previous,goal)
other,other_hidden,other_belief=actor.with_belief(raw,previous,-goal)
torch.testing.assert_close(belief,other_belief,atol=0,rtol=0)
torch.testing.assert_close(hidden,other_hidden,atol=0,rtol=0)
assert not torch.equal(mean,other)
perturbed=raw.clone();perturbed[:,6:]+=100
_,_,changed=actor.with_belief(perturbed,previous,goal)
torch.testing.assert_close(belief[:,:6],changed[:,:6],atol=0,rtol=0)
running=None;parts=[]
for t in range(12):
    _,running,part=actor.with_belief(raw[:,t:t+1],previous[:,t:t+1],goal[:,t:t+1],running)
    parts.append(part)
torch.testing.assert_close(belief,torch.cat(parts,1),atol=1e-6,rtol=1e-5)
# Synthetic integer markers independently expose off-by-one or episode mixing.
markers=torch.arange(36).reshape(3,12).float()
observations=markers[:,:,None,None,None].expand(3,12,10,16,3)
commands=torch.zeros(3,12,4)
commands[:,:,0]=torch.arange(12)[None]/12
samples=sample_predictions(belief,observations,observations+1,commands,count=256)
for i in range(256):
    e,t,h=(int(samples[k][i]) for k in ('episode','time','horizon'))
    assert t+h<=12
    assert samples['present'][i,0,0,0]==e*12+t
    assert samples['future'][i,0,0,0]==e*12+t+h
    torch.testing.assert_close(samples['actions'][i,:h],commands[e,t:t+h])
predicted=predictor(samples['belief'],samples['actions'],samples['horizon_index'])
changed_commands=samples['actions'].clone()
for i,h in enumerate(samples['horizon']):changed_commands[i,int(h):]=100
torch.testing.assert_close(predicted,predictor(samples['belief'],changed_commands,samples['horizon_index']),atol=0,rtol=0)
predicted.square().mean().backward()
assert actor.memory.weight_ih_l0.grad.abs().sum()>0
assert actor.encoder.net[0].weight.grad.abs().sum()>0
assert all(p.grad is None for p in actor.mean.parameters())
with tempfile.TemporaryDirectory(prefix='predictive-memory-') as directory:
    path=Path(directory)/'actor.pt'
    torch.save(dict(actor=actor.state_dict(),settings={'actor_type':'goal-free-memory'}),path)
    rng=torch.get_rng_state().clone()
    restored,_=load_actor(path)
    assert torch.equal(rng,torch.get_rng_state())
    with torch.no_grad():
        expected,_=actor(raw,previous,goal)
        actual,_=restored(raw,previous,goal)
        torch.testing.assert_close(actual,expected,atol=1e-7,rtol=1e-6)
print('PASS: goal-independent causal memory, recurrent equivalence, exact horizon/action alignment, masked padding, JEPA gradients into memory/encoder only, deployment roundtrip')

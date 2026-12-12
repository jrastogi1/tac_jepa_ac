"""Check causal recurrent deployment and full-rotation goal scoring."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from jepa_tactile.reorientation.rotation_belief import RotationBelief,rotation_error

torch.set_num_threads(2)
torch.manual_seed(42)
model=RotationBelief().eval()
features=torch.randn(3,13,32)
commands=torch.randn(3,13,4)
with torch.no_grad():
    batch,_=model.observe(features,commands)
    hidden=None
    incremental=[]
    for t in range(13):
        value,hidden=model.observe(features[:,t:t+1],commands[:,t:t+1],hidden)
        incremental.append(value)
    torch.testing.assert_close(batch,torch.cat(incremental,1),rtol=1e-5,atol=1e-6)
    changed=features.clone()
    changed[:,7:]=torch.randn_like(changed[:,7:])*100
    intervention,_=model.observe(changed,commands)
    torch.testing.assert_close(batch[:,:7],intervention[:,:7])
    zero=torch.zeros(1,3)
    y=zero.clone()
    y[:,1]=1
    torch.testing.assert_close(rotation_error(zero,y),torch.tensor([30.]),atol=1e-4,rtol=0)
    torch.testing.assert_close(rotation_error(y,-y),torch.tensor([60.]),atol=1e-4,rtol=0)
    torch.testing.assert_close(rotation_error(y,y),torch.tensor([0.]),atol=.05,rtol=0)
    future,retention,latent=model.predict(batch[:,0],commands[:,:5],5)
    assert future.shape==(3,3) and retention.shape==(3,) and latent.shape==(3,32)
    assert torch.isfinite(future).all()
    try:
        model.predict(batch[:,0],commands[:,:5],3)
        raise AssertionError('Accepted misaligned future action prefix')
    except ValueError:
        pass
print('PASS: causal prefixes, incremental belief, action alignment, SO(3) goal magnitude')

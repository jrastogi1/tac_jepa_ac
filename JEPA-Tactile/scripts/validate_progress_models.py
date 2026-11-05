"""Automatic no-future/no-cross-episode and matched-core checks."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from jepa_tactile.reorientation.progress_models import ProgressPredictor

torch.set_num_threads(2);torch.manual_seed(44);x=torch.randn(3,7,32);lengths=torch.tensor([3,5,7]);previous=torch.randn(3,7,4);proprio=torch.randn(3,7,32);actions=torch.randn(3,16,5,4);g=torch.randn(3,3);h=torch.zeros(3,dtype=torch.long);hashes=[]
for form in ('current','memory-force','memory-command','memory-full','proprio'):
 m=ProgressPredictor(32,form,seed=1);base=m(x,lengths,previous,proprio,actions,g,h);future=x.clone();old=previous.clone();prop=proprio.clone()
 for i,L in enumerate(lengths):future[i,L:]+=100;old[i,L:]-=20;prop[i,L:]+=30
 assert torch.allclose(base,m(future,lengths,old,prop,actions,g,h),atol=1e-7)
 altered=actions.clone();altered[:,:,1:]+=50;assert torch.equal(base,m(x,lengths,previous,proprio,altered,g,h))
 reverse=torch.tensor([2,0,1]);assert torch.allclose(base[reverse],m(x[reverse],lengths[reverse],previous[reverse],proprio[reverse],actions[reverse],g[reverse],h[reverse]),atol=1e-6)
 assert torch.equal(base,m(x,lengths,previous,proprio,actions,g,h))
 hashes.append([p.detach().clone()for p in m.core.parameters()])
 if form!='proprio':assert torch.equal(base,m(x,lengths,previous,proprio+100,actions,g,h))
for other in hashes[1:]:assert all(torch.equal(a,b)for a,b in zip(hashes[0],other))
raw=ProgressPredictor(480,'current',1);assert all(torch.equal(a,b)for a,b in zip(hashes[0],raw.core.parameters()))
print('PASS: future padded observations/actions/proprio excluded; unavailable action suffix excluded; per-episode GRU reset and order independence; tactile methods cannot read proprio; identical downstream core initialization across feature capacities.')

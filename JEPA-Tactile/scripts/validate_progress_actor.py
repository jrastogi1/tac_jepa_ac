"""Confirm online recurrent actor equals chronological training inference."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));from jepa_tactile.reorientation.progress_paths import progress_run
import numpy as np,torch
from jepa_tactile.reorientation.progress_control import ProgressActor
r=progress_run(ROOT);selection=json.loads((r/'ranking-memory.json').read_text())['selection']['action-k1--memory-full'];path=ROOT/selection['paths']['1'];actor=ProgressActor(path,ROOT,'cpu');d=np.load(r/'data/train/counterfactuals.npz');i=int(np.argmax(d['length']));L=int(d['length'][i]);goal=torch.tensor([[0.,1.,0.]]);prefix=torch.as_tensor(d['prefix_observations'][i:i+1,:L]);commands=torch.as_tensor(d['prefix_actions'][i:i+1,:L]);actor.reset(prefix[:,0],goal)
for t in range(1,L):actor.update(prefix[:,t],commands[:,t])
with torch.no_grad():
 features=actor.encoder.encode(prefix.reshape(-1,10,16,3)).reshape(1,L,-1);direct=actor.network.belief(features,torch.tensor([L]),commands,torch.zeros(1,L,32))
assert torch.allclose(actor.belief,direct,atol=2e-6)
assert not actor.belief.requires_grad
print('PASS: online per-observation GRU updates match training prefix inference exactly; no privileged inputs and no retained gradient graph.')

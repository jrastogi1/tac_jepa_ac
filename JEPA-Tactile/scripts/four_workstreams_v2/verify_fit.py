"""Check the archived policy and confirm strict input and streaming parity."""
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from scripts.relative_touch.policy import load_policy

source, output = map(Path, sys.argv[1:])
torch.set_num_threads(2)
payload = torch.load(source, map_location="cpu", weights_only=True)
assert payload["training_steps"] == 5000
net = load_policy(source)
g = torch.Generator().manual_seed(3501)
x = torch.randn(32,4,576,generator=g)
prev = torch.randn(32,4,16,generator=g).clamp(-1,1)
goal = torch.tensor([0., 1., 0., 0.]).expand(32,4,4)
elapsed = torch.arange(32).view(-1,1,1).expand(-1,4,-1)/600
with torch.inference_mode():
    batch = net(x,prev,goal,elapsed)[0]
    hidden = None
    actions = []
    for t in range(32):
        action,hidden = net(x[t:t+1],prev[t:t+1],-goal[t:t+1],elapsed[t:t+1],hidden)
        actions.append(action)
    streamed = torch.cat(actions)
    torch.testing.assert_close(batch,streamed,atol=2e-5,rtol=2e-5)
assert batch.isfinite().all() and batch.abs().max() <= 1
output.parent.mkdir(parents=True,exist_ok=True)
tmp = output.with_suffix(".pending")
tmp.write_text(json.dumps(dict(updates=payload["training_steps"], checkpoint=str(source),
    sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    max_stream_difference=float((batch-streamed).abs().max())),indent=2))
tmp.replace(output)
